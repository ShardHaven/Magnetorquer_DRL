'''
Code inspired by Jake Elkins (https://github.com/jakeelkins/rl-attitude-control), modified for magnetorquer-based attitude control.
'''

import gymnasium as gym
from gymnasium import spaces, logger
import numpy as np
from numba import jit

# ==============================================================================
# JIT-Compiled Helper Functions
# ==============================================================================

@jit(nopython=True)
def quat_multiply(q1, q2):
    """Multiplies two quaternions."""
    w1, x1, y1, z1 = q1[3], q1[0], q1[1], q1[2]
    w2, x2, y2, z2 = q2[3], q2[0], q2[1], q2[2]
    
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    
    return np.array([x, y, z, w])

@jit(nopython=True)
def quat_inverse(q):
    """Returns the inverse of a quaternion."""
    return np.array([-q[0], -q[1], -q[2], q[3]])

@jit(nopython=True)
def quat_rotate(q, v):
    """Rotates vector v by quaternion q."""
    q_v = np.array([v[0], v[1], v[2], 0.0])
    q_conj = quat_inverse(q)
    rotated_q = quat_multiply(q, quat_multiply(q_v, q_conj))
    return rotated_q[:3]
    
@jit(nopython = True)
def randomAxisAngle(min_angle, max_angle):
    """Generates a random axis-angle representation."""
    phi = np.random.uniform(0, np.pi * 2)
    costheta = np.random.uniform(-1, 1)
    theta = np.arccos(costheta)
    x = np.sin(theta) * np.cos(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(theta)
    angle = np.random.uniform(min_angle, max_angle) * np.pi / 180
    return np.array([x, y, z, angle])

@jit(nopython = True)
def axisAngleToQuat(axis_angle):
    """Converts an axis-angle to a quaternion."""
    ehat_x, ehat_y, ehat_z, ang = axis_angle
    q1 = ehat_x * np.sin(ang / 2)
    q2 = ehat_y * np.sin(ang / 2)
    q3 = ehat_z * np.sin(ang / 2)
    q4 = np.cos(ang / 2)
    return np.array([q1, q2, q3, q4])

@jit(nopython = True)
def getOmegaDot(omega, torque, I):
    """Calculates the derivative of the angular velocity vector."""
    Imat = np.diag(I)
    Imat_inv = np.diag(1.0 / I)
    Iw = Imat @ omega
    # Corrected cross product order: omega x (I*omega)
    omega_dot = Imat_inv @ (torque - np.cross(omega, Iw))
    return omega_dot

@jit(nopython = True)
def getQDot(omega, quat):
    """Calculates the derivative of the attitude quaternion."""
    p, q, r = omega
    omega_quat = np.array([p, q, r, 0.0])
    q_dot = 0.5 * quat_multiply(quat, omega_quat)
    return q_dot

@jit(nopython = True)
def RK4_omega_quat(h, omega0, q0, torque, I):
    """Integrates the satellite dynamics using RK4."""
    k_w = np.zeros((3, 4))
    k_q = np.zeros((4, 4))

    # K1
    k_w[:, 0] = h * getOmegaDot(omega0, torque, I)
    k_q[:, 0] = h * getQDot(omega0, q0)

    # K2
    k_w[:, 1] = h * getOmegaDot(omega0 + 0.5 * k_w[:, 0], torque, I)
    k_q[:, 1] = h * getQDot(omega0 + 0.5 * k_w[:, 0], q0 + 0.5 * k_q[:, 0])
    
    # K3
    k_w[:, 2] = h * getOmegaDot(omega0 + 0.5 * k_w[:, 1], torque, I)
    k_q[:, 2] = h * getQDot(omega0 + 0.5 * k_w[:, 1], q0 + 0.5 * k_q[:, 1])

    # K4
    k_w[:, 3] = h * getOmegaDot(omega0 + k_w[:, 2], torque, I)
    k_q[:, 3] = h * getQDot(omega0 + k_w[:, 2], q0 + k_q[:, 2])

    # Update
    omega1 = omega0 + (1/6) * (k_w[:, 0] + 2*k_w[:, 1] + 2*k_w[:, 2] + k_w[:, 3])
    q1 = q0 + (1/6) * (k_q[:, 0] + 2*k_q[:, 1] + 2*k_q[:, 2] + k_q[:, 3])
    
    # Normalize quaternion
    q1 /= np.linalg.norm(q1)

    return omega1, q1

@jit(nopython=True)
def keplerian_to_eci(a, e, i, raan, argp, t):
    """
    Calculates satellite position in the ECI frame from Keplerian elements.
    This model assumes the simulation starts at t=0 at the periapsis.
    """
    # Calculate Mean Motion
    mean_motion = np.sqrt(MU_EARTH / a**3)
    
    # Calculate Mean Anomaly
    mean_anomaly = mean_motion * t
    
    # Solve Kepler's Equation for Eccentric Anomaly (E)
    # M = E - e*sin(E)
    # We use Newton-Raphson method. 8 iterations is more than enough for LEO.
    E = mean_anomaly  # Initial guess
    for _ in range(8):
        f = E - e * np.sin(E) - mean_anomaly
        f_prime = 1 - e * np.cos(E)
        E = E - f / f_prime

    # Calculate True Anomaly (nu), the actual angle of the satellite in its orbit from periapsis.
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))

    # Calculate distance from center of Earth (r)
    r = a * (1 - e * np.cos(E))

    # Position in the orbital (perifocal) frame
    # (P-axis towards periapsis, Q-axis in direction of motion, W-axis normal to orbit)
    r_pqw = np.array([r * np.cos(nu), r * np.sin(nu), 0.0])

    # Create rotation matrix from perifocal to ECI frame. This is a 3-1-3 Euler angle rotation
    cO = np.cos(raan)
    sO = np.sin(raan)
    co = np.cos(argp)
    so = np.sin(argp)
    ci = np.cos(i)
    si = np.sin(i)

    # Rotation matrix
    R = np.array([
        [cO*co - sO*ci*so, -cO*so - sO*ci*co, sO*si],
        [sO*co + cO*ci*so, -sO*so + cO*ci*co, -cO*si],
        [si*so,             si*co,              ci]
    ])

    # Rotate the position vector to the ECI frame
    r_eci = R @ r_pqw
    
    return r_eci

@jit(nopython=True)
def get_magnetic_field_ECI(r_eci):
    """Calculates Earth's magnetic field vector at a position using a tilted dipole model."""
    tilt_angle = np.deg2rad(11.5)
    r_mag = np.linalg.norm(r_eci)
    # Dipole axis tilted around the ECI Y-axis
    m_hat = np.array([np.sin(tilt_angle), 0, np.cos(tilt_angle)])
    B_vec = -B0 * (R_EARTH/r_mag)**3 * (3*np.dot(r_eci, m_hat)*r_eci/r_mag**2 - m_hat)
    
    return B_vec

# ==============================================================================
# Gym Environment
# ==============================================================================

# Earth and Orbit Constants
R_EARTH = 6371.0e3  # Earth radius in meters
MU_EARTH = 3.986004418e14  # Earth's gravitational parameter in m^3/s^2
B0 = 3.12e-5  # Magnetic field strength at the equator in Tesla

class AttitudeControlEnv(gym.Env):

    def __init__(self, steps=500):
        
        # === Satellite and Orbit Parameters ===
        # Typical values for a 1U CubeSat in LEO
        
        # ORBITAL ELEMENTS:
        altitude_km = 550.0  # km
        self.semi_major_axis_m = R_EARTH + altitude_km * 1e3
        
        # Eccentricity (e): 0 for circular, <0.01 is "near-circular"
        self.eccentricity = 0.001
        
        # Inclination (i): Angle of the orbit plane from the equator.
        self.inclination_rad = np.deg2rad(97.6) # Typical Sun-Synchronous Orbit (SSO)
        
        # Right Ascension of the Ascending Node (RAAN, Ω): Rotates the orbit plane around the Z-axis.
        self.raan_rad = np.deg2rad(45.0)
        
        # Argument of Perigee (ω): Rotates the ellipse within the orbit plane.
        self.arg_perigee_rad = np.deg2rad(10.0)

        # SATELLITE PARAMETERS:
        mass = 1.33  # kg
        side_length = 0.1  # meters
        I_val = (1/6) * mass * side_length**2
        self.I = np.array([I_val, I_val, I_val])
        self.max_dipole_moment = 1.0  # A*m^2
        
        # SIMULATION PARAMETERS:
        self.h = 1/10  # Integrator time step in seconds
        self.frameskip_num = 10 
        self.sim_time = 0.0
        self.max_angle_slew = 150.
        self.min_angle_slew = 30.
        
        # Observation Space: q_attitude (4), omega (3), B_body (3) -> Total 10
        high = np.ones(10, dtype=np.float32)
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)
        
        # Action space: magnetic dipole moment for each of the 3 axes
        self.action_space = spaces.Box(-1.0, 1.0, (3,), dtype=np.float32)

        self.max_episode_steps = steps
        self.max_ang_velo = 0.5  # rad/s

        self.steps_beyond_done = None

    def step(self, action):
        
        # Propagate orbit and find magnetic field in ECI
        self.sim_time += self.h * self.frameskip_num
        pos_eci = keplerian_to_eci(
            self.semi_major_axis_m, self.eccentricity, self.inclination_rad, 
            self.raan_rad, self.arg_perigee_rad, self.sim_time
        )
        B_eci = get_magnetic_field_ECI(pos_eci)

        # Rotate B-field into satellite's body frame
        q_inertial_to_body = quat_inverse(self.q_attitude)
        self.B_body = quat_rotate(q_inertial_to_body, B_eci)
        
        # Agent action is the desired dipole moment
        dipole_moment = self.max_dipole_moment * np.clip(action.astype(np.float64), -1.0, 1.0)

        # Calculate torque: tau = M x B
        torque = np.cross(dipole_moment, self.B_body)

        # Propagate dynamics
        for _ in range(self.frameskip_num):
            self.omega, self.q_attitude = RK4_omega_quat(
                self.h, self.omega, self.q_attitude, torque, self.I
            )
        
        self.nsteps += 1
        
        self.state = np.concatenate([self.q_attitude, self.omega, self.B_body]).astype(np.float32)
        
        curr_angle_error = 2 * np.arccos(np.clip(self.q_attitude[3], -1.0, 1.0))
        omega_magnitude = np.linalg.norm(self.omega)

        done = bool(
            omega_magnitude > self.max_ang_velo or
            self.nsteps >= self.max_episode_steps
        )

        reward = 0.0
        if not done:
            angle_reward = np.exp(-1.0 * curr_angle_error)
            control_penalty = 0.1 * np.linalg.norm(action)
            reward = angle_reward - control_penalty
        elif self.steps_beyond_done is None:
            self.steps_beyond_done = 0
            if omega_magnitude > self.max_ang_velo:
                reward = -100.0
            elif abs(curr_angle_error) < np.deg2rad(1.0): 
                reward = 100.0
            else:
                reward = -50.0
        else:
            if self.steps_beyond_done == 0:
                logger.warn(
                    "You are calling 'step()' even though this environment has "
                    "already returned done = True. You should always call 'reset()' "
                    "once you receive 'done = True' -- any further steps are "
                    "undefined behavior."
                )
            self.steps_beyond_done += 1

        return self.state, reward, done, False, {}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.nsteps = 0
        self.sim_time = 0.0

        # Create a random initial orientation
        goal_aa = randomAxisAngle(self.min_angle_slew, self.max_angle_slew)
        self.q_attitude = axisAngleToQuat(goal_aa)

        self.omega = np.array([0., 0., 0.])
        
        # Calculate initial magnetic field for the first state
        pos_eci = keplerian_to_eci(
            self.semi_major_axis_m, self.eccentricity, self.inclination_rad, 
            self.raan_rad, self.arg_perigee_rad, self.sim_time
        )
        B_eci = get_magnetic_field_ECI(pos_eci)
        q_inertial_to_body = quat_inverse(self.q_attitude)
        self.B_body = quat_rotate(q_inertial_to_body, B_eci)
        
        self.state = np.concatenate([self.q_attitude, self.omega, self.B_body]).astype(np.float32)
        self.steps_beyond_done = None

        return self.state, {}

# Test run (to be changed later)
if __name__ == '__main__':
    env = AttitudeControlEnv()
    obs, info = env.reset()
    print("Initial Observation:", obs)
    
    total_reward = 0
    for i in range(1000):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += reward
        if (i+1) % 100 == 0:
            print(f"Step: {i+1}, Reward: {reward:.2f}, Total Reward: {total_reward:.2f}")
        if done:
            print(f"Episode finished after {i+1} steps.")
            break
    env.close()