'''
Code inspired by Jake Elkins (https://github.com/jakeelkins/rl-attitude-control), modified for magnetorquer-based attitude control.
'''

import gymnasium as gym
from gymnasium import spaces, logger
import numpy as np
from numba import jit
from datetime import datetime, timedelta
import ppigrf
import pandas as pd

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

@jit(nopython=True)
def quat_to_rot_matrix(q):
    """Converts a quaternion to a 3x3 rotation matrix."""
    x, y, z, w = q[0], q[1], q[2], q[3]
    R = np.zeros((3, 3))
    
    R[0, 0] = 1 - 2*(y**2 + z**2)
    R[0, 1] = 2*(x*y - z*w)
    R[0, 2] = 2*(x*z + y*w)
    
    R[1, 0] = 2*(x*y + z*w)
    R[1, 1] = 1 - 2*(x**2 + z**2)
    R[1, 2] = 2*(y*z - x*w)
    
    R[2, 0] = 2*(x*z - y*w)
    R[2, 1] = 2*(y*z + x*w)
    R[2, 2] = 1 - 2*(x**2 + y**2)
    return R
    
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
    """Converts orbital parameters to ECI coordinate frame."""
    n0 = np.sqrt(MU_EARTH / a ** 3)
    p = a * (1 - e ** 2)
    mean_motion = n0 * (1 + 1.5 * J2_EARTH * (R_EARTH/p)**2 * (1 - 1.5 * np.sin(i)**2) * (1 - e**2)**0.5)
    mean_anomaly = mean_motion * t
    E = mean_anomaly
    for _ in range(8):
        f = E - e * np.sin(E) - mean_anomaly; f_prime = 1 - e * np.cos(E)
        E = E - f / f_prime

    # Calculate True Anomaly (nu), the actual angle of the satellite in its orbit from periapsis.
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))

    # Calculate distance from center of Earth (r)
    r = a * (1 - e * np.cos(E))

    # Position in the orbital (perifocal) frame
    # (P-axis towards periapsis, Q-axis in direction of motion, W-axis normal to orbit)
    r_pqw = np.array([r * np.cos(nu), r * np.sin(nu), 0.0])
    cO = np.cos(raan)
    sO = np.sin(raan)
    co = np.cos(argp)
    so = np.sin(argp)
    ci = np.cos(i)
    si = np.sin(i)
    R = np.array([ [cO*co - sO*ci*so, -cO*so - sO*ci*co, sO*si], [sO*co + cO*ci*so, -sO*so + cO*ci*co, -cO*si], [si*so, si*co, ci] ])
    r_eci = R @ r_pqw
    return r_eci

@jit(nopython=True)
def get_gravity_gradient_torque(pos_eci, q_attitude, I):
    """Calculates the gravity gradient disturbance torque."""
    # Get the nadir vector (direction to Earth) in the ECI frame
    r_norm = np.linalg.norm(pos_eci)
    n_eci = -pos_eci / r_norm
    
    # Rotate the nadir vector into the satellite's body frame
    q_inertial_to_body = quat_inverse(q_attitude)
    n_body = quat_rotate(q_inertial_to_body, n_eci)
    
    # Calculate the torque using the formula
    Imat = np.diag(I)
    torque_gg = (3 * MU_EARTH / r_norm**3) * np.cross(n_body, Imat @ n_body)
    
    return torque_gg

# ==============================================================================
# Magnetic Field Model and Coordinate Transforms
# ==============================================================================

@jit(nopython=True)
def tilted_dipole_magnetic_field(r_eci):
    """
    Calculates Earth's magnetic field using a simplified tilted dipole model.
    Fast, but less accurate than IGRF. The vector is returned in the ECI frame.
    """
    # Constants for the tilted dipole model (approximate values for the current epoch)
    B0 = 3.12e-5  # Magnetic field strength at the equator in Tesla
    R_EARTH = 6371.0e3  # Earth's radius in meters
    
    # Location of the North Magnetic Pole in geographic coordinates (approximate)
    lat_mag_pole = np.deg2rad(80.7) # North latitude
    lon_mag_pole = np.deg2rad(-72.7) # West longitude

    # The magnetic moment vector 'm' in ECI. For simplicity, we assume
    # it aligns with the vector pointing from Earth's center to the magnetic pole.
    m_hat = np.array([
        np.cos(lat_mag_pole) * np.cos(lon_mag_pole),
        np.cos(lat_mag_pole) * np.sin(lon_mag_pole),
        np.sin(lat_mag_pole)
    ])
    
    r_norm = np.linalg.norm(r_eci)
    r_hat = r_eci / r_norm
    
    # Standard dipole magnetic field formula
    # B = (B0 * R_EARTH**3 / r_norm**3) * (3 * (m_hat.dot(r_hat)) * r_hat - m_hat)
    term1 = 3 * np.dot(m_hat, r_hat) * r_hat
    B_eci = (B0 * (R_EARTH**3 / r_norm**3)) * (term1 - m_hat)
    
    return B_eci

def eci_to_ecef(r_eci, gmst):
    """Converts ECI coordinates to ECEF coordinates."""
    rot_mat = np.array([
        [np.cos(gmst), np.sin(gmst), 0],
        [-np.sin(gmst), np.cos(gmst), 0],
        [0, 0, 1]
    ])
    return rot_mat @ r_eci

def ecef_to_geodetic(r_ecef):
    """Converts ECEF coordinates to geodetic coordinates (lat, lon, alt)."""
    a = 6378137.0  # WGS-84 semi-major axis
    e_sq = 6.69437999014e-3  # WGS-84 first eccentricity squared
    x, y, z = r_ecef
    
    lon = np.arctan2(y, x)
    p = np.sqrt(x**2 + y**2)
    
    # Iterative method to find latitude and altitude
    lat = np.arctan2(z, p * (1 - e_sq))
    alt = 0.0
    for _ in range(5): # 5 iterations is sufficient for high accuracy
        N = a / np.sqrt(1 - e_sq * np.sin(lat)**2)
        alt = p / np.cos(lat) - N
        lat = np.arctan2(z, p * (1 - e_sq * N / (N + alt)))
        
    return np.rad2deg(lat), np.rad2deg(lon), alt

def _get_igrf_ned(lat_deg, lon_deg, alt_km, date):
    """Gets the IGRF magnetic field vector in NED frame using ppigrf."""
    pd_date = pd.Timestamp(date)
    
    out = ppigrf.igrf(
        lon=lon_deg, lat=lat_deg, h=alt_km, date=pd_date
    )
    
    return np.squeeze(np.array(out[:3], dtype=float))
    
def get_magnetic_field_igrf(pos_eci, date):
    """
    Calculates Earth's magnetic field vector using the IGRF model via aacgmv2.
    The final vector is returned in the ECI frame.
    """
    # Get current Greenwich Mean Sidereal Time (GMST) for ECI->ECEF rotation
    jd = 367*date.year - int(7*(date.year+int((date.month+9)/12))/4) + int(275*date.month/9) + date.day + 1721013.5
    jd_ut1 = jd + (date.hour + date.minute/60.0 + date.second/3600.0)/24.0
    t_ut1 = (jd_ut1 - 2451545.0) / 36525.0
    gmst = 280.46061837 + 360.98564736629 * (jd_ut1 - 2451545.0) + 0.000387933*t_ut1**2 - t_ut1**3/38710000.0
    gmst_rad = np.deg2rad(gmst % 360.0)

    # Convert ECI to ECEF (to account for Earth's rotation)
    pos_ecef = eci_to_ecef(pos_eci, gmst_rad)
    
    # Convert ECEF to Geodetic (lat, lon, alt) for IGRF model
    lat, lon, alt_m = ecef_to_geodetic(pos_ecef)
    alt_km = alt_m / 1000.0

    # Call the IGRF model
    B_ned = _get_igrf_ned(lat, lon, alt_km, date)
    
    # The result is in NED (North, East, Down) frame. Convert it back to ECI.
    lat_rad = np.deg2rad(lat)
    lon_rad = np.deg2rad(lon)
    clat = np.cos(lat_rad); slat = np.sin(lat_rad)
    clon = np.cos(lon_rad); slon = np.sin(lon_rad)
    
    R_ned_to_ecef = np.array([
        [-slat * clon, -slon, -clat * clon],
        [-slat * slon,  clon, -clat * slon],
        [ clat,          0,   -slat]
    ])
    
    B_ecef = R_ned_to_ecef @ B_ned
    
    R_ecef_to_eci = np.array([
        [np.cos(gmst_rad), -np.sin(gmst_rad), 0],
        [np.sin(gmst_rad), np.cos(gmst_rad), 0],
        [0, 0, 1]
    ])
    
    B_eci = R_ecef_to_eci @ B_ecef
    
    # IGRF returns in nT, convert to Tesla
    return B_eci * 1e-9

# ==============================================================================
# Gym Environment
# ==============================================================================

# Earth and Orbit Constants
R_EARTH = 6371.0e3
MU_EARTH = 3.986004418e14
J2_EARTH = 0.0010826267

class AttitudeControlEnv(gym.Env):

    def __init__(self, steps=10000, magnetic_model='dipole'): # Increased steps slightly due to smaller dt

        self.magnetic_model = magnetic_model
        self.required_stable_steps = 50 # Adjusted for higher frequency control
        self.stable_steps_counter = 0
        self.scale = 0.1

        self.prev_angle_error = 0.0

        # SIMULATION TIME PARAMETERS
        self.sim_epoch = datetime(2024, 1, 1, 0, 0, 0)
        self.sim_time = 0.0 
        
        # CRITICAL CHANGE: Timing
        # Previous: 1.0s per step (Too slow for magnetorquer precision)
        # New: 0.2s per step (0.1s integration * 2 frameskip)
        self.h = 0.1 
        self.frameskip_num = 2 
        
        self.max_angle_slew = 180. # Allow full randomization to ensure global convergence
        self.min_angle_slew = 0.
        
        # Observation: Orientation (6), Omega (3), B_body (3), Dipole (3) = 15
        high = np.inf * np.ones(15, dtype=np.float32)
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)
        
        # ORBITAL PARAMETERS
        altitude_km = 550.0
        a = R_EARTH + altitude_km * 1e3
        e = 0.001
        i_rad = np.deg2rad(97.6)

        self.initial_semi_major_axis_m = a
        self.initial_eccentricity = e
        self.initial_inclination_rad = i_rad
        self.initial_raan_rad = np.deg2rad(45.0)
        self.initial_arg_perigee_rad = np.deg2rad(10.0)

        self.semi_major_axis_m = self.initial_semi_major_axis_m
        self.eccentricity = self.initial_eccentricity
        self.inclination_rad = self.initial_inclination_rad
        self.raan_rad = self.initial_raan_rad
        self.arg_perigee_rad = self.initial_arg_perigee_rad

        n = np.sqrt(MU_EARTH / a**3)
        p = a * (1 - e**2)
        K = (3/2) * J2_EARTH * (R_EARTH**2 / p**2) * n
        
        self.raan_dot = -K * np.cos(i_rad)
        self.arg_perigee_dot = K * (2 - 5/2 * np.sin(i_rad)**2)

        # SATELLITE PARAMETERS
        mass = 1.33
        side_length = 0.1 
        I_val = (1/6) * mass * side_length**2
        self.I = np.array([I_val, I_val, I_val])

        # MAGNETORQUER PARAMETERS
        self.max_dipole_moment = 0.5 # Reduced for 1U realistic scaling (usually 0.1 - 0.2 Am2 for 1U)
                                     # If you stick with 1.0, the satellite will spin VERY fast.
        self.remanence_factor = 0.37 # 1 second lag time
        self.actual_dipole = np.array([0., 0., 0.])
        
        self.action_space = spaces.Box(-1.0, 1.0, (3,), dtype=np.float32)
        self.max_episode_steps = steps
        
        self.max_ang_velo = 1.0 
        self.B_NORM = 6.0e-5
        self.OMEGA_NORM = self.max_ang_velo

        self.steps_beyond_done = None

    def _get_obs(self):
        '''Helper function to construct scaled observation'''
        
        # 1. Orientation (Rotation Matrix flattened) -> Already [-1, 1]
        rot_matrix = quat_to_rot_matrix(self.q_attitude)
        obs_orientation = rot_matrix[:, :2].flatten()
        
        # 2. Angular Velocity -> Scale by max expected speed (e.g., 0.5 rad/s)
        # We use a static divisor so 0.05 rad/s looks like 0.1, not 100.0
        obs_omega = self.omega / self.max_ang_velo
        
        # 3. B-Field -> Scale by Earth's max field (~60 microTesla)
        obs_b_field = self.B_body / self.B_NORM
        
        # 4. Dipole -> Already scaled by max_dipole_moment in the step function logic
        # But we want the observation to be [-1, 1], so we divide by max_dipole_moment
        obs_dipole = self.actual_dipole / self.max_dipole_moment
        
        return np.concatenate([obs_orientation, obs_omega, obs_b_field, obs_dipole]).astype(np.float32)

    def step(self, action):
        dt = self.h * self.frameskip_num
        self.sim_time += dt
        current_date = self.sim_epoch + timedelta(seconds=self.sim_time)
        
        # Propagate Orbital Elements
        self.raan_rad += self.raan_dot * dt
        self.arg_perigee_rad += self.arg_perigee_dot * dt
        self.raan_rad %= (2 * np.pi)
        self.arg_perigee_rad %= (2 * np.pi)

        # Get B-field
        pos_eci = keplerian_to_eci(
            self.semi_major_axis_m, self.eccentricity, self.inclination_rad, 
            self.raan_rad, self.arg_perigee_rad, self.sim_time
        )

        if self.magnetic_model == 'igrf':
            B_eci = get_magnetic_field_igrf(pos_eci, current_date)
        elif self.magnetic_model == 'dipole':
            B_eci = tilted_dipole_magnetic_field(pos_eci)
        else:
            return ValueError(f"Unknown magnetic model: {self.magnetic_model}")
        
        # Action Processing
        dipole_target = self.max_dipole_moment * np.clip(action.astype(np.float64), -1.0, 1.0)
        # Simple Low-pass filter for coil hysteresis
        alpha = self.remanence_factor
        self.actual_dipole = alpha * self.actual_dipole + (1 - alpha) * dipole_target

        # Dynamics Propagation (RK4)
        for _ in range(self.frameskip_num):
            q_inertial_to_body = quat_inverse(self.q_attitude)
            self.B_body = quat_rotate(q_inertial_to_body, B_eci)
            
            torque_gg = get_gravity_gradient_torque(pos_eci, self.q_attitude, self.I)
            torque_mag = np.cross(self.actual_dipole, self.B_body)
            total_torque = torque_mag + torque_gg
            
            self.omega, self.q_attitude = RK4_omega_quat(
                self.h, self.omega, self.q_attitude, total_torque, self.I
            )

            self.omega = np.clip(self.omega, -2.0, 2.0)
        
        self.nsteps += 1
        
        # --- Observation Construction ---
        if self.q_attitude[3] < 0:
            self.q_attitude = -self.q_attitude

        # Double cover check for angle error calculation
        # q and -q represent same attitude, but we want the 'short' way
        # Since we forced w > 0 above, 2*arccos(w) gives the angle [0, pi]
        curr_angle_error = 2 * np.arccos(np.clip(self.q_attitude[3], -1.0, 1.0))
        omega_magnitude = np.linalg.norm(self.omega)
        
        rot_matrix = quat_to_rot_matrix(self.q_attitude)
        obs_orientation = rot_matrix[:, :2].flatten() # First two columns (6 floats)

        # self.state = np.concatenate([
        #     obs_orientation, 
        #     self.omega / self.OMEGA_NORM, 
        #     self.B_body / self.B_NORM, 
        #     self.actual_dipole / self.max_dipole_moment
        # ]).astype(np.float32)
        self.state = self._get_obs()

        # # --- REVISED REWARD FUNCTION ---
        
        # # 1. Continuous Distance Penalty (The Driver)
        # # Instead of Gaussian bonuses, we punish error linearly. 
        # # This provides a gradient everywhere.
        # # Scale: -1.0 approx when error is max (pi)
        # rew_ang = -1.0 * (curr_angle_error / np.pi)**2

        # # 2. The Dynamic "D-Controller" (Progress)
        # # Calculate change in error. 
        # # Positive = Good (got closer), Negative = Bad (drifted away)
        # error_change = self.prev_angle_error - curr_angle_error
        # error_change = np.clip(error_change, -0.5, 0.5) 
        # self.prev_angle_error = curr_angle_error
        
        # # Scale this up! The change per step (0.2s) is tiny, so we need a large multiplier
        # # to make it visible to the optimizer.
        # rew_progress = 50.0 * error_change 
        
        #  # 3. The Dampener (Energy Management)
        # # We ONLY penalize high angular velocity if we are already close to the target.
        # # If error is large (>10 deg), we allow high velocity (rew_omega approx 0).
        # # If error is small, we punish velocity to force braking.
        # close_to_target = 1.0 if curr_angle_error < np.deg2rad(10.0) else 0.0
        # rew_omega = -0.5 * close_to_target * (omega_magnitude / self.max_ang_velo)

        # # 4. Action Magnitude Penalty (Power Saving)
        # # Small penalty to encourage minimal control effort when stable
        # rew_act = - 0.05 * np.sum(np.square(action))

        # 1. Orientation Error (The main driver)
        # Non-linear penalty encourages fine control near the goal.
        # -1.0 at 180 degrees error, -0.25 at 90 degrees, 0.0 at 0 degrees.
        rew_ang = -1.0 * (curr_angle_error / np.pi)

        # 2. Angular Velocity Penalty (Damping)
        # Apply continuously.
        rew_omega = -5.0 * (omega_magnitude  / self.max_ang_velo)

        # 3. Action Penalty (Regulate energy)
        rew_act = -0.01 * np.sum(np.square(action))

        # 4. Dense Stability Bonus (Gaussian)
        # This replaces the discrete threshold and the sparse bonus.
        # It guides the agent into the "pocket" smoothly.
        # Returns ~4.0 when error < 5 deg and omega near 0.
        rew_progress = 5.0 * np.exp(-5.0 * (curr_angle_error / np.pi)**2) * np.exp(-1.0 * (omega_magnitude / self.max_ang_velo)**2)

        # 4. Success / Stability Logic
        angle_success_threshold = np.deg2rad(5.0)  # Tighten slightly
        omega_success_threshold = np.deg2rad(3.0)
        
        is_stable = (curr_angle_error < angle_success_threshold) and \
                    (omega_magnitude < omega_success_threshold)

        if is_stable:
            self.stable_steps_counter += 1
        else:
            self.stable_steps_counter = 0

        # Composite Step Reward
        # Weighted sum. 
        # We value Angle more than Omega, but Omega must be controlled.
        reward = rew_ang + rew_omega + rew_act + rew_progress

        # --- TERMINATION ---
        done = False
        truncated = False

        if self.stable_steps_counter >= self.required_stable_steps:
            done = True
            # Big terminal reward to incentivize reaching the state quickly
            # Normalized somewhat so it doesn't break value estimation
            reward += 100.0 
        
        if self.nsteps >= self.max_episode_steps:
            truncated = True

        # Scaling: We want the total episode return to be roughly in range [-100, 100] usually.
        # Current step reward is approx -1.5 to +1.0. 
        # No need for arbitrary 0.1 scaling if we balance the components.
        
        info = {
            "err_deg": np.rad2deg(curr_angle_error),
            "omega_mag": omega_magnitude,
            "rew_ang": rew_ang,
            "rew_omega": rew_omega,
            "rew_act": rew_act,
            "rew_progress": rew_progress
        }
                
        return self.state, reward, done, truncated, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.nsteps = 0
        self.stable_steps_counter = 0
        
        # Randomized Initial Conditions
        self.scale = options.get('omega_scale', 0.1) if options else 0.1
        
        # Random initial tumble
        max_initial_omega = self.scale * self.max_ang_velo
        self.omega = self.np_random.uniform(low=-max_initial_omega, high=max_initial_omega, size=(3,))

        # Randomize Orbit slightly
        alt_km_rand = 550.0 + self.np_random.uniform(-50.0, 50.0)
        self.semi_major_axis_m = R_EARTH + alt_km_rand * 1e3
        self.raan_rad = self.np_random.uniform(0, 2 * np.pi)
        self.arg_perigee_rad = self.np_random.uniform(0, 2 * np.pi)
        orbital_period = 2 * np.pi * np.sqrt(self.semi_major_axis_m**3 / MU_EARTH)
        self.sim_time = self.np_random.uniform(0, orbital_period)
        current_date = self.sim_epoch + timedelta(seconds=self.sim_time)

        self.actual_dipole = np.array([0., 0., 0.])

        # Random Attitude
        max_initial_angle = self.min_angle_slew + (self.max_angle_slew - self.min_angle_slew) * self.scale
        goal_aa = randomAxisAngle(0, max_initial_angle)
        self.q_attitude = axisAngleToQuat(goal_aa)
        
        # Initial B-field
        pos_eci = keplerian_to_eci(
            self.semi_major_axis_m, self.eccentricity, self.inclination_rad, 
            self.raan_rad, self.arg_perigee_rad, self.sim_time
        )
        if self.magnetic_model == 'igrf':
            B_eci = get_magnetic_field_igrf(pos_eci, current_date)
        else:
            B_eci = tilted_dipole_magnetic_field(pos_eci)
            
        q_inertial_to_body = quat_inverse(self.q_attitude)
        self.B_body = quat_rotate(q_inertial_to_body, B_eci)

        # Standardize quaternion
        if self.q_attitude[3] < 0:
            self.q_attitude = -self.q_attitude

        self.prev_angle_error = 2 * np.arccos(np.clip(self.q_attitude[3], -1.0, 1.0))
            
        rot_matrix = quat_to_rot_matrix(self.q_attitude)
        obs_orientation = rot_matrix[:, :2].flatten()

        # self.state = np.concatenate([
        #     obs_orientation, 
        #     self.omega / self.OMEGA_NORM, 
        #     self.B_body / self.B_NORM, 
        #     self.actual_dipole / self.max_dipole_moment
        # ]).astype(np.float32)
        self.state = self._get_obs()
        
        self.steps_beyond_done = None

        return self.state, {}