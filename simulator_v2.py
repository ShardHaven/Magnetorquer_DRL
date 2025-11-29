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
W_EARTH = 7.2921150e-5  # Earth's rotation rate in rad/s
J2_EARTH = 0.0010826267

class AttitudeControlEnv(gym.Env):

    def __init__(self, steps=2000, magnetic_model='dipole'):

        self.magnetic_model = magnetic_model
        self.required_stable_steps = 100
        self.stable_steps_counter = 0
        self.scale = 0.1

        # SIMULATION TIME PARAMETERS
        self.sim_epoch = datetime(2024, 1, 1, 0, 0, 0) # Set a start date for the simulation
        self.sim_time = 0.0 # Seconds from epoch
        self.h = 1/10; self.frameskip_num = 10
        self.max_angle_slew = 150.; self.min_angle_slew = 30.
        high = np.ones(10, dtype=np.float32)
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)
        
        # ORBITAL PARAMETERS (Sun-synchronous LEO with J2 perturbations)
        altitude_km = 550.0
        a = R_EARTH + altitude_km * 1e3
        e = 0.001
        i_rad = np.deg2rad(97.6)

        self.initial_semi_major_axis_m = a

        # Eccentricity (e): 0 for circular, <0.01 is "near-circular"
        self.initial_eccentricity = e

        # Inclination (i): Angle of the orbit plane from the equator.
        self.initial_inclination_rad = i_rad # Typical Sun-Synchronous Orbit (SSO)

        # Right Ascension of the Ascending Node (RAAN, Ω): Rotates the orbit plane around the Z-axis.
        self.initial_raan_rad = np.deg2rad(45.0)

        # Argument of Perigee (ω): Rotates the ellipse within the orbit plane.
        self.initial_arg_perigee_rad = np.deg2rad(10.0)

        self.semi_major_axis_m = self.initial_semi_major_axis_m
        self.eccentricity = self.initial_eccentricity
        self.inclination_rad = self.initial_inclination_rad
        self.raan_rad = self.initial_raan_rad
        self.arg_perigee_rad = self.initial_arg_perigee_rad

        n = np.sqrt(MU_EARTH / a**3)  # Mean motion
        p = a * (1 - e**2)  # Semi-latus rectum
        K = (3/2) * J2_EARTH * (R_EARTH**2 / p**2) * n
        
        self.raan_dot = -K * np.cos(i_rad)  # rad/s
        self.arg_perigee_dot = K * (2 - 5/2 * np.sin(i_rad)**2) # rad/s

        # SATELLITE PARAMETERS
        mass = 1.33 # kg
        side_length = 0.1 # meters
        I_val = (1/6) * mass * side_length**2 # assume symmetry for now
        self.I = np.array([I_val, I_val, I_val])

        # MAGNETORQUER PARAMETERS
        self.max_dipole_moment = 1.0 # A·m²
        self.remanence_factor = 0.9 # ~10 second lag time
        self.actual_dipole = np.array([0., 0., 0.])
        
        # Action space: magnetic dipole moment for each of the 3 axes
        self.action_space = spaces.Box(-1.0, 1.0, (3,), dtype=np.float32)
        self.max_episode_steps = steps
        self.max_ang_velo = 0.5  # rad/s
        self.B_NORM = 6.0e-5  # Approximate max magnetic field strength of Earth in Tesla
        self.OMEGA_NORM = self.max_ang_velo

        self.steps_beyond_done = None

    def step(self, action):
        # Propagate time and calculate current date
        dt = self.h * self.frameskip_num
        self.sim_time += dt
        current_date = self.sim_epoch + timedelta(seconds=self.sim_time)
        self.raan_rad += self.raan_dot * dt
        self.arg_perigee_rad += self.arg_perigee_dot * dt
        self.raan_rad %= (2 * np.pi)
        self.arg_perigee_rad %= (2 * np.pi)

        # Propagate orbit and find magnetic field in ECI using IGRF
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
        
        # Agent action is the desired dipole moment, accounting for rememberance
        dipole_moment = self.max_dipole_moment * np.clip(action.astype(np.float64), -1.0, 1.0)
        alpha = self.remanence_factor
        self.actual_dipole = alpha * self.actual_dipole + (1 - alpha) * dipole_moment

        # Propagate dynamics
        for _ in range(self.frameskip_num):
            # Update Attitude-dependent vectors
            q_inertial_to_body = quat_inverse(self.q_attitude)
            
            # Rotate B-field into NEW body frame
            self.B_body = quat_rotate(q_inertial_to_body, B_eci)
            
            # Recalculate Gravity Gradient (depends on new attitude)
            torque_gg = get_gravity_gradient_torque(pos_eci, self.q_attitude, self.I)
            
            # Recalculate Magnetic Torque
            torque_mag = np.cross(self.actual_dipole, self.B_body)
            
            # Total Torque
            total_torque = torque_mag + torque_gg
            
            # RK4 Step
            self.omega, self.q_attitude = RK4_omega_quat(
                self.h, self.omega, self.q_attitude, total_torque, self.I
            )
        
        self.nsteps += 1
        
        # Normalize vectors (expected to be between -1.0 and 1.0)
        omega_normalized = self.omega / self.OMEGA_NORM
        B_normalized = self.B_body / self.B_NORM

        if self.q_attitude[3] < 0:
            self.q_attitude = -self.q_attitude
        self.state = np.concatenate([self.q_attitude, omega_normalized, B_normalized]).astype(np.float32)
        
        curr_angle_error = 2 * np.arccos(np.clip(self.q_attitude[3], -1.0, 1.0))
        omega_magnitude = np.linalg.norm(self.omega)

        # Success conditions
        angle_success_threshold = np.deg2rad(10.0)
        omega_success_threshold = np.deg2rad(3.0)
        omega_success_threshold = np.deg2rad(3.0)
        is_stable = curr_angle_error < angle_success_threshold and omega_magnitude < omega_success_threshold

        if is_stable:
            self.stable_steps_counter += 1
        else:
            self.stable_steps_counter = 0

        # Define Terminal (Done) Conditions
        done = bool(
            omega_magnitude > self.max_ang_velo or
            self.stable_steps_counter >= self.required_stable_steps or
            self.nsteps >= self.max_episode_steps
        )

        # Calculate Per-Step Penalties
        w_angle = 1.0 
        w_omega = 0.5
        w_power = 0.001
        w_stability = 4
        
        # Normalize each penalty by its maximum possible value.
        # Max angle error is pi radians.
        max_angle_error_sq = np.pi**2
        # penalty_angle = w_angle * (curr_angle_error**2 / max_angle_error_sq)
        # r_orient = 1 - curr_angle_error / np.pi
        r_orient = np.exp(-5.0 * (curr_angle_error / np.pi)**2)

        # Max omega is self.max_ang_velo.
        max_omega_sq = self.max_ang_velo**2
        # penalty_omega = w_omega * (omega_magnitude**2 / max_omega_sq)
        # r_omega = 1.0 - np.clip(omega_magnitude / self.max_ang_velo, 0.0, 1.0)
        r_omega = np.exp(-5.0 * (omega_magnitude / self.max_ang_velo)**2)

        # Max action norm squared is 3.0 (for action space [-1, 1] on 3 axes).
        max_power_sq = 3.0 
        # penalty_power = w_power * (np.linalg.norm(action)**2 / max_power_sq)
        r_act = (np.linalg.norm(action)**2 / max_power_sq)

        # The agent gets a +1 reward for being stable, otherwise it's penalized.
        # reward = 1.0 if is_stable else -(penalty_angle + penalty_omega + penalty_power + living_penalty)
        reward = w_omega * r_omega + w_angle * r_orient - w_power * r_act

        if is_stable:
            reward += 2.0

        # Define the scale of the terminal rewards. This is now the largest reward/penalty possible.
        TERMINAL_REWARD_SCALE = 500

        truncated = False

        if done and self.steps_beyond_done is None:
            self.steps_beyond_done = 0
            
            if omega_magnitude > self.max_ang_velo:
                # Failure penalty is a large, fixed negative value.
                reward -= TERMINAL_REWARD_SCALE
                
            elif self.stable_steps_counter >= self.required_stable_steps:
                # Success bonus keeps the incentive for speed, but is scaled.
                time_bonus = self.max_episode_steps - self.nsteps
                reward += TERMINAL_REWARD_SCALE + 4.0 * time_bonus # finishing fast gives higher reward than continuing
                
            elif self.nsteps >= self.max_episode_steps:
                # Timeout penalty is a medium, fixed negative value.
                truncated = True
                reward += 0
        elif done:
            # Handle calls to step() after the episode is already done.
            if self.steps_beyond_done == 0:
                logger.warn("You are calling 'step()' even though this "
                        "environment has already returned done = True. You "
                        "should always call 'reset()' once you receive "
                        "'done = True' -- any further steps are undefined "
                        "behavior.") 
            self.steps_beyond_done += 1
            reward = 0.0

        info = {
            "reward_orient": w_angle * r_orient,
            "reward_omega": w_omega * r_omega,
            "reward_act": w_power * r_act,
            "reward_bonus": 2.0 if is_stable else 0.0,
            "angle_error_deg": np.rad2deg(curr_angle_error),
            "omega_mag": omega_magnitude
        }
                
        return self.state, reward * 0.1, done, truncated, info # scale rewards

        info = {
            "reward_orient": w_angle * r_orient,
            "reward_omega": w_omega * r_omega,
            "reward_act": w_power * r_act,
            "reward_bonus": 2.0 if is_stable else 0.0,
            "angle_error_deg": np.rad2deg(curr_angle_error),
            "omega_mag": omega_magnitude
        }
                
        return self.state, reward * 0.1, done, truncated, info # scale rewards

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.nsteps = 0
        self.stable_steps_counter = 0
        
        # Randomize Initial Angular Velocity (Detumbling)
        self.scale = 0.1
        if options is not None and 'omega_scale' in options:
            self.scale = options['omega_scale']
        max_initial_omega = self.scale * self.max_ang_velo
        self.omega = self.np_random.uniform(low=-max_initial_omega, high=max_initial_omega, size=(3,))

        # Randomize Orbital Parameters for Magnetic Field Diversity
        # Randomize altitude (+/- 50km around nominal 550km)
        alt_km_rand = 550.0 + self.np_random.uniform(-50.0, 50.0)
        self.semi_major_axis_m = R_EARTH + alt_km_rand * 1e3
        
        # Randomize the orientation of the orbital plane
        self.raan_rad = self.np_random.uniform(0, 2 * np.pi)
        
        # Keep other J2 parameters constant for simplicity
        self.inclination_rad = self.initial_inclination_rad 
        self.eccentricity = self.initial_eccentricity
        self.arg_perigee_rad = self.np_random.uniform(0, 2 * np.pi)

        # 3. Randomize Starting Position in Orbit
        orbital_period = 2 * np.pi * np.sqrt(self.semi_major_axis_m**3 / MU_EARTH)
        self.sim_time = self.np_random.uniform(0, orbital_period)
        
        # Reset to epoch date
        current_date = self.sim_epoch + timedelta(seconds=self.sim_time)

        # Reset dipole moment
        self.actual_dipole = np.array([0., 0., 0.])

        # Create a random initial orientation
        goal_aa = randomAxisAngle(self.min_angle_slew, self.max_angle_slew)
        self.q_attitude = axisAngleToQuat(goal_aa)
        
        # Calculate initial magnetic field for the first state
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
        q_inertial_to_body = quat_inverse(self.q_attitude)
        self.B_body = quat_rotate(q_inertial_to_body, B_eci)

        # Normalize vectors (expected to be between -1.0 and 1.0)
        omega_normalized = self.omega / self.OMEGA_NORM
        B_normalized = self.B_body / self.B_NORM
        
        if self.q_attitude[3] < 0:
            self.q_attitude = -self.q_attitude
        self.state = np.concatenate([self.q_attitude, omega_normalized, B_normalized]).astype(np.float32)
        self.steps_beyond_done = None

        return self.state, {}
    
# ==============================================================================
# Test run (manual performance timing)
# ==============================================================================
if __name__ == '__main__':
    import time

    def run_simulation_test_with_timing():
        """Wraps the simulation logic and adds manual timing for key sections."""
        env = AttitudeControlEnv()
        obs, info = env.reset()
        print("Initial Observation:", obs)

        total_time_igrf = 0.0
        total_time_dynamics = 0.0
        
        num_steps = 500
        for i in range(num_steps):
            action = env.action_space.sample()

            # Orbital and Magnetic Field Calculations
            start_time_igrf = time.perf_counter()
            
            dt = env.h * env.frameskip_num
            env.sim_time += dt
            current_date = env.sim_epoch + timedelta(seconds=env.sim_time)
            env.raan_rad = (env.raan_rad + env.raan_dot * dt) % (2 * np.pi)
            env.arg_perigee_rad = (env.arg_perigee_rad + env.arg_perigee_dot * dt) % (2 * np.pi)

            pos_eci = keplerian_to_eci(
                env.semi_major_axis_m, env.eccentricity, env.inclination_rad, 
                env.raan_rad, env.arg_perigee_rad, env.sim_time
            )
            B_eci = get_magnetic_field_igrf(pos_eci, current_date)
            
            end_time_igrf = time.perf_counter()
            total_time_igrf += (end_time_igrf - start_time_igrf)

            dipole_moment = env.max_dipole_moment * np.clip(action.astype(np.float64), -1.0, 1.0)
            alpha = env.remanence_factor
            env.actual_dipole = alpha * env.actual_dipole + (1 - alpha) * dipole_moment

            # Dynamics Propagation
            start_time_dynamics = time.perf_counter()

            for _ in range(env.frameskip_num):
                q_inertial_to_body = quat_inverse(env.q_attitude)
                B_body = quat_rotate(q_inertial_to_body, B_eci)
                torque_gg = get_gravity_gradient_torque(pos_eci, env.q_attitude, env.I)
                torque_mag = np.cross(env.actual_dipole, B_body)
                total_torque = torque_mag + torque_gg
                env.omega, env.q_attitude = RK4_omega_quat(
                    env.h, env.omega, env.q_attitude, total_torque, env.I
                )
            
            end_time_dynamics = time.perf_counter()
            total_time_dynamics += (end_time_dynamics - start_time_dynamics)
            if (i + 1) % 100 == 0:
                print(f"Completed step {i+1}/{num_steps}")

        env.close()
        
        total_time = total_time_igrf + total_time_dynamics
        print("\n--- Performance Analysis Report ---")
        print(f"Total time for {num_steps} steps: {total_time:.4f} seconds")
        print("-" * 35)
        print(f"Time in IGRF Model:      {total_time_igrf:.4f} seconds ({total_time_igrf / total_time * 100:.2f}%)")
        print(f"Time in Dynamics Loop:   {total_time_dynamics:.4f} seconds ({total_time_dynamics / total_time * 100:.2f}%)")
        print("-" * 35)
        print(f"Average time per step: {total_time / num_steps * 1000:.2f} ms")

    run_simulation_test_with_timing()