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
# JIT-Compiled Helper Functions (No changes here)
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
def keplerian_to_eci_and_vel(a, e, i, raan, argp, t):
    """Calculates satellite ECI position and velocity from Keplerian elements."""
    mean_motion = np.sqrt(MU_EARTH / a**3)
    mean_anomaly = mean_motion * t
    E = mean_anomaly
    for _ in range(8):
        f = E - e * np.sin(E) - mean_anomaly
        f_prime = 1 - e * np.cos(E)
        E = E - f / f_prime

    # Calculate true anomaly and radius
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    r = a * (1 - e * np.cos(E))

    # Position and velocity in the perifocal frame
    o = np.array([r * np.cos(nu), r * np.sin(nu), 0.0])
    o_dot = np.array([-np.sin(E), np.sqrt(1 - e**2) * np.cos(E), 0.0]) * (a * mean_motion / (1 - e * np.cos(E)))
    
    # Rotation matrix from perifocal to ECI
    cO, sO = np.cos(raan), np.sin(raan)
    co, so = np.cos(argp), np.sin(argp)
    ci, si = np.cos(i), np.sin(i)
    R = np.array([ [cO*co - sO*ci*so, -cO*so - sO*ci*co, sO*si], [sO*co + cO*ci*so, -sO*so + cO*ci*co, -cO*si], [si*so, si*co, ci] ])

    # Position and velocity in ECI frame
    r_eci = R @ o
    v_eci = R @ o_dot
    return r_eci, v_eci

@jit(nopython=True)
def get_atmospheric_drag_torque(pos_eci, vel_eci, q_attitude, cp_cm_offset, C_d, area):
    """Calculates the atmospheric drag disturbance torque."""
    # 1. Calculate atmospheric density (simple exponential model)
    alt = np.linalg.norm(pos_eci) - R_EARTH
    rho0 = 1.225  # Sea-level density kg/m^3
    H = 8500.0    # Approximate scale height for LEO in m
    rho = rho0 * np.exp(-alt / H)
    
    # 2. Calculate velocity relative to the co-rotating atmosphere
    v_atm = np.cross(np.array([0, 0, W_EARTH]), pos_eci)
    v_rel = vel_eci - v_atm
    v_rel_mag = np.linalg.norm(v_rel)
    
    # 3. Calculate drag force in ECI frame
    force_drag_eci = -0.5 * rho * v_rel_mag**2 * C_d * area * (v_rel / v_rel_mag)
    
    # 4. Rotate drag force into the body frame
    q_inertial_to_body = quat_inverse(q_attitude)
    force_drag_body = quat_rotate(q_inertial_to_body, force_drag_eci)
    
    # 5. Calculate torque
    torque_drag = np.cross(cp_cm_offset, force_drag_body)
    
    return torque_drag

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

@jit(nopython=True)
def get_srp_torque(pos_eci, q_attitude, sun_vector_eci, srp_cp_cm_offset, C_r, area):
    """Calculates the solar radiation pressure disturbance torque, including eclipse check."""
    # Eclipse Check: Is the satellite in Earth's shadow?
    # Project satellite position onto the sun vector. If projection is negative, it's on the night side.
    proj = np.dot(pos_eci, sun_vector_eci)
    if proj < 0:
        # Check if it's within the Earth's cylindrical shadow
        dist_sq = np.linalg.norm(pos_eci)**2 - proj**2
        if dist_sq < R_EARTH**2:
            return np.array([0.0, 0.0, 0.0])  # In eclipse, no SRP torque

    # 2. Calculate SRP force (acts in the direction of the sun vector)
    force_srp_eci = P_SUN * C_r * area * sun_vector_eci
    
    # 3. Rotate force into the body frame
    q_inertial_to_body = quat_inverse(q_attitude)
    force_srp_body = quat_rotate(q_inertial_to_body, force_srp_eci)
    
    # 4. Calculate torque
    torque_srp = np.cross(srp_cp_cm_offset, force_srp_body)
    
    return torque_srp

# ==============================================================================
# Magnetic Field Model and Coordinate Transforms
# ==============================================================================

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
P_SUN = 4.56e-6 # Solar radiation pressure at 1 AU in N/m²

class AttitudeControlEnv(gym.Env):

    def __init__(self, steps=500):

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

        # Eccentricity (e): 0 for circular, <0.01 is near-circular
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
        self.arg_perigee_dot = K * (5/2 * np.sin(i_rad)**2 - 2) # rad/s

        # SATELLITE PARAMETERS
        mass = 1.33 # kg
        side_length = 0.1 # meters
        I_val = (1/6) * mass * side_length**2
        self.I = np.array([I_val, I_val, I_val])

        # MAGNETORQUER PARAMETERS
        self.max_dipole_moment = 1.0 # A·m²
        self.remanence_factor = 0.95
        self.actual_dipole = np.array([0., 0., 0.])

        # DRAG PARAMETERS
        self.C_d = 2.2  # Coefficient of drag
        self.cross_sectional_area = side_length**2 # 0.1m * 0.1m
        self.cp_cm_offset = np.array([0.0, 0.0, 0.0]) # Assume perfect alignment for simplicity

        # SRP PARAMETERS
        self.C_r = 1.4 # Coefficient of reflectivity
        self.srp_cp_cm_offset = np.array([0.0, 0.0, 0.0]) # Assume perfect alignment for simplicity
        sun_vec = np.array([1.0, 0.0, 0.0])
        self.sun_vector_eci = sun_vec / np.linalg.norm(sun_vec)

        # SENSOR PARAMETERS
        self.gyro_noise_std = np.deg2rad(0.1)  # rad/s, measurement noise
        self.gyro_bias_std = np.deg2rad(0.01)  # rad/s, initial bias
        self.gyro_bias_walk_std = np.deg2rad(0.001) # rad/s per sqrt(s), bias drift
        self.gyro_bias = np.array([0.0, 0.0, 0.0])
        self.mag_noise_std = 1e-7  # Tesla, measurement noise
        
        # Action space: magnetic dipole moment for each of the 3 axes
        self.action_space = spaces.Box(-1.0, 1.0, (3,), dtype=np.float32)
        self.max_episode_steps = steps
        self.max_ang_velo = 0.5  # rad/s
        self.B_NORM = 6.0e-5  # Approximate max magnetic field strength in Tesla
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
        pos_eci, vel_eci = keplerian_to_eci_and_vel(
            self.semi_major_axis_m, self.eccentricity, self.inclination_rad, 
            self.raan_rad, self.arg_perigee_rad, self.sim_time
        )

        # Get torque caused by gravity gradient
        torque_gg = get_gravity_gradient_torque(pos_eci, self.q_attitude, self.I)

        # Get atmospheric drag torque
        torque_drag = get_atmospheric_drag_torque(pos_eci, vel_eci, self.q_attitude, self.cp_cm_offset, self.C_d, self.cross_sectional_area)

        # Get solar radiation pressure torque
        torque_srp = get_srp_torque(pos_eci, self.q_attitude, self.sun_vector_eci, self.srp_cp_cm_offset, self.C_r, self.cross_sectional_area)

        # Get magnetic field in ECI frame
        B_eci = get_magnetic_field_igrf(pos_eci, current_date)

        # Rotate B-field into satellite's body frame
        q_inertial_to_body = quat_inverse(self.q_attitude)
        self.B_body = quat_rotate(q_inertial_to_body, B_eci)
        
        # Agent action is the desired dipole moment, accounting for rememberance
        dipole_moment = self.max_dipole_moment * np.clip(action.astype(np.float64), -1.0, 1.0)
        alpha = self.remanence_factor
        self.actual_dipole = alpha * self.actual_dipole + (1 - alpha) * dipole_moment

        # Calculate torque: tau = M x B
        torque = np.cross(self.actual_dipole, self.B_body)
        
        torque += (torque_gg + torque_drag + torque_srp)

        # Propagate dynamics
        for _ in range(self.frameskip_num):
            self.omega, self.q_attitude = RK4_omega_quat(
                self.h, self.omega, self.q_attitude, torque, self.I
            )
        
        self.nsteps += 1
        
        bias_walk = self.np_random.normal(scale = self.gyro_bias_walk_std * np.sqrt(dt), size=(3,))
        self.gyro_bias += bias_walk
        gyro_noise = self.np_random.normal(scale=self.gyro_noise_std, size=(3,))
        omega_obs = self.omega + self.gyro_bias + gyro_noise

        mag_noise = self.np_random.normal(scale=self.mag_noise_std, size=(3,))
        B_obs = self.B_body + mag_noise

        # Normalize vectors (expected to be between -1.0 and 1.0)
        omega_normalized = omega_obs / self.OMEGA_NORM
        B_normalized = B_obs / self.B_NORM

        self.state = np.concatenate([self.q_attitude, omega_normalized, B_normalized]).astype(np.float32)
        
        curr_angle_error = 2 * np.arccos(np.clip(self.q_attitude[3], -1.0, 1.0))
        omega_magnitude = np.linalg.norm(self.omega)

        # Weights for each reward component
        w_angle = 1
        w_omega = 0.1
        w_power = 0.01

        # Reward for being close to the target attitude (higher is better)
        # Using squared error to penalize larger deviations more heavily
        reward_angle = np.exp(-w_angle * curr_angle_error**2)

        # Penalty for high angular velocity (damping term)
        penalty_omega = w_omega * omega_magnitude**2

        # Penalty for power usage (proportional to action squared)
        penalty_power = w_power * np.linalg.norm(action)**2
        
        # 3. Calculate total step reward
        reward = reward_angle - penalty_omega - penalty_power

        done = bool(omega_magnitude > self.max_ang_velo or self.nsteps >= self.max_episode_steps)
        
        if done:
            if self.steps_beyond_done is None:
                self.steps_beyond_done = 0
                if omega_magnitude > self.max_ang_velo:
                    reward = -100.0  # Penalty for instability
                elif curr_angle_error < np.deg2rad(1.0) and omega_magnitude < np.deg2rad(1.0):
                    reward = 100.0   # Reward for success
                else:
                    reward = -50.0   # Penalty for timing out
            else:
                # The agent is trying to step even after the episode has finished
                if self.steps_beyond_done == 0:
                    logger.warn(
                        "You are calling 'step()' even though this "
                        "environment has already returned done = True. You "
                        "should always call 'reset()' once you receive "
                        "'done = True' -- any further steps are undefined "
                        "behavior."
                    )
                self.steps_beyond_done += 1
                reward = 0.0
        return self.state, reward, done, False, {}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.nsteps = 0

        # Randomize gyro bias
        self.gyro_bias = self.np_random.normal(scale=self.gyro_bias_std, size=(3,))
        
        # Randomize initial angular velocity (detumbling)
        max_initial_omega = 0.1 * self.max_ang_velo
        self.omega = self.np_random.uniform(low=-max_initial_omega, high=max_initial_omega, size=(3,))

        # Randomize orbital parameters for magnetic field diversity
        # Randomize altitude (+/- 50km around nominal 550km)
        alt_km_rand = 550.0 + self.np_random.uniform(-50.0, 50.0)
        self.semi_major_axis_m = R_EARTH + alt_km_rand * 1e3
        
        # Randomize the orientation of the orbital plane
        self.raan_rad = self.np_random.uniform(0, 2 * np.pi)
        
        # Keep other J2 parameters constant for simplicity
        self.inclination_rad = self.initial_inclination_rad 
        self.eccentricity = self.initial_eccentricity
        self.arg_perigee_rad = self.np_random.uniform(0, 2 * np.pi)

        # Randomize starting position in orbit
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
        pos_eci, _ = keplerian_to_eci_and_vel(
            self.semi_major_axis_m, self.eccentricity, self.inclination_rad, 
            self.raan_rad, self.arg_perigee_rad, self.sim_time
        )
        B_eci = get_magnetic_field_igrf(pos_eci, current_date)
        q_inertial_to_body = quat_inverse(self.q_attitude)
        self.B_body = quat_rotate(q_inertial_to_body, B_eci)

        # Create noisy observations
        gyro_noise = self.np_random.normal(scale=self.gyro_noise_std, size=(3,))
        omega_obs = self.omega + self.gyro_bias + gyro_noise
        mag_noise = self.np_random.normal(scale=self.mag_noise_std, size=(3,))
        B_body_obs = self.B_body + mag_noise

        # Normalize vectors (expected to be between -1.0 and 1.0)
        omega_normalized = omega_obs / self.OMEGA_NORM
        B_normalized = B_body_obs / self.B_NORM
        
        self.state = np.concatenate([self.q_attitude, omega_normalized, B_normalized]).astype(np.float32)
        self.steps_beyond_done = None

        return self.state, {}
    
# ==============================================================================
# Test run (to be changed later)
# ==============================================================================
if __name__ == '__main__':
    env = AttitudeControlEnv()
    obs, info = env.reset()
    print("Initial Observation:", obs)
    total_reward = 0
    for i in range(1000):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated; total_reward += reward
        if (i+1) % 100 == 0: print(f"Step: {i+1}, Reward: {reward:.2f}, Total Reward: {total_reward:.2f}")
        if done: print(f"Episode finished after {i+1} steps."); break
    env.close()