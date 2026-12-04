import numpy as np
import argparse
from simulator_v2 import AttitudeControlEnv, quat_multiply, quat_inverse

def get_pd_action(env):
    """
    Calculates a Magnetic Dipole action using a simple PD Control Law.
    Control Law: Torque_req = -Kp * error_vector - Kd * omega
    Magnetorquer Law: m = (B x Torque_req) / |B|^2
    """
    
    # 1. TUNING GAINS
    # Kp: Proportional gain (pulls towards target)
    # Kd: Derivative gain (stops spinning)
    Kp = 0.05 
    Kd = 0.50

    # 2. CALCULATE ERROR VECTOR
    # The target is Identity [0, 0, 0, 1]
    # The error quaternion is just q_attitude (since target is identity)
    # The vector part (x, y, z) of the quaternion is roughly proportional to angle error for small angles.
    # Note: We use sign(w) to handle double-cover
    q = env.q_attitude
    if q[3] < 0:
        q = -q
    
    # Error vector (q_v) points along the axis of rotation required to go to identity
    error_vec = q[:3] 
    
    # 3. CALCULATE REQUIRED TORQUE (PD Law)
    # We want T that opposes error and omega.
    # Note: omega is in Body frame. q error is in Body frame (relative to Inertial).
    omega = env.omega
    torque_req = -Kp * error_vec - Kd * omega
    
    # 4. CALCULATE MAGNETIC DIPOLE (Cross Product Law)
    # m = (B_body x T_req) / |B|^2
    # This generates the component of T_req that is perpendicular to B.
    B_body = env.B_body
    B_norm_sq = np.dot(B_body, B_body)
    
    if B_norm_sq < 1e-15:
        return np.zeros(3)
        
    dipole = np.cross(B_body, torque_req) / B_norm_sq
    
    # 5. NORMALIZE TO ACTION SPACE [-1, 1]
    # The env expects action in range [-1, 1], which is scaled by max_dipole
    action = dipole / env.max_dipole_moment
    
    return np.clip(action, -1.0, 1.0)

def run_test(episodes=1):
    env = AttitudeControlEnv(steps=2000, magnetic_model='dipole')
    
    print(f"=======================================")
    print(f"PHYSICS DEBUGGER: PD CONTROLLER TEST")
    print(f"=======================================")
    
    for ep in range(episodes):
        # Start with a very small tumble to give the controller a chance
        state, _ = env.reset(options={'omega_scale': 0.1})
        
        initial_error = 2 * np.arccos(np.clip(env.q_attitude[3], -1.0, 1.0))
        print(f"\nEpisode {ep+1} Start. Initial Error: {np.rad2deg(initial_error):.2f} deg")
        
        for step in range(2000):
            # Get mathematical control action
            action = get_pd_action(env)
            
            # Step Env
            next_state, reward, done, truncated, info = env.step(action)
            
            # Metrics
            q = env.q_attitude
            error_deg = np.rad2deg(2 * np.arccos(np.clip(q[3], -1.0, 1.0)))
            omega_mag = np.linalg.norm(env.omega)
            
            if step % 200 == 0:
                print(f"Step {step}: Error = {error_deg:.2f} deg | Omega = {omega_mag:.4f} rad/s")
            
            if done:
                print(f"Episode finished at step {step}")
                break
                
        final_error = np.rad2deg(2 * np.arccos(np.clip(env.q_attitude[3], -1.0, 1.0)))
        print(f"Final Error: {final_error:.2f} deg")
        
        if final_error < 20.0:
            print(">>> SUCCESS: Physics are working. The satellite stabilized.")
        else:
            print(">>> FAILURE: The satellite did not stabilize. Check dynamics.")

if __name__ == "__main__":
    run_test()