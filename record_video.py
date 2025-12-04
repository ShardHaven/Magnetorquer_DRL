import numpy as np
import pyvista as pv
import torch
import argparse
from simulator_v2 import AttitudeControlEnv, keplerian_to_eci, quat_rotate
from ppo_agent import PPOAgent
from agent import SACAgent, DDPGAgent, TD3Agent, ActorCriticAgent
import os
import sys
from utils import NormalizationWrapper

# --- ADDED IMPORTS ---
from gymnasium.wrappers import FrameStackObservation, FlattenObservation

# Helper function to convert Quaternion to Euler (Roll, Pitch, Yaw)
def quat_to_euler_angles_deg(q):
    x, y, z, w = q[0], q[1], q[2], q[3]
    t0 = +2.0 * (w * x + y * z); t1 = +1.0 - 2.0 * (x * x + y * y)
    roll_rad = np.arctan2(t0, t1)
    t2 = +2.0 * (w * y - z * x); t2 = np.clip(t2, -1.0, 1.0)
    pitch_rad = np.arcsin(t2)
    t3 = +2.0 * (w * z + x * y); t4 = +1.0 - 2.0 * (y * y + z * z)
    yaw_rad = np.arctan2(t3, t4)
    return np.rad2deg(np.array([roll_rad, pitch_rad, yaw_rad]))

class SatelliteRenderer:
    def __init__(self, env, filename="satellite_replay.mp4"):
        self.env = env
        self.filename = filename
        self.R_EARTH = 6371.0e3
        
        # Setup Plotter (Off-screen)
        self.plotter = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(1200, 600))
        self.main_renderer_idx = (0, 0)
        self.inset_renderer_idx = (0, 1)

        self.b_field_actor = None
        self.torque_actor = None
        self.ground_track_marker = None

        self.setup_scene()
        
    def setup_scene(self):
        # --- LEFT VIEW: ORBITAL ---
        self.plotter.subplot(*self.main_renderer_idx)
        self.plotter.enable_shadows()
        self.plotter.set_background('black')
        
        self.earth = pv.examples.load_globe()
        self.earth.scale(self.R_EARTH / self.earth.bounds[1], inplace=True)
        earth_texture = pv.examples.load_globe_texture()
        self.plotter.add_mesh(self.earth, texture=earth_texture)

        self.satellite_actor = self.plotter.add_mesh(pv.Cube(x_length=100e3, y_length=100e3, z_length=100e3), color='cyan')
        self.target_actor = self.plotter.add_mesh(pv.Cube(x_length=100e3, y_length=100e3, z_length=100e3), style='wireframe', color='green', opacity=0.5, line_width=2)
        
        self.plotter.camera_position = 'xy'
        self.plotter.camera.azimuth = 45
        self.plotter.camera.elevation = 30

        # --- RIGHT VIEW: BODY FRAME ---
        self.plotter.subplot(*self.inset_renderer_idx)
        self.plotter.set_background('lightgrey', top='black')
        self.plotter.add_text("Satellite Body Frame", position='upper_edge', font_size=10, color='white')
        
        self.plotter.add_light(pv.Light(position=(1, 1, 1), light_type='camera light'))

        self.inset_satellite = self.plotter.add_mesh(pv.Cube(x_length=0.1, y_length=0.1, z_length=0.1), color='red')
        self.inset_target = self.plotter.add_mesh(pv.Cube(x_length=0.1, y_length=0.1, z_length=0.1), style='wireframe', color='green', opacity=0.3, line_width=3)

        self.axis_x = self.plotter.add_arrows(np.zeros(3), np.array([0.15, 0, 0]), mag=1, color='red')
        self.axis_y = self.plotter.add_arrows(np.zeros(3), np.array([0, 0.15, 0]), mag=1, color='green')
        self.axis_z = self.plotter.add_arrows(np.zeros(3), np.array([0, 0, 0.15]), mag=1, color='blue')

        opacity = 0.25
        self.plotter.add_arrows(np.zeros(3), np.array([0.1, 0, 0]), mag=1, color='red', opacity=opacity)
        self.plotter.add_arrows(np.zeros(3), np.array([0, 0.1, 0]), mag=1, color='green', opacity=opacity)
        self.plotter.add_arrows(np.zeros(3), np.array([0, 0, 0.1]), mag=1, color='blue', opacity=opacity)

        legend_entries = [['B-Field', 'indigo'], ['Torque', 'yellow']]
        self.plotter.add_legend(labels=legend_entries)

    def record_episode(self, agent, max_steps=1000):
        print(f"Starting recording: {self.filename}")
        self.plotter.open_movie(self.filename, framerate=30, quality=5)
        
        # Reset the environment
        state, _ = self.env.reset()
        
        # --- MODIFIED: Access physics directly from unwrapped env ---
        # The 'state' variable is now a flattened stack of 60 items. 
        # extracting B-field from it is messy. It's safer to get the 
        # true ground truth from the simulator class directly.
        q_attitude = self.env.unwrapped.q_attitude
        b_body = self.env.unwrapped.B_body # This is always the current frame's B-field
        
        self.update_frame(q_attitude, b_body, np.zeros(3))
        self.plotter.write_frame()
        
        for step in range(max_steps):
            # Agent Inference
            try:
                action = agent.select_action(state, evaluate=True)
            except TypeError:
                action = agent.select_action(state)
            
            if isinstance(action, torch.Tensor):
                action = action.cpu().detach().numpy()
            
            next_state, reward, done, truncated, _ = self.env.step(action)
            
            q_attitude = self.env.unwrapped.q_attitude
            b_body = self.env.unwrapped.B_body
            dipole = self.env.unwrapped.actual_dipole
            torque = np.cross(dipole, b_body)
            
            self.update_frame(q_attitude, b_body, torque)
            self.plotter.write_frame()
            
            state = next_state
            
            if step % 100 == 0:
                print(f"Rendered step {step}/{max_steps}")
                
            if done or truncated:
                print("Episode finished early.")
                break
                
        self.plotter.close()
        print(f"Video saved to {self.filename}")

    def update_frame(self, q_attitude, b_body, torque_body):
        self.plotter.subplot(*self.main_renderer_idx)
        
        pos_eci = keplerian_to_eci(
            self.env.unwrapped.semi_major_axis_m, self.env.unwrapped.eccentricity, self.env.unwrapped.inclination_rad, 
            self.env.unwrapped.raan_rad, self.env.unwrapped.arg_perigee_rad, self.env.unwrapped.sim_time
        )
        
        self.satellite_actor.position = pos_eci
        self.target_actor.position = pos_eci
        
        euler = quat_to_euler_angles_deg(q_attitude)
        self.satellite_actor.orientation = euler
        self.plotter.set_focus(pos_eci)

        ground_pos = (pos_eci / np.linalg.norm(pos_eci)) * (self.R_EARTH + 20e3)
        if self.ground_track_marker: self.plotter.remove_actor(self.ground_track_marker)
        self.ground_track_marker = self.plotter.add_mesh(pv.Sphere(center=ground_pos, radius=80e3), color='red')

        self.plotter.subplot(*self.inset_renderer_idx)
        
        self.inset_satellite.orientation = euler
        self.axis_x.orientation = euler
        self.axis_y.orientation = euler
        self.axis_z.orientation = euler
        
        # Scale vectors for visualization
        b_scaled = b_body / (np.linalg.norm(b_body) + 1e-9) * 0.15
        t_scaled = torque_body / (np.linalg.norm(torque_body) + 1e-9) * 0.15
        
        if self.b_field_actor: self.plotter.remove_actor(self.b_field_actor)
        if self.torque_actor: self.plotter.remove_actor(self.torque_actor)

        self.b_field_actor = self.plotter.add_arrows(np.zeros(3), b_scaled, mag=1, color='indigo')
        self.torque_actor = self.plotter.add_arrows(np.zeros(3), t_scaled, mag=1, color='yellow')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Path to model")
    parser.add_argument("--agent", type=str, default="ppo", choices=["ppo", "sac", "ddpg", "td3"], help="Type of agent used for training.")
    parser.add_argument("--steps", type=int, default=1000, help="Steps to record")
    parser.add_argument("--output", type=str, default=None, help="Optional: Override output filename")
    args = parser.parse_args()

    # Determine Output Path
    VIDEO_DIR = "./videos"
    if not os.path.exists(VIDEO_DIR):
        os.makedirs(VIDEO_DIR)

    if args.output:
        final_output_path = args.output
    else:
        norm_path = os.path.normpath(args.model)
        parent_dir = os.path.basename(os.path.dirname(norm_path))
        file_name = os.path.basename(norm_path).replace('.pth', '')
        
        if parent_dir and parent_dir != "models":
             video_name = f"{parent_dir}_{file_name}.mp4"
        else:
             video_name = f"{file_name}.mp4"
             
        final_output_path = os.path.join(VIDEO_DIR, video_name)

    print(f"Video will be saved to: {final_output_path}")

    # =========================================================================
    # SETUP ENV WITH EXACT SAME WRAPPERS AS TRAINING
    # =========================================================================
    env = AttitudeControlEnv(steps=args.steps, magnetic_model='dipole')
    
    # 1. Normalization
    env = NormalizationWrapper(env)
    
    # 2. Frame Stacking (The missing piece that caused size mismatch)
    env = FrameStackObservation(env, stack_size=4)
    
    # 3. Flattening
    env = FlattenObservation(env)
    
    # =========================================================================

    # Load Statistics
    if args.model.endswith('.pth'):
        stats_path = args.model.replace(".pth", "_stats.pkl")
    else:
        stats_path = args.model + "_stats.pkl"
        
    if os.path.exists(stats_path):
        print(f"Loading normalization stats from {stats_path}...")
        # Use get_wrapper_attr because env is wrapped multiple times
        try:
            env.get_wrapper_attr('load_stats')(stats_path)
        except AttributeError:
             print("Warning: Could not find load_stats in wrappers.")
    else:
        print("WARNING: No statistics file found! Agent behavior will be erratic.")

    # Agent Dimensions
    state_dim = env.observation_space.shape[0] # Should now be 60 (15 * 4)
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])
    
    print(f"Initializing agent with State Dim: {state_dim}, Action Dim: {action_dim}")
    
    if args.agent == "ppo":
        agent = PPOAgent(state_dim, action_dim, max_action)
        print(f"Loading weights from {args.model}...")
        agent.load(args.model)
        
    elif args.agent in ["sac", "ddpg", "td3"]:
        if args.agent == "sac":
            agent = SACAgent(state_dim, action_dim, max_action)
        elif args.agent == "ddpg":
            agent = DDPGAgent(state_dim, action_dim, max_action)
        elif args.agent == "td3":
            agent = TD3Agent(state_dim, action_dim, max_action)
            
        directory = os.path.dirname(args.model)
        filename = os.path.basename(args.model)
        
        if directory == "":
            directory = "."
            
        print(f"Loading split path -> Dir: {directory}, File: {filename}")
        try:
            agent.load(directory, filename)
        except FileNotFoundError:
            print("Load failed.")
            sys.exit(1)

    renderer = SatelliteRenderer(env, filename=final_output_path)
    renderer.record_episode(agent, max_steps=args.steps)