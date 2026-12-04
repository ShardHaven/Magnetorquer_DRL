import numpy as np
import pyvista as pv
import torch
import argparse
from simulator_v2_punish import AttitudeControlEnv, keplerian_to_eci, quat_rotate
from ppo_agent_punish import PPOAgent
import os
import sys
from utils import NormalizationWrapper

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
        
        # Earth Constants
        self.R_EARTH = 6371.0e3
        
        # Setup Plotter (Off-screen for video generation)
        self.plotter = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(1200, 600))
        
        self.main_renderer_idx = (0, 0)
        self.inset_renderer_idx = (0, 1)

        # Initialize Actors holders
        self.b_field_actor = None
        self.torque_actor = None
        self.ground_track_marker = None

        self.setup_scene()
        
    def setup_scene(self):
        # --- LEFT VIEW: ORBITAL ---
        self.plotter.subplot(*self.main_renderer_idx)
        self.plotter.enable_shadows()
        self.plotter.set_background('black')
        
        # Earth
        self.earth = pv.examples.load_globe()
        self.earth.scale(self.R_EARTH / self.earth.bounds[1], inplace=True)
        earth_texture = pv.examples.load_globe_texture()
        self.plotter.add_mesh(self.earth, texture=earth_texture)

        # Satellite & Target
        self.satellite_actor = self.plotter.add_mesh(pv.Cube(x_length=100e3, y_length=100e3, z_length=100e3), color='cyan')
        self.target_actor = self.plotter.add_mesh(pv.Cube(x_length=100e3, y_length=100e3, z_length=100e3), style='wireframe', color='green', opacity=0.5, line_width=2)
        
        # Camera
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

        # Satellite orientation
        self.axis_x = self.plotter.add_arrows(np.zeros(3), np.array([0.15, 0, 0]), mag=1, color='red')
        self.axis_y = self.plotter.add_arrows(np.zeros(3), np.array([0, 0.15, 0]), mag=1, color='green')
        self.axis_z = self.plotter.add_arrows(np.zeros(3), np.array([0, 0, 0.15]), mag=1, color='blue')

        # Goal orientation
        opacity = 0.25
        self.plotter.add_arrows(np.zeros(3), np.array([0.1, 0, 0]), mag=1, color='red', opacity=opacity)
        self.plotter.add_arrows(np.zeros(3), np.array([0, 0.1, 0]), mag=1, color='green', opacity=opacity)
        self.plotter.add_arrows(np.zeros(3), np.array([0, 0, 0.1]), mag=1, color='blue', opacity=opacity)

        # Legend
        legend_entries = [['B-Field', 'indigo'], ['Torque', 'yellow']]
        self.plotter.add_legend(labels=legend_entries)

    def record_episode(self, agent, max_steps=1000):
        print(f"Starting recording: {self.filename}")
        self.plotter.open_movie(self.filename, framerate=30, quality=5)
        
        state, _ = self.env.reset()
        
        q_attitude = self.env.unwrapped.q_attitude
        b_body = state[9:12]
        
        self.update_frame(q_attitude, b_body, np.zeros(3))
        self.plotter.write_frame()
        
        for step in range(max_steps):
            action = agent.select_action(state)
            next_state, reward, done, truncated, _ = self.env.step(action)
            
            q_attitude = self.env.unwrapped.q_attitude
            b_body = next_state[9:12]
            dipole = self.env.unwrapped.actual_dipole
            torque = np.cross(dipole, self.env.unwrapped.B_body)
            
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
        # Update Orbital View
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

        # Ground Track
        ground_pos = (pos_eci / np.linalg.norm(pos_eci)) * (self.R_EARTH + 20e3)
        if self.ground_track_marker: self.plotter.remove_actor(self.ground_track_marker)
        self.ground_track_marker = self.plotter.add_mesh(pv.Sphere(center=ground_pos, radius=80e3), color='red')

        # Update Body View
        self.plotter.subplot(*self.inset_renderer_idx)
        
        self.inset_satellite.orientation = euler
        self.axis_x.orientation = euler
        self.axis_y.orientation = euler
        self.axis_z.orientation = euler
        
        b_scaled = b_body / (np.linalg.norm(b_body) + 1e-9) * 0.15
        t_scaled = torque_body / (np.linalg.norm(torque_body) + 1e-9) * 0.15
        
        if self.b_field_actor: self.plotter.remove_actor(self.b_field_actor)
        if self.torque_actor: self.plotter.remove_actor(self.torque_actor)

        self.b_field_actor = self.plotter.add_arrows(np.zeros(3), b_scaled, mag=1, color='indigo')
        self.torque_actor = self.plotter.add_arrows(np.zeros(3), t_scaled, mag=1, color='yellow')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Full path to .pth model file")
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

    # Setup Env
    env = AttitudeControlEnv(steps=args.steps, magnetic_model='dipole')
    
    # --- CRITICAL FIX: APPLY NORMALIZATION ---
    # env = NormalizationWrapper(env)
    
    # Load Statistics
    # We assume the stats file is named similarly to the model: model.pth -> model_stats.pkl
    # stats_path = args.model.replace(".pth", "_stats.pkl")
    
    # if os.path.exists(stats_path):
    #     print(f"Loading normalization stats from {stats_path}...")
    #     env.load_stats(stats_path)
    # else:
    #     print("WARNING: No statistics file found! Agent behavior will be erratic.")
    #     print(f"Expected path: {stats_path}")
    #     # Note: If you don't have the pkl file, the agent will likely fail in the video.

    # Setup Agent
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])
    
    agent = PPOAgent(state_dim, action_dim, max_action)
    
    # Load Model
    print(f"Loading model from {args.model}...")
    try:
        agent.load(args.model)
    except Exception as e:
        print(f"Direct load failed ({e}), attempting legacy load...")
        try:
             agent.policy.load_state_dict(torch.load(args.model, map_location=agent.device))
        except Exception as e2:
             print(f"Critical error loading model: {e2}")
             sys.exit(1)

    # Run Renderer
    # Note: We must pass the Normalized Env to the renderer so it steps correctly,
    # BUT for visualization, we might want to peek at 'env.unwrapped' for raw physics values.
    # The SatelliteRenderer class handles 'env.unwrapped' internally, so this is fine.
    renderer = SatelliteRenderer(env, filename=final_output_path)
    renderer.record_episode(agent, max_steps=args.steps)