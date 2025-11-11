import sys
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor, MainWindow
from PyQt5.QtWidgets import QApplication, QVBoxLayout, QSlider, QWidget, QHBoxLayout, QLabel, QPushButton
from PyQt5.QtCore import Qt, QTimer

from simulator_v2 import AttitudeControlEnv, quat_rotate, keplerian_to_eci

R_EARTH = 6371.0e3

def quat_to_euler_angles_deg(q):
    """Converts a quaternion [x, y, z, w] to Euler angles [roll, pitch, yaw] in degrees."""
    x, y, z, w = q[0], q[1], q[2], q[3]
    t0 = +2.0 * (w * x + y * z); t1 = +1.0 - 2.0 * (x * x + y * y)
    roll_rad = np.arctan2(t0, t1)
    t2 = +2.0 * (w * y - z * x); t2 = np.clip(t2, -1.0, 1.0)
    pitch_rad = np.arcsin(t2)
    t3 = +2.0 * (w * z + x * y); t4 = +1.0 - 2.0 * (y * y + z * z)
    yaw_rad = np.arctan2(t3, t4)
    return np.rad2deg(np.array([roll_rad, pitch_rad, yaw_rad]))


class Visualizer(MainWindow):
    def __init__(self, env):
        super().__init__()
        self.env = env
        self.setWindowTitle("1U CubeSat Attitude Control Visualizer")

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.layout = QHBoxLayout(self.central_widget)

        self.plotter = QtInteractor(self.central_widget, shape=(1, 2))
        self.layout.addWidget(self.plotter.interactor, 1)

        self.main_renderer_idx = (0, 0)
        self.inset_renderer_idx = (0, 1)

        self.plotter.subplot(*self.inset_renderer_idx)
        self.plotter.camera_position = 'xy'; self.plotter.camera.azimuth = 45; self.plotter.camera.elevation = 30
        self.plotter.subplot(*self.main_renderer_idx)

        controls_layout = QVBoxLayout()
        controls_widget = QWidget(); controls_widget.setLayout(controls_layout); self.layout.addWidget(controls_widget, 0)

        self.sliders, labels = [], ["Dipole X:", "Dipole Y:", "Dipole Z:"]
        for label in labels:
            controls_layout.addWidget(QLabel(label))
            slider = QSlider(Qt.Horizontal); slider.setRange(-100, 100); slider.setValue(0)
            controls_layout.addWidget(slider); self.sliders.append(slider)
        self.reset_button = QPushButton("Reset Slew"); self.reset_button.clicked.connect(self.reset_environment)
        controls_layout.addWidget(self.reset_button)
        self.info_label = QLabel("Initializing..."); controls_layout.addWidget(self.info_label)
        controls_layout.addStretch()

        self.semi_major_axis_m = self.env.semi_major_axis_m
        self.eccentricity = self.env.eccentricity
        self.inclination_rad = self.env.inclination_rad
        self.raan_rad = self.env.raan_rad
        self.arg_perigee_rad = self.env.arg_perigee_rad
        self.sim_time = self.env.sim_time

        # Ground tracker
        self.b_field_actor, self.torque_actor, self.ground_track_marker = None, None, None

        self.setup_scene()
        self.reset_environment()

        self.timer = QTimer(self); self.timer.timeout.connect(self.update_simulation); self.timer.start(16)

    def setup_scene(self):
        # Main Orbital View Setup
        self.plotter.subplot(*self.main_renderer_idx)
        self.plotter.enable_shadows()
        self.plotter.set_background('black')

        # Load in Earth texture
        self.earth = pv.examples.load_globe()
        self.earth.scale(R_EARTH / self.earth.bounds[1], inplace=True)
        earth_texture = pv.examples.load_globe_texture()
        self.plotter.add_mesh(self.earth, texture = earth_texture)

        self.satellite_actor = self.plotter.add_mesh(pv.Cube(center=(0,0,0), x_length=50e3, y_length=50e3, z_length=50e3), color='cyan') # Make satellite visible in main view
        self.target_actor = self.plotter.add_mesh(pv.Cube(center=(0,0,0), x_length=50e3, y_length=50e3, z_length=50e3), style='wireframe', color='green', opacity=0.5, line_width=2)

        # Inset Close-up View Setup
        self.plotter.subplot(*self.inset_renderer_idx)
        self.plotter.set_background('lightgrey', top='black')
        self.plotter.add_text("Satellite Body Frame", position='upper_edge', font_size=10)

        self.plotter.add_light(pv.Light(position=(1, 1, 1), light_type='camera light'))

        self.inset_satellite = self.plotter.add_mesh(pv.Cube(x_length=0.1, y_length=0.1, z_length=0.1), color='red', ambient=0.2, diffuse=0.8, specular=0.5)
        self.inset_target = self.plotter.add_mesh(pv.Cube(x_length=0.1, y_length=0.1, z_length=0.1), style='wireframe', color='green', opacity=0.3, line_width=3)

        # Satellite orientation
        # x = red
        # y = green
        # z = blue
        self.axis_x = self.plotter.add_arrows(np.zeros(3), np.array([0.1, 0, 0]), mag=1, color='red')
        self.axis_y = self.plotter.add_arrows(np.zeros(3), np.array([0, 0.1, 0]), mag=1, color='green')
        self.axis_z = self.plotter.add_arrows(np.zeros(3), np.array([0, 0, 0.1]), mag=1, color='blue')

        # Goal orientation
        opacity = 0.25
        self.plotter.add_arrows(np.zeros(3), np.array([0.1, 0, 0]), mag=1, color='red', opacity=opacity)
        self.plotter.add_arrows(np.zeros(3), np.array([0, 0.1, 0]), mag=1, color='green', opacity=opacity)
        self.plotter.add_arrows(np.zeros(3), np.array([0, 0, 0.1]), mag=1, color='blue', opacity=opacity)

        legend_entries = [['B-Field Vector', 'indigo'], ['Torque Vector', 'yellow']]
        self.plotter.add_legend(labels=legend_entries, bcolor=None, face=None)

    def reset_environment(self):
        obs, _ = self.env.reset()
        self.q_attitude, self.omega, self.b_body = obs[:4], obs[4:7], obs[7:10]
        for slider in self.sliders: slider.setValue(0)
        self.target_actor.orientation = (0, 0, 0)
        self.update_actors()

    def update_simulation(self):
        action = np.array([s.value() / 100.0 for s in self.sliders])
        obs, _, terminated, truncated, _ = self.env.step(action)
        done = terminated or truncated

        self.q_attitude, self.omega, self.b_body = obs[:4], obs[4:7], obs[7:10]
        self.sim_time = self.env.sim_time
        self.update_actors()

        angle_error_deg = np.rad2deg(2 * np.arccos(np.clip(self.q_attitude[3], -1.0, 1.0)))
        self.info_label.setText(f"Angle Error: {angle_error_deg:.2f}°\nOmega (rad/s): {np.linalg.norm(self.omega):.3f}")

        if done:
            print("Episode finished. Resetting.")
            self.reset_environment()

    def update_actors(self):
        # Main Orbital View Update
        self.plotter.subplot(*self.main_renderer_idx)
        pos_eci = keplerian_to_eci(
            self.semi_major_axis_m, 
            self.eccentricity, 
            self.inclination_rad, 
            self.raan_rad, 
            self.arg_perigee_rad, 
            self.sim_time
        )

        self.satellite_actor.position, self.target_actor.position = pos_eci, pos_eci
        euler_angles = quat_to_euler_angles_deg(self.q_attitude)
        self.satellite_actor.orientation = euler_angles

        q_body_to_inertial = self.q_attitude
        action = np.array([s.value() / 100.0 for s in self.sliders])
        dipole_moment = self.env.max_dipole_moment * action
        torque_body = np.cross(dipole_moment, self.b_body)

        # Update ground track marker
        ground_pos = (pos_eci / np.linalg.norm(pos_eci)) * (R_EARTH + 10e3) # 10km altitude to prevent clipping
        if self.ground_track_marker: self.plotter.remove_actor(self.ground_track_marker)
        self.ground_track_marker = self.plotter.add_mesh(pv.Sphere(center=ground_pos, radius=50e3), color='red') # 50km radius dot

        self.plotter.set_focus(pos_eci)

        # Inset View Update
        self.update_inset_view(euler_angles, torque_body)

    def update_inset_view(self, euler_angles, torque_body):
        self.plotter.subplot(*self.inset_renderer_idx)

        self.inset_satellite.orientation = euler_angles
        self.axis_x.orientation = euler_angles
        self.axis_y.orientation = euler_angles
        self.axis_z.orientation = euler_angles

        self.inset_target.orientation = (0, 0, 0)

        # Draw vectors in the inset view
        if self.b_field_actor: self.plotter.remove_actor(self.b_field_actor)
        if self.torque_actor: self.plotter.remove_actor(self.torque_actor)

        # Scale vectors for good visibility in the closeup
        b_field_scaled = self.b_body / (np.linalg.norm(self.b_body) + 1e-9) * 0.1
        torque_scaled = torque_body / (np.linalg.norm(torque_body) + 1e-9) * 0.1

        self.b_field_actor = self.plotter.add_arrows(np.zeros(3), b_field_scaled, mag=1, color='indigo')
        self.torque_actor = self.plotter.add_arrows(np.zeros(3), torque_scaled, mag=1, color='yellow')

        self.plotter.reset_camera_clipping_range()


if __name__ == '__main__':
    app = QApplication(sys.argv)
    env = AttitudeControlEnv()
    window = Visualizer(env)
    window.show()
    sys.exit(app.exec_())