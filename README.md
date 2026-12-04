# Deep RL for Magnetorquer-Only CubeSat Attitude Control

Final project for CSE 5100 (Deep Reinforcement Learning) at Washington University in St. Louis, Fall 2025, by Wilson Gao and Adam Kirsch.
**[Read the report (PDF)](report/Applying_Deep_Reinforcement_Learning_to_Magnetorquer_Based_Satellite_Attitude_Control.pdf)**

Small satellites often steer using only magnetorquers: coils that push against Earth's magnetic field. They are cheap and low-power, but they can't produce torque along the field direction, so the satellite is underactuated at every instant. This project builds a 6-DOF simulator and benchmarks four deep RL algorithms on the problem: DDPG, TD3, PPO and SAC.

## Results

![Smoothed training reward for DDPG, TD3, SAC and PPO over 1,000 episodes](assets/reward_curves.jpeg)

- **SAC** reached the highest reward and was still improving at the end of training.
- **PPO** learned fastest early on, then collapsed after about episode 500.
- **TD3** learned a stabilizing policy.
- **DDPG** stayed near zero reward.

No agent reached the success threshold needed to unlock the hardest curriculum stages.

### Note added after the course

We later replayed the final SAC checkpoint (`models/sac_2025-12-05_10-37-56`, episode 500) in the training environment.

- **It detumbles.** It reliably slows a tumbling satellite: spin roughly halves in about two minutes, then bleeds off slowly. That is about as well as a classic B-dot controller, and it never spun a satellite up in our tests.
- **It doesn't point.** Pointing error drifts. It met the success criterion (within 10° and 5°/s, held for 100 s) in only 1–2 of 40 episodes.

The report's remark that SAC kept "refining its pointing capabilities" reads more into the reward curve than the policy delivers.

The video in `videos/` shows one of the better episodes from an earlier SAC development run (December 3, episode 500), trained with an earlier reward function. It is not from the run in the report.

## The simulator

- **Spacecraft and orbit.** A 1U CubeSat in a sun-synchronous orbit at about 550 km. The orbit includes J2 perturbations, and the attitude dynamics are integrated with RK4 (0.05 s physics step, 1 s control step).
- **Magnetic field and disturbances.** A tilted-dipole field model with gravity-gradient torque. IGRF is implemented but too slow for training.
- **Actuators.** Each coil responds with a first-order lag.
- **Observation.** The last 4 frames of:
  - the first two columns of the rotation matrix
  - angular velocity
  - the magnetic field in the body frame
  - the current dipole
- **Action.** A commanded dipole for each of the three coils.
- **Reward.** Cauchy-kernel terms on pointing error and spin rate, minus a penalty on coil use.
- **Curriculum.** A gatekeeping curriculum raises the initial spin and pointing error as the agent succeeds.

## Files

| File | What it is |
|---|---|
| `simulator_v2.py` | The Gymnasium environment used for every run in the report |
| `simulator_v3.py` | Adds solar radiation pressure. Unfinished, and never trained on |
| `simulator.py` | The first version, kept for reference |
| `train.py` | Training loop with the curriculum and TensorBoard logging |
| `agent.py`, `ppo_agent.py` | DDPG, TD3 and SAC agents; PPO agent |
| `utils.py` | Replay buffers and an observation-normalization wrapper |
| `record_video.py` | Renders an episode with a trained agent to MP4 |
| `visualizer_v2.py` | Interactive 3D viewer for the environment |
| `models/`, `runs/` | Weights and TensorBoard log of the final SAC run |
| `videos/` | One episode from an earlier SAC run (see the note above) |

## Running it

```bash
pip install -r requirements.txt

# Train (defaults: 1,000 episodes of 2,048 steps, dipole field, gatekeeping curriculum)
python train.py --agent sac

# Replay the final SAC policy to an MP4 in videos/
python record_video.py --agent sac --model models/sac_2025-12-05_10-37-56/sac_ep500
```

## Acknowledgements

The simulator builds on Jake Elkins' [rl-attitude-control](https://github.com/jakeelkins/rl-attitude-control). Thanks to Dr. Chongjie Zhang for advice, and to the WashU Satellite team for reviewing the simulator.
