import os
import torch
import numpy as np
from tensorboardX import SummaryWriter
from simulator_v2 import AttitudeControlEnv
from agent import DDPGAgent, ActorCriticAgent, TD3Agent, SACAgent
from ppo_agent import PPOAgent
from utils import NormalizationWrapper
import time
from datetime import datetime
import argparse
import re
from gymnasium.wrappers import FrameStackObservation, FlattenObservation

# ==========================================================
# Exploration Noise Decay Utility
# ==========================================================
class ExplorationNoiseDecay:
    def __init__(self, start, end, decay_episodes):
        self.start = start
        self.end = end
        self.decay_episodes = decay_episodes
        self.slope = (end - start) / decay_episodes

    def get_noise(self, episode):
        if episode < self.decay_episodes:
            return self.start + self.slope * episode
        return self.end

# ============================
# Config
# ============================

parser = argparse.ArgumentParser(description="Train a RL agent for satellite attitude control.")
parser.add_argument("--agent", type=str, default="ddpg", help="Type of agent to use: sac, ddpg, ppo")
parser.add_argument("--load-model", type=str, default=None, help="Full path to a saved .pth model file to load (e.g., ./models/run_1/ppo_ep500.pth).")
parser.add_argument("--log-dir", type=str, default=None, help="TensorBoard log directory to resume logging to.")
parser.add_argument("--episodes", type=int, default=1000, help="Number of training episodes")
parser.add_argument("--max-steps", type=int, default=2048, help="Maximum steps per episode")
parser.add_argument("--batch-size", type=int, default=256, help="Batch size for training")
parser.add_argument("--save-interval", type=int, default=250, help="Interval (episodes) to save model")
parser.add_argument("--base-log-dir", type=str, default="./runs", help="Base directory for TensorBoard logs")
parser.add_argument("--model_dir", type=str, default="./models", help="Base directory to save models")
parser.add_argument("--magnetic-model", type=str, default="dipole", help="Type of magnetic model: dipole or igrf")
parser.add_argument("--curriculum", type=str, default="gatekeeping", choices=["plateau", "gatekeeping"], help="Curriculum learning strategy.")

args = parser.parse_args()

EPISODES = args.episodes
MAX_STEPS = args.max_steps
BATCH_SIZE = args.batch_size
SAVE_INTERVAL = args.save_interval
BASE_LOG_DIR = args.base_log_dir
BASE_MODEL_DIR = args.model_dir
AGENT = args.agent
MAGNETIC_MODEL = args.magnetic_model
PPO_UPDATE_TIMESTEPS = 2048

# Curriculum learning parameters
CURRICULUM_EPISODES = 10000
WARMUP_EPISODES = int(0.05 * EPISODES)
RAMP_EPISODES = int(0.45 * EPISODES)
PLATEAU_EPISODES = WARMUP_EPISODES + RAMP_EPISODES

gatekeeper_difficulty = 0.05 # Initial difficulty for gatekeeping
GATEKEEPER_STEP = 0.005
GATEKEEPER_DECAY = 0.001
SUCCESS_THRESHOLD = 3000  # Reward to consider an episode successful

# ============================
# Directory Setup
# ============================
# Generate a unique Run ID based on time
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
run_name = f"{args.agent}_{timestamp}"

# 1. Setup TensorBoard Directory
if args.log_dir is None:
    run_log_dir = os.path.join(BASE_LOG_DIR, run_name)
else:
    run_log_dir = args.log_dir

# 2. Setup Model Save Directory for THIS run
# e.g., ./models/ppo_2023-11-26_12-30-00/
current_run_model_dir = os.path.join(BASE_MODEL_DIR, run_name)

# Create the directory immediately so we know it works
if not os.path.exists(current_run_model_dir):
    os.makedirs(current_run_model_dir)

# ============================
# Environment & Agent Setup
# ============================
env = AttitudeControlEnv(steps=MAX_STEPS, magnetic_model=MAGNETIC_MODEL)
# env = NormalizationWrapper(env)
env = FrameStackObservation(env, stack_size=4)
env = FlattenObservation(env)
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]
max_action = float(env.action_space.high[0])

agent_type = args.agent.lower()
if agent_type == "actorcritic":
    agent = ActorCriticAgent(state_dim, action_dim)
elif agent_type == "ddpg":
    agent = DDPGAgent(state_dim, action_dim, max_action)
elif agent_type == "td3":
    agent = TD3Agent(state_dim, action_dim, max_action)
elif agent_type == "ppo":
    agent = PPOAgent(state_dim, action_dim, max_action=1.0)
elif agent_type == "sac":
    agent = SACAgent(state_dim, action_dim, max_action)
else:
    raise ValueError(f"Unknown agent type: {args.agent}")

start_episode = 1

# Load Model if requested
if args.load_model:
    try:
        agent.load(args.load_model)
        stats_path = args.load_model.replace(".pth", "_stats.pkl")
        if os.path.exists(stats_path):
            env.get_wrapper_attr('load_stats')(stats_path)
            print("Loaded normalization statistics")
        
        # Try to extract episode number from filename for logging continuity
        match = re.search(r'ep(\d+)', args.load_model)
        if match:
            start_episode = int(match.group(1)) + 1
            print(f"Resuming training from episode {start_episode}.")
        else:
            print(f"Loaded model, but couldn't determine episode number. Starting from episode 1.")
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Starting a new run.")
        start_episode = 1

writer = SummaryWriter(run_log_dir)
print(f"============================================================")
print(f"Starting training on device: {agent.device}")
print(f"Run Name: {run_name}")
print(f"TensorBoard Logs: {run_log_dir}")
print(f"Model Savings:    {current_run_model_dir}")
print(f"============================================================")

# Initialize exploration noise decay
noise_scheduler = ExplorationNoiseDecay(start=0.3, end=0.05, decay_episodes=int(EPISODES * 0.75))

# ============================
# Training Loop
# ============================
step_counter = 1
for episode in range(start_episode, EPISODES + 1):
    start_time = time.time()
    
    # Curriculum Logic
    if args.curriculum == "plateau":
        if episode < WARMUP_EPISODES:
            curriculum_scale = 0.01  
        elif episode < PLATEAU_EPISODES:
            curriculum_scale = 0.01 + (0.09 * (episode - WARMUP_EPISODES) / RAMP_EPISODES)
        else:
            curriculum_scale = 0.10
    elif args.curriculum == "gatekeeping":
        curriculum_scale = gatekeeper_difficulty

    state, info = env.reset(options={'omega_scale': curriculum_scale})
    episode_reward = 0
    success = False
    
    # ===================================================================================
    # PPO-SPECIFIC TRAINING LOGIC
    # ===================================================================================
    if agent_type == "ppo":
        total_ppo_loss = 0
        ep_orient = 0
        ep_omega = 0
        ep_power = 0
        ep_bonus = 0
        ep_error = 0
        
        for step in range(MAX_STEPS):
            step_counter += 1
            action = agent.select_action(state) 

            next_state, reward, done, truncated, info = env.step(action)

            ep_orient += info.get("reward_orient", 0)
            ep_omega += info.get("reward_omega", 0)
            ep_power += info.get("reward_act", 0)
            ep_bonus += info.get("reward_bonus", 0)
            ep_error += info.get("angle_error_deg", 0)

            agent.store_outcome(reward, done, truncated)

            episode_reward += reward
            state = next_state

            if step_counter % PPO_UPDATE_TIMESTEPS == 0:
                done_bool = done and not truncated
                metrics = agent.update(next_state, done_bool)
                total_ppo_loss = metrics["loss"]
                
                # Log training metrics immediately
                writer.add_scalar("Loss/Total", metrics["loss"], step_counter)
                writer.add_scalar("Loss/Value", metrics["val_loss"], step_counter)
                writer.add_scalar("Loss/Entropy", metrics["entropy"], step_counter)
                writer.add_scalar("Noise/Sigma", metrics["sigma"], step_counter)

            if done or truncated:
                break

        writer.add_scalar("Components/Orient", ep_orient, episode)
        writer.add_scalar("Components/Omega", ep_omega, episode)
        writer.add_scalar("Components/Power", ep_power, episode)
        writer.add_scalar("Components/Bonus", ep_bonus, episode)
        writer.add_scalar("Components/FinalAngleError", ep_error / MAX_STEPS, episode)

        output = f"Ep {episode}/{EPISODES} | Reward: {episode_reward:.3f} | Loss: {total_ppo_loss:.4f} | Scale: {curriculum_scale:.2f}"

    # ===================================================================================
    # OFF-POLICY (TD3, DDPG, SAC) TRAINING LOGIC
    # ===================================================================================
    else:
        total_actor_loss = 0
        total_critic_loss = 0
        train_steps = 0

        ep_orient = 0
        ep_omega = 0
        ep_power = 0
        ep_bonus = 0
        ep_error = 0
        
        for step in range(MAX_STEPS):
            if agent_type == "sac":
                action = agent.select_action(state, evaluate=False)
                current_noise = 0
            else:
                current_noise = noise_scheduler.get_noise(episode)
                action = agent.select_action(state, noise_std=current_noise)
            
            next_state, reward, done, truncated, info = env.step(action)

            ep_orient += info.get("reward_orient", 0)
            ep_omega += info.get("reward_omega", 0)
            ep_power += info.get("reward_act", 0)
            ep_bonus += info.get("reward_bonus", 0)
            ep_error += info.get("angle_error_deg", 0)

            agent.replay_buffer.push(state, action, reward, next_state, float(done and not truncated))
            actor_loss, critic_loss = agent.train(batch_size=BATCH_SIZE)

            if actor_loss is not None:
                total_actor_loss += actor_loss
                total_critic_loss += critic_loss
                train_steps += 1

            state = next_state
            episode_reward += reward

            if done and not truncated:
                break
        
        writer.add_scalar("Noise/Exploration_Std", current_noise, episode)
        writer.add_scalar("Components/Orient", ep_orient, episode)
        writer.add_scalar("Components/Omega", ep_omega, episode)
        writer.add_scalar("Components/Power", ep_power, episode)
        writer.add_scalar("Components/Bonus", ep_bonus, episode)
        writer.add_scalar("Components/FinalAngleError", ep_error / MAX_STEPS, episode)

        if train_steps > 0:
            avg_actor_loss = total_actor_loss / train_steps
            avg_critic_loss = total_critic_loss / train_steps
            writer.add_scalar("Loss/Actor", avg_actor_loss, episode)
            writer.add_scalar("Loss/Critic", avg_critic_loss, episode)
            output = f"Ep {episode}/{EPISODES} | Reward: {episode_reward:.3f} | ActorLoss: {avg_actor_loss:.4f} | CriticLoss: {avg_critic_loss:.4f}"
        else:
            output = f"Ep {episode}/{EPISODES} | Reward: {episode_reward:.3f} | (Collecting Experience)"

    # ===================================================================================
    # COMMON LOGIC
    # ===================================================================================
    if episode_reward > SUCCESS_THRESHOLD:
        success = True

    if args.curriculum == "gatekeeping":
        if success:
            gatekeeper_difficulty = min(0.5, gatekeeper_difficulty + GATEKEEPER_STEP)
        # else:
        #     gatekeeper_difficulty = max(0.05, gatekeeper_difficulty - GATEKEEPER_DECAY)

    end_time = time.time()
    elapsed_time = end_time - start_time
    writer.add_scalar("Curriculum/Scale", curriculum_scale, episode)
    writer.add_scalar("Reward/Episode_Reward", episode_reward, episode)
    print(output + f" | Time: {elapsed_time:.2f}s")

    # Save Model to the Run-Specific Directory
    if episode % SAVE_INTERVAL == 0:
        filename_base = f"{agent_type}_ep{episode}"
        agent.save(directory=current_run_model_dir, filename=filename_base)
        stats_path = os.path.join(current_run_model_dir, f"{filename_base}_stats.pkl")
        try:
            env.get_wrapper_attr('save_stats')(stats_path)
        except AttributeError:
            print("Warning: Could not find save_stats method in environment wrappers.")

env.close()
writer.close()
print("Training complete.")