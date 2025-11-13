import os
import torch
import numpy as np
from tensorboardX import SummaryWriter
from simulator_v2 import AttitudeControlEnv
from agent import DDPGAgent
from agent import ActorCriticAgent

# ============================
# Config
# ============================

# EPISODES = 500
# MAX_STEPS = 1000
EPISODES = 50
MAX_STEPS = 1000
BATCH_SIZE = 64
SAVE_INTERVAL = 50
LOG_DIR = "./runs/adcs_ddpg"

# ============================
# Setup
# ============================

env = AttitudeControlEnv()
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]
max_action = float(env.action_space.high[0])

agent = ActorCriticAgent(state_dim, action_dim, max_action)
writer = SummaryWriter(LOG_DIR)

# ============================
# Training Loop
# ============================

for episode in range(1, EPISODES + 1):
    state, info = env.reset()
    episode_reward = 0

    for step in range(MAX_STEPS):
        action = agent.select_action(state)
        next_state, reward, done, _, info = env.step(action)
        if isinstance(agent, DDPGAgent):
            agent.replay_buffer.push(state, action, reward, next_state, float(done))
            agent.train(batch_size=BATCH_SIZE)

        elif isinstance(agent, ActorCriticAgent):
            agent.train_step(state, action, reward, next_state, float(done))

        state = next_state
        episode_reward += reward

        if done:
            break

    writer.add_scalar("Episode Reward", episode_reward, episode)
    print(f"Episode {episode}/{EPISODES} | Reward: {episode_reward:.3f}")

    # Save model every few episodes
    if episode % SAVE_INTERVAL == 0:
        agent.save(directory="./models", filename=f"ddpg_satellite_ep{episode}")

env.close()
writer.close()