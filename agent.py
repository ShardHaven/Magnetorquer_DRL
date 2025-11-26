import os
import math
import json
import random
import numpy as np
from collections import deque
from utils import PrioritizedReplayBuffer

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

# ==========================================================
# Utility functions
# ==========================================================

def fanin_init(size, fanin=None):
    fanin = fanin or size[0]
    v = 1. / np.sqrt(fanin)
    return torch.Tensor(size).uniform_(-v, v)


# ==========================================================
# Actor and Critic Networks
# ==========================================================

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super(Actor, self).__init__()
        self.fc1 = nn.Linear(state_dim, 400)
        self.fc2 = nn.Linear(400, 300)
        self.fc3 = nn.Linear(300, action_dim)
        self.max_action = max_action

        self.init_weights()

    def init_weights(self):
        self.fc1.weight.data = fanin_init(self.fc1.weight.data.size())
        self.fc2.weight.data = fanin_init(self.fc2.weight.data.size())
        self.fc3.weight.data.uniform_(-3e-3, 3e-3)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        x = torch.tanh(self.fc3(x))
        return x * self.max_action


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()
        self.fc1 = nn.Linear(state_dim + action_dim, 400)
        self.fc2 = nn.Linear(400, 300)
        self.fc3 = nn.Linear(300, 1)
        self.init_weights()

    def init_weights(self):
        self.fc1.weight.data = fanin_init(self.fc1.weight.data.size())
        self.fc2.weight.data = fanin_init(self.fc2.weight.data.size())
        self.fc3.weight.data.uniform_(-3e-3, 3e-3)

    def forward(self, state, action):
        x = torch.cat([state, action], 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


# ==========================================================
# Gaussian Stochastic Policy
# ==========================================================

class GaussianPolicy(nn.Module):
    def __init__(self, state_dim, action_dim, max_action, hidden_dim=256):
        super(GaussianPolicy, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)

        self.mean_linear = nn.Linear(hidden_dim, action_dim)
        self.log_std_linear = nn.Linear(hidden_dim, action_dim)

        self.log_std_min = -20
        self.log_std_max = 2
        self.max_action = max_action

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        mean = self.mean_linear(x)
        log_std = torch.clamp(self.log_std_linear(x), self.log_std_min, self.log_std_max)
        return mean, log_std

    def sample(self, state):
        mean, log_std = self.forward(state)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)

        x_t = normal.rsample()
        y_t = torch.tanh(x_t)
        action = y_t * self.max_action

        log_prob = normal.log_prob(x_t)
        log_prob -= torch.log(self.max_action * (1 - y_t.pow(2)) + 1e-6)
        log_prob = log_prob.sum(dim=1, keepdim=True)

        return action, log_prob

# ==========================================================
# DDPG Agent
# ==========================================================

class DDPGAgent:
    def __init__(self, state_dim, action_dim, max_action, gamma=0.99, tau=0.005, actor_lr=1e-4, critic_lr=1e-3,
                 buffer_size=int(1e6), per_alpha=0.6, per_beta=0.4):
        self.actor = Actor(state_dim, action_dim, max_action)
        self.actor_target = Actor(state_dim, action_dim, max_action)
        self.actor_target.load_state_dict(self.actor.state_dict())

        self.critic = Critic(state_dim, action_dim)
        self.critic_target = Critic(state_dim, action_dim)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.max_action = max_action
        self.gamma = gamma
        self.tau = tau

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)

        self.replay_buffer = PrioritizedReplayBuffer(capacity=buffer_size, alpha=per_alpha, beta=per_beta)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.actor.to(self.device)
        self.actor_target.to(self.device)
        self.critic.to(self.device)
        self.critic_target.to(self.device)

    def select_action(self, state, noise_std=0.1):
        state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        action = self.actor(state).cpu().data.numpy().flatten()
        action = action + np.random.normal(0, noise_std * self.max_action, size=len(action))
        return np.clip(action, -self.max_action, self.max_action)

    def train(self, batch_size=64):
        # Returns actor_loss, critic_loss
        if len(self.replay_buffer) < batch_size:
            return None, None # Return None if not training

        (state, action, reward, next_state, done), indices, is_weights = self.replay_buffer.sample(batch_size)
        state, action, reward, next_state, done, is_weights = (
            state.to(self.device),
            action.to(self.device),
            reward.to(self.device),
            next_state.to(self.device),
            done.to(self.device),
            is_weights.to(self.device)
        )

        # Critic loss
        with torch.no_grad():
            next_action = self.actor_target(next_state)
            target_Q = self.critic_target(next_state, next_action)
            target_Q = reward + ((1 - done) * self.gamma * target_Q)

        current_Q = self.critic(state, action)
        td_error = (current_Q - target_Q).abs().detach().cpu().numpy()
        critic_loss = (is_weights * F.mse_loss(current_Q, target_Q, reduction='none')).mean()

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        self.replay_buffer.update_priorities(indices, td_error.flatten())

        # Actor loss
        actor_loss = -self.critic(state, self.actor(state)).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # Soft update
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
            
        return actor_loss.item(), critic_loss.item()

    def save(self, directory="./models", filename="ddpg_satellite"):
        if not os.path.exists(directory):
            os.makedirs(directory)
        torch.save(self.actor.state_dict(), f"{directory}/{filename}_actor.pth")
        torch.save(self.critic.state_dict(), f"{directory}/{filename}_critic.pth")

    def load(self, directory="./models", filename="ddpg_satellite"):
        self.actor.load_state_dict(torch.load(f"{directory}/{filename}_actor.pth"))
        self.critic.load_state_dict(torch.load(f"{directory}/{filename}_critic.pth"))

# ==========================================================
# Actor-Critic Agent
# ==========================================================

class ActorCriticAgent:
    def __init__(self, state_dim, action_dim, max_action, actor_lr=1e-4, critic_lr=1e-3, gamma=0.99):
        self.actor = Actor(state_dim, action_dim, max_action)
        self.critic = Critic(state_dim, action_dim)

        self.max_action = max_action
        self.gamma = gamma

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.actor.to(self.device)
        self.critic.to(self.device)

    def select_action(self, state):
        if isinstance(state, dict):
            state = np.concatenate([np.array(v).flatten() for v in state.values()])
        # print(state)
        state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        action = self.actor(state).cpu().data.numpy().flatten()
        return np.clip(action, -self.max_action, self.max_action)

    def train_step(self, state, action, reward, next_state, done):
        # Convert inputs to tensors
        for s in [state, next_state]:
            if isinstance(s, dict):
                s = np.concatenate([np.array(v).flatten() for v in s.values()])
        state = torch.FloatTensor(np.array(state).reshape(1, -1)).to(self.device)
        next_state = torch.FloatTensor(np.array(next_state).reshape(1, -1)).to(self.device)
        action = torch.FloatTensor(np.array(action).reshape(1, -1)).to(self.device)
        reward = torch.FloatTensor(np.array([reward])).to(self.device)
        done = torch.FloatTensor(np.array([done])).to(self.device)

        # Critic update
        with torch.no_grad():
            target_Q = reward + self.gamma * self.critic(next_state, self.actor(next_state)) * (1 - done)
        current_Q = self.critic(state, action)
        critic_loss = F.mse_loss(current_Q, target_Q)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # Actor update
        actor_loss = -self.critic(state, self.actor(state)).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

    def save(self, directory="./models", filename="ac_satellite"):
        if not os.path.exists(directory):
            os.makedirs(directory)
        torch.save(self.actor.state_dict(), f"{directory}/{filename}_actor.pth")
        torch.save(self.critic.state_dict(), f"{directory}/{filename}_critic.pth")

    def load(self, directory="./models", filename="ac_satellite"):
        self.actor.load_state_dict(torch.load(f"{directory}/{filename}_actor.pth"))
        self.critic.load_state_dict(torch.load(f"{directory}/{filename}_critic.pth"))
        self.actor.to(self.device)
        self.critic.to(self.device)

# ==========================================================
# TD3
# ==========================================================

class TD3Agent:
    def __init__(self, state_dim, action_dim, max_action, gamma=0.99, tau=0.005, actor_lr=1e-4, critic_lr=1e-3,
                 policy_noise=0.2, noise_clip=0.5, policy_freq=2, buffer_size=int(1e6), per_alpha=0.6, per_beta=0.4):

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Actor networks are the same as DDPG
        self.actor = Actor(state_dim, action_dim, max_action).to(self.device)
        self.actor_target = Actor(state_dim, action_dim, max_action).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)

        self.critic_1 = Critic(state_dim, action_dim).to(self.device)
        self.critic_1_target = Critic(state_dim, action_dim).to(self.device)
        self.critic_1_target.load_state_dict(self.critic_1.state_dict())
        self.critic_1_optimizer = optim.Adam(self.critic_1.parameters(), lr=critic_lr)

        self.critic_2 = Critic(state_dim, action_dim).to(self.device)
        self.critic_2_target = Critic(state_dim, action_dim).to(self.device)
        self.critic_2_target.load_state_dict(self.critic_2.state_dict())
        self.critic_2_optimizer = optim.Adam(self.critic_2.parameters(), lr=critic_lr)

        self.max_action = max_action
        self.gamma = gamma
        self.tau = tau
        
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_freq = policy_freq

        self.replay_buffer = PrioritizedReplayBuffer(capacity=buffer_size, alpha=per_alpha, beta=per_beta)
        self.total_it = 0 # Counter for delayed policy updates

    def select_action(self, state, noise_std=0.1):
        state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        action = self.actor(state).cpu().data.numpy().flatten()
        action = action + np.random.normal(0, noise_std * self.max_action, size=len(action))
        return np.clip(action, -self.max_action, self.max_action)

    def train(self, batch_size=64):
        self.total_it += 1
        
        # Returns actor_loss, critic_loss
        if len(self.replay_buffer) < batch_size:
            return None, None 

        (state, action, reward, next_state, done), indices, is_weights = self.replay_buffer.sample(batch_size)
        state, action, reward, next_state, done, is_weights = (
            state.to(self.device),
            action.to(self.device),
            reward.to(self.device),
            next_state.to(self.device),
            done.to(self.device),
            is_weights.to(self.device)
        )

        with torch.no_grad():
            noise = (torch.randn_like(action) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            next_action = (self.actor_target(next_state) + noise).clamp(-self.max_action, self.max_action)
            
            # Compute the target Q value from the minimum of the two target critics
            target_Q1 = self.critic_1_target(next_state, next_action)
            target_Q2 = self.critic_2_target(next_state, next_action)
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = reward + ((1 - done) * self.gamma * target_Q)

        # Get current Q estimates
        current_Q1 = self.critic_1(state, action)
        current_Q2 = self.critic_2(state, action)

        # Compute critic losses
        td_error = (current_Q1 - target_Q).abs().detach().cpu().numpy()
        critic_1_loss = (is_weights * F.mse_loss(current_Q1, target_Q, reduction='none')).mean()
        critic_2_loss = (is_weights * F.mse_loss(current_Q2, target_Q, reduction='none')).mean()

        # Optimize the critics
        self.critic_1_optimizer.zero_grad()
        critic_1_loss.backward()
        self.critic_1_optimizer.step()

        self.critic_2_optimizer.zero_grad()
        critic_2_loss.backward()
        self.critic_2_optimizer.step()

        self.replay_buffer.update_priorities(indices, td_error.flatten())

        actor_loss = None
        if self.total_it % self.policy_freq == 0:
            # Compute actor loss
            actor_loss = -self.critic_1(state, self.actor(state)).mean()

            # Optimize the actor 
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            # Soft update the network weights
            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

            for param, target_param in zip(self.critic_1.parameters(), self.critic_1_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

            for param, target_param in zip(self.critic_2.parameters(), self.critic_2_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
            
        return actor_loss.item() if actor_loss else None, critic_1_loss.item()

    def save(self, directory="./models", filename="td3_satellite"):
        if not os.path.exists(directory):
            os.makedirs(directory)
        torch.save(self.actor.state_dict(), f"{directory}/{filename}_actor.pth")
        torch.save(self.critic_1.state_dict(), f"{directory}/{filename}_critic1.pth")
        torch.save(self.critic_2.state_dict(), f"{directory}/{filename}_critic2.pth")

    def load(self, directory="./models", filename="td3_satellite"):
        self.actor.load_state_dict(torch.load(f"{directory}/{filename}_actor.pth"))
        self.critic_1.load_state_dict(torch.load(f"{directory}/{filename}_critic1.pth"))
        self.critic_2.load_state_dict(torch.load(f"{directory}/{filename}_critic2.pth"))

        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_1_target.load_state_dict(self.critic_1.state_dict())
        self.critic_2_target.load_state_dict(self.critic_2.state_dict())

# ==========================================================
# SAC Agent
# ==========================================================

class SACAgent:
    def __init__(
        self,
        state_dim,
        action_dim,
        max_action,
        gamma=0.99,
        tau=0.005,
        actor_lr=3e-4,
        critic_lr=3e-4,
        alpha=0.2,
        automatic_entropy_tuning=True,
        buffer_size=int(1e6),
        per_alpha=0.6,
        per_beta=0.4,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_action = max_action
        self.gamma = gamma
        self.tau = tau

        self.actor = GaussianPolicy(state_dim, action_dim, max_action).to(self.device)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)

        self.critic_1 = Critic(state_dim, action_dim).to(self.device)
        self.critic_2 = Critic(state_dim, action_dim).to(self.device)
        self.critic_1_target = Critic(state_dim, action_dim).to(self.device)
        self.critic_2_target = Critic(state_dim, action_dim).to(self.device)

        self.critic_1_target.load_state_dict(self.critic_1.state_dict())
        self.critic_2_target.load_state_dict(self.critic_2.state_dict())

        self.critic_1_optimizer = optim.Adam(self.critic_1.parameters(), lr=critic_lr)
        self.critic_2_optimizer = optim.Adam(self.critic_2.parameters(), lr=critic_lr)

        self.replay_buffer = PrioritizedReplayBuffer(
            capacity=buffer_size, alpha=per_alpha, beta=per_beta
        )

        self.automatic_entropy_tuning = automatic_entropy_tuning
        if automatic_entropy_tuning:
            self.target_entropy = -action_dim
            self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
            self.alpha_optimizer = optim.Adam([self.log_alpha], lr=actor_lr)
            self.alpha = self.log_alpha.exp()
        else:
            self.alpha = torch.tensor(alpha).to(self.device)

    def select_action(self, state, noise_std=None, evaluate=False):
        state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)

        if evaluate:
            mean, _ = self.actor.forward(state)
            action = torch.tanh(mean) * self.max_action
            return action.detach().cpu().numpy().flatten()

        action, _ = self.actor.sample(state)
        return action.detach().cpu().numpy().flatten()

    def train(self, batch_size=64):
        if len(self.replay_buffer) < batch_size:
            return None, None

        (state, action, reward, next_state, done), indices, is_weights = \
            self.replay_buffer.sample(batch_size)

        state      = state.to(self.device)
        action     = action.to(self.device)
        reward     = reward.to(self.device)
        next_state = next_state.to(self.device)
        done       = done.to(self.device)
        is_weights = is_weights.to(self.device)

        with torch.no_grad():
            next_action, next_log_pi = self.actor.sample(next_state)
            q1_next = self.critic_1_target(next_state, next_action)
            q2_next = self.critic_2_target(next_state, next_action)
            min_q_next = torch.min(q1_next, q2_next)
            target_q = reward + (1 - done) * self.gamma * (min_q_next - self.alpha * next_log_pi)

        q1 = self.critic_1(state, action)
        q2 = self.critic_2(state, action)

        td_error1 = q1 - target_q
        td_error2 = q2 - target_q

        critic_loss = (
            is_weights * (td_error1.pow(2) + td_error2.pow(2))
        ).mean()

        self.critic_1_optimizer.zero_grad()
        self.critic_2_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_1_optimizer.step()
        self.critic_2_optimizer.step()

        with torch.no_grad():
            td_error = 0.5 * (td_error1.abs() + td_error2.abs())
            priorities = td_error.cpu().numpy().flatten() + 1e-6
        self.replay_buffer.update_priorities(indices, priorities)

        pi, log_pi = self.actor.sample(state)
        q1_pi = self.critic_1(state, pi)
        q2_pi = self.critic_2(state, pi)
        min_q_pi = torch.min(q1_pi, q2_pi)

        actor_loss = (self.alpha * log_pi - min_q_pi).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        if self.automatic_entropy_tuning:
            alpha_loss = -(self.log_alpha * (log_pi + self.target_entropy).detach()).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            self.alpha = self.log_alpha.exp()

        for param, target_param in zip(self.critic_1.parameters(), self.critic_1_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        for param, target_param in zip(self.critic_2.parameters(), self.critic_2_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        return actor_loss.item(), critic_loss.item()
    
    def save(self, directory="./models", filename="sac_satellite"):
        """Save actor, critics, and entropy temperature (if enabled)."""
        if not os.path.exists(directory):
            os.makedirs(directory)

        # Save networks
        torch.save(self.actor.state_dict(),       f"{directory}/{filename}_actor.pth")
        torch.save(self.critic_1.state_dict(),    f"{directory}/{filename}_critic1.pth")
        torch.save(self.critic_2.state_dict(),    f"{directory}/{filename}_critic2.pth")

        # Save entropy temperature (if tuning)
        if self.automatic_entropy_tuning:
            torch.save(self.log_alpha.detach().cpu(), f"{directory}/{filename}_log_alpha.pth")

    def load(self, directory="./models", filename="sac_satellite"):
        """Load actor, critics, and entropy temperature."""
        # Load networks
        self.actor.load_state_dict(torch.load(f"{directory}/{filename}_actor.pth"))
        self.critic_1.load_state_dict(torch.load(f"{directory}/{filename}_critic1.pth"))
        self.critic_2.load_state_dict(torch.load(f"{directory}/{filename}_critic2.pth"))

        # Load entropy temperature
        if self.automatic_entropy_tuning:
            self.log_alpha = torch.load(f"{directory}/{filename}_log_alpha.pth").to(self.device)
            self.log_alpha.requires_grad = True
            self.alpha_optimizer = optim.Adam([self.log_alpha], lr=3e-4)
            self.alpha = self.log_alpha.exp()

        # Send all networks to the correct device
        self.actor.to(self.device)
        self.critic_1.to(self.device)
        self.critic_2.to(self.device)
        self.critic_1_target.load_state_dict(self.critic_1.state_dict())
        self.critic_2_target.load_state_dict(self.critic_2.state_dict())