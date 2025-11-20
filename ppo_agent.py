import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import numpy as np
import os

# A simple buffer to store the trajectory data for one PPO update cycle.
class RolloutBuffer:
    def __init__(self):
        self.actions = []
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.is_terminals = []

    def clear(self):
        del self.actions[:]
        del self.states[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.is_terminals[:]

class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super(ActorCritic, self).__init__()
        
        self.max_action = max_action

        # Actor Network
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim),
            nn.Tanh()  # Tanh activation to keep action means between -1 and 1
        )
        
        # Critic Network
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
        
        # Action standard deviation
        self.action_log_std = nn.Parameter(torch.zeros(1, action_dim))

    def forward(self, state):
        raise NotImplementedError

    def act(self, state):
        """
        Given a state, this function returns an action sampled from the policy distribution,
        along with its log probability.
        """
        action_mean = self.actor(state) * self.max_action
        
        action_std = torch.exp(self.action_log_std)
        dist = Normal(action_mean, action_std)
        
        action = dist.sample()
        action_logprob = dist.log_prob(action).sum(axis=-1)
        
        # Clip the action to be within the valid range
        action = torch.clamp(action, -self.max_action, self.max_action)

        return action, action_logprob

    def evaluate(self, state, action):
        """
        Given a state and action, this function returns the action's log probability
        under the current policy, the state's value, and the distribution's entropy.
        """
        action_mean = self.actor(state) * self.max_action

        action_std = torch.exp(self.action_log_std.expand_as(action_mean))
        dist = Normal(action_mean, action_std)
        
        action_logprobs = dist.log_prob(action).sum(axis=-1)
        dist_entropy = dist.entropy().sum(axis=-1)
        state_values = self.critic(state)
        
        return action_logprobs, state_values, dist_entropy

class PPOAgent:
    def __init__(self, state_dim, action_dim, max_action, actor_lr=3e-4, critic_lr=1e-3, 
                 gamma=0.99, K_epochs=80, eps_clip=0.2, gae_lambda=0.95):
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.gae_lambda = gae_lambda

        self.buffer = RolloutBuffer()

        # The policy network that gets updated
        self.policy = ActorCritic(state_dim, action_dim, max_action).to(self.device)
        self.optimizer = optim.Adam([
            {'params': self.policy.actor.parameters(), 'lr': actor_lr},
            {'params': self.policy.critic.parameters(), 'lr': critic_lr},
            {'params': self.policy.action_log_std, 'lr': actor_lr}
        ])

        # The policy network used for collecting data (the "old" policy)
        self.policy_old = ActorCritic(state_dim, action_dim, max_action).to(self.device)
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.MseLoss = nn.MSELoss()

    def select_action(self, state):
        """
        Select an action from the old policy for data collection.
        This is the method you'll call in your training loop.
        """
        with torch.no_grad():
            state = torch.FloatTensor(state).to(self.device)
            action, action_logprob = self.policy_old.act(state)

        # Store the transition in the buffer
        self.buffer.states.append(state)
        self.buffer.actions.append(action)
        self.buffer.logprobs.append(action_logprob)

        return action.detach().cpu().numpy().flatten()

    def update(self):
        # Monte Carlo estimate of returns and advantages
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(self.buffer.rewards), reversed(self.buffer.is_terminals)):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)
            
        # Normalizing the rewards
        rewards = torch.tensor(rewards, dtype=torch.float32).to(self.device)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)
        rewards = rewards.unsqueeze(1)

        # Convert list to tensor
        old_states = torch.squeeze(torch.stack(self.buffer.states, dim=0)).detach().to(self.device)
        old_actions = torch.squeeze(torch.stack(self.buffer.actions, dim=0)).detach().to(self.device)
        old_logprobs = torch.squeeze(torch.stack(self.buffer.logprobs, dim=0)).detach().to(self.device)

        # Optimize policy for K epochs
        for _ in range(self.K_epochs):
            # Evaluating old actions and values
            logprobs, state_values, dist_entropy = self.policy.evaluate(old_states, old_actions)

            # Finding the ratio (pi_theta / pi_theta__old)
            ratios = torch.exp(logprobs - old_logprobs.detach())

            # Finding Surrogate Loss
            advantages = rewards - state_values.detach()
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1-self.eps_clip, 1+self.eps_clip) * advantages

            # Final loss of clipped objective PPO
            # The 0.5 is for the value loss, 0.01 for entropy bonus
            loss = -torch.min(surr1, surr2) + 0.5*self.MseLoss(state_values, rewards) - 0.01*dist_entropy
            
            # Take gradient step
            self.optimizer.zero_grad()
            loss.mean().backward()
            self.optimizer.step()
            
        # Copy new weights into old policy
        self.policy_old.load_state_dict(self.policy.state_dict())

        # Clear buffer
        self.buffer.clear()
    
    def save(self, directory="./models", filename="ppo_satellite"):
        if not os.path.exists(directory):
            os.makedirs(directory)
        torch.save(self.policy_old.state_dict(), f'{directory}/{filename}.pth')

    def load(self, directory="./models", filename="ppo_satellite"):
        self.policy_old.load_state_dict(torch.load(f'{directory}/{filename}.pth', map_location=self.device))
        self.policy.load_state_dict(torch.load(f'{directory}/{filename}.pth', map_location=self.device))