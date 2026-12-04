import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
from torch.utils.data import BatchSampler, SubsetRandomSampler
import numpy as np
import os

# Helper for proper initialization
def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer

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

        # CRITIC
        self.critic = nn.Sequential(
            layer_init(nn.Linear(state_dim, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 1), std=1.0)
        )

        # ACTOR
        self.actor = nn.Sequential(
            layer_init(nn.Linear(state_dim, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, action_dim), std=0.01) 
        )
        
        # Learnable std deviation
        self.action_log_std = nn.Parameter(torch.zeros(1, action_dim) - 0.5)

    def act(self, state):
        action_mean = self.actor(state)
        current_log_std = torch.clamp(self.action_log_std, min=-2.0, max=2.0)
        action_std = torch.exp(current_log_std)
        dist = Normal(action_mean, action_std)
        
        # Sample from the unbounded Gaussian
        x_t = dist.rsample()  # rsample allows gradients to flow (reparameterization trick)
        
        # Squash to [-1, 1] using Tanh
        y_t = torch.tanh(x_t)
        
        # We don't need the log_prob in 'act' for inference, but we need it for the buffer.
        # We must correct the log_prob for the Tanh transformation.
        # log_prob(y) = log_prob(x) - sum(log(1 - tanh(x)^2))
        action_logprob = dist.log_prob(x_t).sum(axis=-1)
        action_logprob -= (2 * (np.log(2) - x_t - torch.nn.functional.softplus(-2 * x_t))).sum(axis=1)

        # Scale to max_action (if your env uses range different than [-1, 1])
        action = y_t * self.max_action
        
        # IMPORTANT: Return x_t (the Gaussian sample) to the buffer, NOT the squashed action!
        # We need x_t to reconstruct the distribution during the update step.
        return action, x_t, action_logprob

    def evaluate(self, state, action_raw_gaussian):
        # Note: The 'action' passed here must be the Gaussian sample (x_t), 
        # NOT the squashed action from the environment.
        
        action_mean = self.actor(state)
        current_log_std = torch.clamp(self.action_log_std, min=-2.0, max=2.0)
        action_std = torch.exp(current_log_std.expand_as(action_mean))
        dist = Normal(action_mean, action_std)
        
        # Calculate log_prob of the raw gaussian
        action_logprobs = dist.log_prob(action_raw_gaussian).sum(axis=-1)
        
        # Apply the Tanh Jacobian correction again
        # This formula is numerically stable for: log(1 - tanh(x)^2)
        action_logprobs -= (2 * (np.log(2) - action_raw_gaussian - torch.nn.functional.softplus(-2 * action_raw_gaussian))).sum(axis=1)
        
        # Entropy is tricky with TanhNormal. Approximating with Gaussian entropy is usually "fine" for PPO.
        dist_entropy = dist.entropy().sum(axis=-1)
        
        state_values = self.critic(state)
        
        return action_logprobs, state_values, dist_entropy

class PPOAgent:
    def __init__(self, state_dim, action_dim, max_action, lr=1e-4, gamma=0.99, K_epochs=20, eps_clip=0.2, batch_size=64):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.gae_lambda = 0.95
        self.batch_size = batch_size
        
        self.buffer = RolloutBuffer()

        self.policy = ActorCritic(state_dim, action_dim, max_action).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr, eps=1e-5)

        self.policy_old = ActorCritic(state_dim, action_dim, max_action).to(self.device)
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        self.MseLoss = nn.MSELoss()

    def select_action(self, state):
        with torch.no_grad():
            # State to tensor, but keep result on CPU for buffer
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            action_clamped, action_raw, action_logprob = self.policy_old.act(state_t)

        # Store CPU tensors/numpy to save VRAM
        self.buffer.states.append(torch.FloatTensor(state)) 
        self.buffer.actions.append(action_raw.cpu().squeeze())
        self.buffer.logprobs.append(action_logprob.cpu().squeeze())

        return action_clamped.cpu().numpy().flatten()
    
    def store_outcome(self, reward, done, truncated):
        self.buffer.rewards.append(reward)
        is_terminal = done and not truncated
        self.buffer.is_terminals.append(is_terminal)

    def update(self, next_state, done):
        # 1. Prepare data (Now we move to GPU)
        old_states = torch.stack(self.buffer.states, dim=0).to(self.device)
        old_actions = torch.stack(self.buffer.actions, dim=0).to(self.device)
        old_logprobs = torch.stack(self.buffer.logprobs, dim=0).to(self.device)
        
        rewards = np.array(self.buffer.rewards)
        is_terminals = np.array(self.buffer.is_terminals)
        
        # 2. GAE Calculation
        with torch.no_grad():
            values = self.policy.critic(old_states).squeeze().cpu().numpy()
            next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)
            next_value = self.policy.critic(next_state_tensor).squeeze().item()

        returns = np.zeros_like(rewards)
        advantages = np.zeros_like(rewards)
        
        gae = 0
        for step in reversed(range(len(rewards))):
            if step == len(rewards) - 1:
                next_non_terminal = 1.0 - float(done) # External done flag for the very last step
                next_val = next_value
            else:
                next_non_terminal = 1.0 - float(is_terminals[step])
                next_val = values[step + 1]

            delta = rewards[step] + self.gamma * next_val * next_non_terminal - values[step]
            gae = delta + self.gamma * self.gae_lambda * next_non_terminal * gae
            advantages[step] = gae
            returns[step] = gae + values[step]

        returns = torch.tensor(returns, dtype=torch.float32).to(self.device)
        advantages = torch.tensor(advantages, dtype=torch.float32).to(self.device)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # 3. Optimization
        dataset_size = len(old_states)

        avg_loss = 0
        avg_val_loss = 0
        avg_entr_loss = 0
        
        for _ in range(self.K_epochs):
            sampler = BatchSampler(SubsetRandomSampler(range(dataset_size)), self.batch_size, drop_last=False)

            for indices in sampler:
                mb_states = old_states[indices]
                mb_actions = old_actions[indices]
                mb_old_logprobs = old_logprobs[indices]
                mb_returns = returns[indices]
                mb_advantages = advantages[indices]
                
                logprobs, state_values, dist_entropy = self.policy.evaluate(mb_states, mb_actions)
                state_values = state_values.squeeze()
                
                # Ratio
                ratios = torch.exp(logprobs - mb_old_logprobs)

                # Surrogate Loss
                surr1 = ratios * mb_advantages
                surr2 = torch.clamp(ratios, 1-self.eps_clip, 1+self.eps_clip) * mb_advantages

                # Value function loss (Vanilla MSE)
                # Note: Some implementations clip value loss too, but MSE is fine for basic PPO
                loss_value = self.MseLoss(state_values, mb_returns)

                # Entropy loss
                loss_entropy = dist_entropy.mean()

                # Total Loss
                loss = -torch.min(surr1, surr2).mean() + 0.5 * loss_value - 0.01 * loss_entropy

                avg_loss += loss.item()
                avg_val_loss += loss_value.item()
                avg_entr_loss += loss_entropy.item()
                
                self.optimizer.zero_grad()
                loss.backward()
                
                # Gradient Clipping (Global Norm) - Essential for stability
                nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                
                self.optimizer.step()
            
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.buffer.clear()

        with torch.no_grad():
            avg_std = torch.exp(self.policy.action_log_std).mean().item()

        n_updates = self.K_epochs * (dataset_size / self.batch_size)
        return {
            "loss": avg_loss / n_updates,
            "val_loss": avg_val_loss / n_updates,
            "entropy": avg_entr_loss / n_updates,
            "sigma": avg_std
        }
    
    def save(self, directory, filename):
        # Ensure the directory exists
        if not os.path.exists(directory):
            os.makedirs(directory)
        full_path = os.path.join(directory, f'{filename}.pth')
        torch.save(self.policy.state_dict(), full_path)
        print(f"Saved model to {full_path}")

    def load(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"No model found at {path}")
        print(f"Loading model from {path}...")
        self.policy_old.load_state_dict(torch.load(path, map_location=self.device))
        self.policy.load_state_dict(torch.load(path, map_location=self.device))