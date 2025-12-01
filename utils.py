import numpy as np
import torch
import random
from collections import deque
import gymnasium as gym
import pickle
from numba import jit

@jit(nopython=True)
def retrieve_indices_numba(tree, values, capacity):
    """
    Vectorized tree search using Numba.
    Walks down the tree to find the leaf index for each value in 'values'.
    """
    num_samples = len(values)
    indices = np.zeros(num_samples, dtype=np.int64)
    tree_len = len(tree)
    
    for i in range(num_samples):
        v = values[i]
        idx = 0
        
        while True:
            left = 2 * idx + 1
            right = left + 1
            
            if left >= tree_len:
                break
            
            left_val = tree[left]
            if v <= left_val:
                idx = left
            else:
                v -= left_val
                idx = right
                
        indices[i] = idx
        
    return indices

class ReplayBuffer:
    def __init__(self, max_size=1e6):
        self.buffer = deque(maxlen=int(max_size))

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = map(np.stack, zip(*batch))
        return (
            torch.FloatTensor(state),
            torch.FloatTensor(action),
            torch.FloatTensor(reward).unsqueeze(1),
            torch.FloatTensor(next_state),
            torch.FloatTensor(done).unsqueeze(1),
        )

    def __len__(self):
        return len(self.buffer)

class SumTree:
    def __init__(self, capacity):
        self.capacity = int(capacity)
        self.tree = np.zeros(2 * capacity - 1)
        self.n_entries = 0
        self.write = 0

    def _propagate(self, idx, change):
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)

    def total(self):
        return self.tree[0]

    def add(self, p):
        idx = self.write + self.capacity - 1
        self.update(idx, p)
        self.write += 1
        if self.write >= self.capacity:
            self.write = 0
        if self.n_entries < self.capacity:
            self.n_entries += 1
        return self.write - 1

    def update(self, idx, p):
        change = p - self.tree[idx]
        self.tree[idx] = p
        self._propagate(idx, change)

    def get_batch(self, s):
        """
        Vectorized retrieval using Numba.
        Returns:
            tree_indices: The indices in the tree array
            priorities: The priority values at those indices
            data_indices: The indices to map back to the ReplayBuffer storage
        """
        idx = retrieve_indices_numba(self.tree, s, self.capacity)
        data_idxs = idx - self.capacity + 1
        priorities = self.tree[idx]
        
        return idx, priorities, data_idxs
    
class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha=0.6, beta=0.4, beta_increment_per_sampling=0.001, eps=1e-5):
        self.tree = SumTree(capacity)
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_increment_per_sampling = beta_increment_per_sampling
        self.eps = eps
        self.max_priority = 1.0
        self.states = None
        self.actions = None
        self.rewards = None
        self.next_states = None
        self.dones = None

    def push(self, state, action, reward, next_state, done):
        if self.states is None:
            self.states = np.zeros((self.capacity, *state.shape), dtype=np.float32)
            self.actions = np.zeros((self.capacity, *action.shape), dtype=np.float32)
            self.rewards = np.zeros((self.capacity, 1), dtype=np.float32)
            self.next_states = np.zeros((self.capacity, *next_state.shape), dtype=np.float32)
            self.dones = np.zeros((self.capacity, 1), dtype=np.float32)
        idx = self.tree.write
        self.tree.add(self.max_priority)
        self.states[idx] = state
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.next_states[idx] = next_state
        self.dones[idx] = done

    def sample(self, batch_size):
        segment = self.tree.total() / batch_size
        bounds = np.arange(batch_size) * segment
        s = np.random.uniform(bounds, bounds + segment)
        tree_idxs, priorities, data_idxs = self.tree.get_batch(s)
        self.beta = np.min([1., self.beta + self.beta_increment_per_sampling])
        sampling_probabilities = priorities / self.tree.total()
        is_weights = np.power(self.tree.n_entries * sampling_probabilities, -self.beta)
        is_weights /= is_weights.max()
        idx = data_idxs % self.capacity
        
        b_state = torch.FloatTensor(self.states[idx])
        b_action = torch.FloatTensor(self.actions[idx])
        b_reward = torch.FloatTensor(self.rewards[idx])
        b_next_state = torch.FloatTensor(self.next_states[idx])
        b_done = torch.FloatTensor(self.dones[idx])
        b_weights = torch.FloatTensor(is_weights).unsqueeze(1)

        return (
            (b_state, b_action, b_reward, b_next_state, b_done),
            tree_idxs,
            b_weights
        )

    def update_priorities(self, batch_indices, td_errors):
        priorities = (np.abs(td_errors) + self.eps) ** self.alpha
        for idx, priority in zip(batch_indices, priorities):
            self.tree.update(idx, priority)
        
        if priorities.max() > self.max_priority:
            self.max_priority = priorities.max()

    def __len__(self):
        return self.tree.n_entries

class NormalizationWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.n = np.zeros(env.observation_space.shape[0])
        self.mean = np.zeros(env.observation_space.shape[0])
        self.var = np.ones(env.observation_space.shape[0])
        self.count = 1e-4

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        self.update(obs)
        obs = self.normalize(obs)
        return obs, reward, done, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.update(obs)
        obs = self.normalize(obs)
        return obs, info

    def update(self, x):
        if x.ndim == 1:
            x = x[np.newaxis, :] 
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        new_var = M2 / tot_count
        
        self.mean = new_mean
        self.var = new_var
        self.count = tot_count

    def normalize(self, obs):
        return (obs - self.mean) / (np.sqrt(self.var) + 1e-8)
    
    def save_stats(self, path):
        with open(path, 'wb') as f:
            pickle.dump({'mean': self.mean, 'var': self.var, 'count': self.count}, f)
            
    def load_stats(self, path):
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.mean = data['mean']
            self.var = data['var']
            self.count = data['count']

# Buffer classes taken from homework 2

# class NStepReplayBuffer(ReplayBuffer):
#     def __init__(self, capacity, n_step, gamma, state_size, device):
#         super().__init__(capacity, state_size, device=device)
#         self.n_step = n_step
#         self.n_step_buffer = deque([], maxlen=n_step)
#         self.gamma = gamma

#     def __repr__(self) -> str:
#         return f'{self.n_step}StepReplayBuffer'

#     def n_step_handler(self):
#         """Get n-step state, action, reward and done for the transition, discard those rewards after done=True"""
#         state, action, _, _ = self.n_step_buffer[0]
#         reward = 0.0
#         done = False

#         for i, transition in enumerate(self.n_step_buffer):
#             _, _, reward_k, done_k = transition
#             if done:
#                 break
#             reward += (self.gamma ** i) * reward_k
#             if done_k:
#                 done = True
#         return state, action, reward, done

#     def add(self, transition):
#         state, action, reward, next_state, done = transition
#         self.n_step_buffer.append((state, action, reward, done))
#         if len(self.n_step_buffer) < self.n_step:
#             return
#         state, action, reward, done = self.n_step_handler()
#         super().add((state, action, reward, next_state, done))


# class PrioritizedReplayBuffer(ReplayBuffer):
#     def __init__(self, capacity, eps, alpha, beta, state_size, device):
#         self.weights = np.zeros(capacity, dtype=np.float32) # stores weights for importance sampling
#         self.eps = eps  # minimal priority for stability
#         self.alpha = alpha  # determines how much prioritization is used, α = 0 corresponding to the uniform case
#         self.beta = beta  # determines the amount of importance-sampling correction, b = 1 fully compensate for the non-uniform probabilities
#         self.max_priority = eps  # priority for new samples, init as eps
#         super().__init__(capacity, state_size, device=device)

#     def add(self, transition):
#         """
#         Add a new experience to memory, and update it's priority to the max_priority.
#         """
#         self.weights[self.idx] = self.max_priority
#         super().add(transition)

#     def sample(self, batch_size):
#         """
#         Sample a batch of experiences from the buffer with priority, and calculates the weights used for the correction of bias used in the Q-learning update
#         Returns:
#             batch: a batch of experiences as in the normal replay buffer
#             weights: torch.Tensor (batch_size, ), importance sampling weights for each sample
#             sample_idxs: numpy.ndarray (batch_size, ), the indexes of the sample in the buffer
#         """
#         priorities_for_sampling = self.weights[:self.size]
#         probs = priorities_for_sampling / np.sum(priorities_for_sampling)
#         sample_idxs = np.random.choice(self.size, batch_size, p = probs, replace = True)
#         sample_probs = probs[sample_idxs]
#         weights = (self.size * sample_probs) ** -self.beta
#         weights = weights / np.max(weights)
#         weights = torch.from_numpy(weights).to(self.device).float()
        
#         states = self.state[sample_idxs].to(self.device)
#         actions = self.action[sample_idxs].to(self.device)
#         rewards = self.reward[sample_idxs].unsqueeze(1).to(self.device)
#         next_states = self.next_state[sample_idxs].to(self.device)
#         dones = self.done[sample_idxs].unsqueeze(1).to(self.device)
#         batch = (states, actions, rewards, next_states, dones)
#         return batch, weights, sample_idxs

#     def update_priorities(self, data_idxs, priorities: np.ndarray):
#         priorities = priorities.squeeze()
#         priorities = (priorities + self.eps) ** self.alpha

#         self.weights[data_idxs] = priorities
#         self.max_priority = max(self.weights)

#     def __repr__(self) -> str:
#         return 'PrioritizedReplayBuffer'


# class PrioritizedNStepReplayBuffer(PrioritizedReplayBuffer):
#     def __init__(self, capacity, eps, alpha, beta, n_step, gamma, state_size, device):
#         super().__init__(capacity, eps, alpha, beta, state_size, device)
#         self.n_step = n_step
#         self.gamma = gamma
#         self.n_step_buffer = deque([], maxlen = n_step)
#     def __repr__(self) -> str:
#         return f'Prioritized{self.n_step}StepReplayBuffer'

#     def add(self, transition):
#         state, action, reward, next_state, done = transition
#         self.n_step_buffer.append((state, action, reward, done))
#         if len(self.n_step_buffer) < self.n_step:
#             return
        
#         n_step_state, n_step_action, n_step_reward, n_step_done = self.n_step_handler()
#         n_step_transition = (n_step_state, n_step_action, n_step_reward, next_state, n_step_done)
#         super().add(n_step_transition)

#     def n_step_handler(self):
#         state, action, _, _ = self.n_step_buffer[0]
#         reward = 0.0
#         done = False

#         for i, transition in enumerate(self.n_step_buffer):
#             _, _, reward_k, done_k = transition
#             if done:
#                 break
#             reward += (self.gamma ** i) * reward_k
#             if done_k:
#                 done = True
#         return state, action, reward, done