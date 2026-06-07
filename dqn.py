import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
from collections import deque
GAMMA = 0.99
LR = 1e-3
BATCH_SIZE = 64
EPSILON = 1.0
EPSILON_MIN = 0.01
EPSILON_DECAY = 0.995
MEMORY_SIZE = 10000
TARGET_UPDATE = 10
EPISODES = 300
env = gym.make("CartPole-v1")
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n
class DQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim))
    def forward(self, x):
        return self.network(x)
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (np.array(states),np.array(actions),np.array(rewards),np.array(next_states),np.array(dones))
    def __len__(self):
        return len(self.buffer)
policy_net = DQN(state_dim, action_dim)
target_net = DQN(state_dim, action_dim)
target_net.load_state_dict(policy_net.state_dict())
optimizer = optim.Adam(policy_net.parameters(),lr=LR)
memory = ReplayBuffer(MEMORY_SIZE)
def select_action(state, epsilon):
    if random.random() < epsilon:
        return env.action_space.sample()
    state = torch.FloatTensor(state).unsqueeze(0)
    with torch.no_grad():
        q_values = policy_net(state)
    return q_values.argmax().item()
def train_step():
    if len(memory) < BATCH_SIZE:
        return
    states, actions, rewards, next_states, dones = memory.sample(BATCH_SIZE)
    states = torch.FloatTensor(states)
    actions = torch.LongTensor(actions)
    rewards = torch.FloatTensor(rewards)
    next_states = torch.FloatTensor(next_states)
    dones = torch.FloatTensor(dones)
    current_q = policy_net(states)
    current_q = current_q.gather(1,actions.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        next_q = target_net(next_states)
        max_next_q = next_q.max(1)[0]
        target_q = rewards + GAMMA * max_next_q * (1 - dones)
    loss = nn.MSELoss()(current_q, target_q)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
epsilon = EPSILON
for episode in range(EPISODES):
    state, _ = env.reset()
    total_reward = 0
    done = False
    while not done:
        action = select_action(state, epsilon)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        memory.push(state,action,reward,next_state,done)
        state = next_state
        total_reward += reward
        train_step()
    epsilon = max(EPSILON_MIN,epsilon * EPSILON_DECAY)
    if episode % TARGET_UPDATE == 0:
        target_net.load_state_dict(policy_net.state_dict())
    print(
        f"Episode: {episode} | "
        f"Reward: {total_reward} | "
        f"Epsilon: {epsilon:.3f}"
    )
env.close()