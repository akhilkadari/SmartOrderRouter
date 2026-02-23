"""
Deep Q-Network (DQN) Agent for Order Execution

DQN learns a Q-function Q(s, a) that estimates the expected
cumulative reward for taking action a in state s.

Good for discrete action spaces (execute 0%, 10%, 20%, etc.)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
from dataclasses import dataclass, field
from typing import Optional, Tuple, List
from pathlib import Path


@dataclass
class DQNConfig:
    """Configuration for DQN agent."""
    
    # Network architecture
    hidden_sizes: List[int] = field(default_factory=lambda: [256, 256, 128])
    activation: str = 'relu'
    
    # Training parameters
    learning_rate: float = 1e-4
    gamma: float = 0.99  # Discount factor
    tau: float = 0.005  # Soft update coefficient for target network
    
    # Exploration
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay: float = 0.995
    
    # Replay buffer
    buffer_size: int = 100000
    batch_size: int = 64
    min_buffer_size: int = 1000  # Min samples before training starts
    
    # Training frequency
    train_freq: int = 4  # Train every N steps
    target_update_freq: int = 1000  # Update target network every N steps
    
    # Gradient clipping
    max_grad_norm: float = 10.0
    
    # Device
    device: str = 'auto'


class QNetwork(nn.Module):
    """Q-Network for estimating action values."""
    
    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden_sizes: List[int],
        activation: str = 'relu'
    ):
        super().__init__()
        
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        
        # Activation function
        if activation == 'relu':
            act_fn = nn.ReLU
        elif activation == 'tanh':
            act_fn = nn.Tanh
        elif activation == 'leaky_relu':
            act_fn = nn.LeakyReLU
        else:
            act_fn = nn.ReLU
        
        # Build network
        layers = []
        prev_size = obs_dim
        
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(act_fn())
            prev_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(prev_size, n_actions))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning Q-values for all actions."""
        return self.network(x)


class ReplayBuffer:
    """Experience replay buffer for DQN."""
    
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)
    
    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """Store a transition."""
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        """Sample a batch of transitions."""
        batch = random.sample(self.buffer, batch_size)
        
        states = np.array([t[0] for t in batch])
        actions = np.array([t[1] for t in batch])
        rewards = np.array([t[2] for t in batch])
        next_states = np.array([t[3] for t in batch])
        dones = np.array([t[4] for t in batch])
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self) -> int:
        return len(self.buffer)


class DQNAgent:
    """
    DQN Agent for order execution.
    
    Uses Double DQN to reduce overestimation bias:
    - Online network selects actions
    - Target network evaluates them
    """
    
    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        config: Optional[DQNConfig] = None
    ):
        self.config = config or DQNConfig()
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        
        # Device setup
        if self.config.device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(self.config.device)
        
        # Networks
        self.q_network = QNetwork(
            obs_dim, n_actions, 
            self.config.hidden_sizes,
            self.config.activation
        ).to(self.device)
        
        self.target_network = QNetwork(
            obs_dim, n_actions,
            self.config.hidden_sizes,
            self.config.activation
        ).to(self.device)
        
        # Copy weights to target
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.q_network.parameters(),
            lr=self.config.learning_rate
        )
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(self.config.buffer_size)
        
        # Exploration
        self.epsilon = self.config.epsilon_start
        
        # Tracking
        self.total_steps = 0
        self.training_steps = 0
        self.episode_rewards: List[float] = []
        self.losses: List[float] = []
    
    def select_action(
        self,
        state: np.ndarray,
        explore: bool = True
    ) -> int:
        """
        Select an action using epsilon-greedy policy.
        
        Args:
            state: Current observation
            explore: If True, use epsilon-greedy. If False, be greedy.
            
        Returns:
            Selected action index
        """
        if explore and random.random() < self.epsilon:
            return random.randrange(self.n_actions)
        
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            return q_values.argmax(dim=1).item()
    
    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """Store a transition in the replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done)
        self.total_steps += 1
    
    def train_step(self) -> Optional[float]:
        """
        Perform one training step.
        
        Returns:
            Loss value if training occurred, None otherwise
        """
        # Check if we should train
        if len(self.replay_buffer) < self.config.min_buffer_size:
            return None
        
        if self.total_steps % self.config.train_freq != 0:
            return None
        
        # Sample batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.config.batch_size
        )
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        
        # Current Q values
        current_q = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # Double DQN: use online network to select actions, target to evaluate
        with torch.no_grad():
            # Select actions with online network
            next_actions = self.q_network(next_states).argmax(dim=1, keepdim=True)
            # Evaluate with target network
            next_q = self.target_network(next_states).gather(1, next_actions)
            # Target Q value
            target_q = rewards.unsqueeze(1) + (1 - dones.unsqueeze(1)) * self.config.gamma * next_q
        
        # Loss
        loss = nn.MSELoss()(current_q, target_q)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            self.q_network.parameters(),
            self.config.max_grad_norm
        )
        
        self.optimizer.step()
        
        # Soft update target network
        if self.training_steps % self.config.target_update_freq == 0:
            self._soft_update_target()
        
        self.training_steps += 1
        loss_value = loss.item()
        self.losses.append(loss_value)
        
        # Decay epsilon
        self.epsilon = max(
            self.config.epsilon_end,
            self.epsilon * self.config.epsilon_decay
        )
        
        return loss_value
    
    def _soft_update_target(self):
        """Soft update target network weights."""
        for target_param, param in zip(
            self.target_network.parameters(),
            self.q_network.parameters()
        ):
            target_param.data.copy_(
                self.config.tau * param.data + 
                (1 - self.config.tau) * target_param.data
            )
    
    def end_episode(self, episode_reward: float):
        """Called at end of episode for bookkeeping."""
        self.episode_rewards.append(episode_reward)
    
    def save(self, path: str):
        """Save the agent to disk."""
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'total_steps': self.total_steps,
            'training_steps': self.training_steps,
            'config': self.config,
        }, path)
    
    def load(self, path: str):
        """Load the agent from disk."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
        self.total_steps = checkpoint['total_steps']
        self.training_steps = checkpoint['training_steps']
    
    def get_stats(self) -> dict:
        """Get training statistics."""
        return {
            'total_steps': self.total_steps,
            'training_steps': self.training_steps,
            'epsilon': self.epsilon,
            'buffer_size': len(self.replay_buffer),
            'avg_reward': np.mean(self.episode_rewards[-100:]) if self.episode_rewards else 0,
            'avg_loss': np.mean(self.losses[-100:]) if self.losses else 0,
        }


def train_dqn(
    env,
    agent: DQNAgent,
    n_episodes: int = 1000,
    max_steps: int = 100,
    eval_freq: int = 50,
    verbose: bool = True
) -> dict:
    """
    Train a DQN agent on the trading environment.
    
    Args:
        env: Gymnasium environment
        agent: DQN agent
        n_episodes: Number of episodes to train
        max_steps: Maximum steps per episode
        eval_freq: Evaluate every N episodes
        verbose: Print progress
        
    Returns:
        Training history
    """
    history = {
        'episode_rewards': [],
        'episode_lengths': [],
        'losses': [],
        'epsilons': [],
    }
    
    for episode in range(n_episodes):
        state, _ = env.reset()
        episode_reward = 0
        
        for step in range(max_steps):
            # Select action
            action = agent.select_action(state, explore=True)
            
            # Take step
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # Store transition
            agent.store_transition(state, action, reward, next_state, done)
            
            # Train
            agent.train_step()
            
            episode_reward += reward
            state = next_state
            
            if done:
                break
        
        # End episode
        agent.end_episode(episode_reward)
        history['episode_rewards'].append(episode_reward)
        history['episode_lengths'].append(step + 1)
        history['epsilons'].append(agent.epsilon)
        
        if agent.losses:
            history['losses'].append(agent.losses[-1])
        
        # Logging
        if verbose and (episode + 1) % eval_freq == 0:
            avg_reward = np.mean(history['episode_rewards'][-eval_freq:])
            avg_length = np.mean(history['episode_lengths'][-eval_freq:])
            print(
                f"Episode {episode + 1}/{n_episodes} | "
                f"Avg Reward: {avg_reward:.2f} | "
                f"Avg Length: {avg_length:.1f} | "
                f"Epsilon: {agent.epsilon:.3f}"
            )
    
    return history
