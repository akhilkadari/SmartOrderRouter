"""
Proximal Policy Optimization (PPO) Agent for Order Execution

PPO is a policy gradient method that:
- Learns a policy π(a|s) directly
- Uses a clipped objective to ensure stable updates
- Works with both discrete and continuous action spaces

Generally more stable than DQN for complex environments.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical, Normal
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Union
from pathlib import Path


@dataclass
class PPOConfig:
    """Configuration for PPO agent."""
    
    # Network architecture
    hidden_sizes: List[int] = field(default_factory=lambda: [256, 256])
    activation: str = 'tanh'
    
    # PPO hyperparameters
    learning_rate: float = 3e-4
    gamma: float = 0.99  # Discount factor
    gae_lambda: float = 0.95  # GAE lambda
    clip_epsilon: float = 0.2  # PPO clip parameter
    
    # Value function
    value_coef: float = 0.5  # Value loss coefficient
    entropy_coef: float = 0.01  # Entropy bonus coefficient
    
    # Training
    n_steps: int = 2048  # Steps per rollout
    n_epochs: int = 10  # Epochs per update
    batch_size: int = 64
    max_grad_norm: float = 0.5
    
    # Action space
    action_type: str = 'discrete'  # 'discrete' or 'continuous'
    
    # Device
    device: str = 'auto'


class ActorCriticNetwork(nn.Module):
    """
    Actor-Critic network for PPO.
    
    Shared feature extraction with separate policy and value heads.
    """
    
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: List[int],
        activation: str = 'tanh',
        action_type: str = 'discrete'
    ):
        super().__init__()
        
        self.action_type = action_type
        
        # Activation
        if activation == 'relu':
            act_fn = nn.ReLU
        elif activation == 'tanh':
            act_fn = nn.Tanh
        else:
            act_fn = nn.Tanh
        
        # Shared feature network
        layers = []
        prev_size = obs_dim
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(act_fn())
            prev_size = hidden_size
        
        self.shared = nn.Sequential(*layers)
        
        # Policy head
        if action_type == 'discrete':
            self.policy = nn.Linear(prev_size, action_dim)
        else:
            # For continuous: output mean and log_std
            self.policy_mean = nn.Linear(prev_size, action_dim)
            self.policy_log_std = nn.Parameter(torch.zeros(action_dim))
        
        # Value head
        self.value = nn.Linear(prev_size, 1)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights using orthogonal initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.zeros_(module.bias)
    
    def forward(
        self,
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Returns:
            policy_output: Logits (discrete) or (mean, log_std) (continuous)
            value: State value estimate
        """
        features = self.shared(x)
        
        if self.action_type == 'discrete':
            policy_output = self.policy(features)
        else:
            mean = self.policy_mean(features)
            log_std = self.policy_log_std.expand_as(mean)
            policy_output = (mean, log_std)
        
        value = self.value(features)
        
        return policy_output, value
    
    def get_action_and_value(
        self,
        x: torch.Tensor,
        action: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get action, log probability, entropy, and value.
        
        If action is provided, returns log prob of that action.
        Otherwise, samples a new action.
        """
        policy_output, value = self.forward(x)
        
        if self.action_type == 'discrete':
            dist = Categorical(logits=policy_output)
            if action is None:
                action = dist.sample()
            log_prob = dist.log_prob(action)
            entropy = dist.entropy()
        else:
            mean, log_std = policy_output
            std = log_std.exp()
            dist = Normal(mean, std)
            if action is None:
                action = dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1)
        
        return action, log_prob, entropy, value.squeeze(-1)


class RolloutBuffer:
    """Buffer for storing rollout data."""
    
    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []
    
    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        value: float,
        log_prob: float,
        done: bool
    ):
        """Store one step of rollout."""
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.log_probs.append(log_prob)
        self.dones.append(done)
    
    def clear(self):
        """Clear the buffer."""
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []
    
    def get(self) -> Tuple[np.ndarray, ...]:
        """Get all data as numpy arrays."""
        return (
            np.array(self.states),
            np.array(self.actions),
            np.array(self.rewards),
            np.array(self.values),
            np.array(self.log_probs),
            np.array(self.dones)
        )
    
    def __len__(self) -> int:
        return len(self.states)


class PPOAgent:
    """
    PPO Agent for order execution.
    
    Learns a policy that maps states to action probabilities,
    optimizing for cumulative reward (minimizing execution cost).
    """
    
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        config: Optional[PPOConfig] = None
    ):
        self.config = config or PPOConfig()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        
        # Device
        if self.config.device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(self.config.device)
        
        # Network
        self.network = ActorCriticNetwork(
            obs_dim, action_dim,
            self.config.hidden_sizes,
            self.config.activation,
            self.config.action_type
        ).to(self.device)
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.network.parameters(),
            lr=self.config.learning_rate
        )
        
        # Rollout buffer
        self.buffer = RolloutBuffer()
        
        # Statistics
        self.total_steps = 0
        self.episode_rewards: List[float] = []
        self.losses: List[dict] = []
    
    def select_action(
        self,
        state: np.ndarray,
        explore: bool = True
    ) -> Tuple[int, float, float]:
        """
        Select an action.
        
        Returns:
            action, log_prob, value
        """
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            
            if explore:
                action, log_prob, _, value = self.network.get_action_and_value(
                    state_tensor
                )
            else:
                # Greedy action
                policy_output, value = self.network(state_tensor)
                if self.config.action_type == 'discrete':
                    action = policy_output.argmax(dim=-1)
                    dist = Categorical(logits=policy_output)
                    log_prob = dist.log_prob(action)
                else:
                    mean, _ = policy_output
                    action = mean
                    log_prob = torch.zeros(1)
            
            return (
                action.cpu().numpy().item() if self.config.action_type == 'discrete' 
                else action.cpu().numpy().squeeze(),
                log_prob.cpu().numpy().item(),
                value.cpu().numpy().item()
            )
    
    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        value: float,
        log_prob: float,
        done: bool
    ):
        """Store a transition."""
        self.buffer.push(state, action, reward, value, log_prob, done)
        self.total_steps += 1
    
    def compute_gae(
        self,
        rewards: np.ndarray,
        values: np.ndarray,
        dones: np.ndarray,
        next_value: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute Generalized Advantage Estimation (GAE).
        
        Returns:
            advantages, returns
        """
        n_steps = len(rewards)
        advantages = np.zeros(n_steps)
        last_gae = 0
        
        for t in reversed(range(n_steps)):
            if t == n_steps - 1:
                next_val = next_value
            else:
                next_val = values[t + 1]
            
            next_non_terminal = 1.0 - dones[t]
            delta = rewards[t] + self.config.gamma * next_val * next_non_terminal - values[t]
            advantages[t] = last_gae = delta + self.config.gamma * self.config.gae_lambda * next_non_terminal * last_gae
        
        returns = advantages + values
        
        return advantages, returns
    
    def train(self, next_value: float) -> dict:
        """
        Train on collected rollout data.
        
        Args:
            next_value: Value estimate for state after rollout
            
        Returns:
            Dict of loss values
        """
        # Get rollout data
        states, actions, rewards, values, log_probs, dones = self.buffer.get()
        
        # Compute GAE
        advantages, returns = self.compute_gae(rewards, values, dones, next_value)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device) if self.config.action_type == 'discrete' \
                  else torch.FloatTensor(actions).to(self.device)
        old_log_probs = torch.FloatTensor(log_probs).to(self.device)
        advantages = torch.FloatTensor(advantages).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)
        
        # Training statistics
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy_loss = 0
        n_updates = 0
        
        # Multiple epochs over the data
        indices = np.arange(len(states))
        
        for epoch in range(self.config.n_epochs):
            np.random.shuffle(indices)
            
            for start in range(0, len(states), self.config.batch_size):
                end = start + self.config.batch_size
                batch_indices = indices[start:end]
                
                # Get batch
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                
                # Get current policy outputs
                _, new_log_probs, entropy, new_values = self.network.get_action_and_value(
                    batch_states, batch_actions
                )
                
                # Policy loss (clipped surrogate objective)
                ratio = (new_log_probs - batch_old_log_probs).exp()
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(
                    ratio,
                    1 - self.config.clip_epsilon,
                    1 + self.config.clip_epsilon
                ) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss
                value_loss = nn.MSELoss()(new_values, batch_returns)
                
                # Entropy loss (negative for maximization)
                entropy_loss = -entropy.mean()
                
                # Total loss
                loss = (
                    policy_loss +
                    self.config.value_coef * value_loss +
                    self.config.entropy_coef * entropy_loss
                )
                
                # Optimize
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.network.parameters(),
                    self.config.max_grad_norm
                )
                self.optimizer.step()
                
                # Track losses
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy_loss += entropy_loss.item()
                n_updates += 1
        
        # Clear buffer
        self.buffer.clear()
        
        # Return average losses
        loss_info = {
            'policy_loss': total_policy_loss / n_updates,
            'value_loss': total_value_loss / n_updates,
            'entropy_loss': total_entropy_loss / n_updates,
            'n_updates': n_updates,
        }
        self.losses.append(loss_info)
        
        return loss_info
    
    def end_episode(self, episode_reward: float):
        """Called at end of episode."""
        self.episode_rewards.append(episode_reward)
    
    def save(self, path: str):
        """Save agent to disk."""
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            'network': self.network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'total_steps': self.total_steps,
            'config': self.config,
        }, path)
    
    def load(self, path: str):
        """Load agent from disk."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.network.load_state_dict(checkpoint['network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.total_steps = checkpoint['total_steps']
    
    def get_stats(self) -> dict:
        """Get training statistics."""
        return {
            'total_steps': self.total_steps,
            'avg_reward': np.mean(self.episode_rewards[-100:]) if self.episode_rewards else 0,
            'avg_policy_loss': np.mean([l['policy_loss'] for l in self.losses[-10:]]) if self.losses else 0,
            'avg_value_loss': np.mean([l['value_loss'] for l in self.losses[-10:]]) if self.losses else 0,
        }


def train_ppo(
    env,
    agent: PPOAgent,
    n_episodes: int = 1000,
    max_steps: int = 100,
    eval_freq: int = 50,
    verbose: bool = True
) -> dict:
    """
    Train a PPO agent on the trading environment.
    
    Args:
        env: Gymnasium environment
        agent: PPO agent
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
        'policy_losses': [],
        'value_losses': [],
    }
    
    state, _ = env.reset()
    episode_reward = 0
    episode_length = 0
    episode = 0
    
    while episode < n_episodes:
        # Select action
        action, log_prob, value = agent.select_action(state, explore=True)
        
        # Take step
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        # Store transition
        agent.store_transition(state, action, reward, value, log_prob, done)
        
        episode_reward += reward
        episode_length += 1
        state = next_state
        
        # Train when buffer is full
        if len(agent.buffer) >= agent.config.n_steps:
            # Get value estimate for last state
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(agent.device)
                _, next_value = agent.network(state_tensor)
                next_value = next_value.item()
            
            # Train
            loss_info = agent.train(next_value)
            history['policy_losses'].append(loss_info['policy_loss'])
            history['value_losses'].append(loss_info['value_loss'])
        
        # Episode end
        if done or episode_length >= max_steps:
            agent.end_episode(episode_reward)
            history['episode_rewards'].append(episode_reward)
            history['episode_lengths'].append(episode_length)
            
            # Logging
            if verbose and (episode + 1) % eval_freq == 0:
                avg_reward = np.mean(history['episode_rewards'][-eval_freq:])
                avg_length = np.mean(history['episode_lengths'][-eval_freq:])
                print(
                    f"Episode {episode + 1}/{n_episodes} | "
                    f"Avg Reward: {avg_reward:.2f} | "
                    f"Avg Length: {avg_length:.1f}"
                )
            
            # Reset
            state, _ = env.reset()
            episode_reward = 0
            episode_length = 0
            episode += 1
    
    return history
