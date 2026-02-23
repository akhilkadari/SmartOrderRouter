#!/usr/bin/env python3
"""
Training script for Smart Order Router RL agents.

Usage:
    python scripts/train.py --agent dqn --episodes 1000
    python scripts/train.py --agent ppo --episodes 2000 --save-path models/ppo_agent.pt
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch

from src.environment.trading_env import TradingEnv, ExecutionEnvConfig
from src.agents.dqn import DQNAgent, DQNConfig, train_dqn
from src.agents.ppo import PPOAgent, PPOConfig, train_ppo
from src.visualization.visualizer import plot_training_curves


def parse_args():
    parser = argparse.ArgumentParser(description='Train RL agent for order execution')
    
    # Agent selection
    parser.add_argument('--agent', type=str, default='dqn', choices=['dqn', 'ppo'],
                       help='Agent type to train')
    
    # Training parameters
    parser.add_argument('--episodes', type=int, default=1000,
                       help='Number of training episodes')
    parser.add_argument('--max-steps', type=int, default=100,
                       help='Maximum steps per episode')
    parser.add_argument('--lr', type=float, default=None,
                       help='Learning rate (uses default if not specified)')
    
    # Environment parameters
    parser.add_argument('--order-size', type=int, default=10000,
                       help='Order size for training')
    parser.add_argument('--side', type=str, default='buy', choices=['buy', 'sell'],
                       help='Order side')
    
    # Output
    parser.add_argument('--save-path', type=str, default='models/agent.pt',
                       help='Path to save trained agent')
    parser.add_argument('--plot', action='store_true',
                       help='Show training plots')
    parser.add_argument('--eval-freq', type=int, default=50,
                       help='Print stats every N episodes')
    
    # Reproducibility
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Set seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    print("="*60)
    print("Smart Order Router - Training")
    print("="*60)
    print(f"Agent Type: {args.agent.upper()}")
    print(f"Episodes: {args.episodes}")
    print(f"Order Size: {args.order_size}")
    print(f"Side: {args.side}")
    print("="*60)
    
    # Create environment
    env_config = ExecutionEnvConfig(
        total_quantity=args.order_size,
        side=args.side,
        max_steps=args.max_steps,
        action_type='discrete',
        n_discrete_actions=11,
    )
    env = TradingEnv(env_config)
    
    # Get dimensions
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    print(f"Observation dim: {obs_dim}")
    print(f"Action dim: {action_dim}")
    print("="*60)
    
    # Create agent
    if args.agent == 'dqn':
        config = DQNConfig()
        if args.lr:
            config.learning_rate = args.lr
        
        agent = DQNAgent(obs_dim, action_dim, config)
        
        print("Training DQN agent...")
        history = train_dqn(
            env=env,
            agent=agent,
            n_episodes=args.episodes,
            max_steps=args.max_steps,
            eval_freq=args.eval_freq,
            verbose=True
        )
        
    else:  # PPO
        config = PPOConfig()
        if args.lr:
            config.learning_rate = args.lr
        
        agent = PPOAgent(obs_dim, action_dim, config)
        
        print("Training PPO agent...")
        history = train_ppo(
            env=env,
            agent=agent,
            n_episodes=args.episodes,
            max_steps=args.max_steps,
            eval_freq=args.eval_freq,
            verbose=True
        )
    
    # Save agent
    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    agent.save(str(save_path))
    print(f"\nAgent saved to: {save_path}")
    
    # Print final stats
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    stats = agent.get_stats()
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Plot training curves
    if args.plot:
        print("\nGenerating training plots...")
        fig = plot_training_curves(
            episode_rewards=history['episode_rewards'],
            episode_lengths=history.get('episode_lengths'),
            losses=history.get('losses') or history.get('policy_losses'),
            title=f'{args.agent.upper()} Training Progress'
        )
        fig.savefig(save_path.parent / f'{args.agent}_training_curves.png', dpi=150)
        print(f"Plot saved to: {save_path.parent / f'{args.agent}_training_curves.png'}")
        
        import matplotlib.pyplot as plt
        plt.show()
    
    return agent, history


if __name__ == '__main__':
    main()
