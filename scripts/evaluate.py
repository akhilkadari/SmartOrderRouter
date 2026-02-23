#!/usr/bin/env python3
"""
Evaluation script for Smart Order Router.

Compares trained RL agents against TWAP/VWAP baselines.

Usage:
    python scripts/evaluate.py --agent-path models/agent.pt --agent-type dqn
    python scripts/evaluate.py --baselines-only
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from src.environment.trading_env import TradingEnv, ExecutionEnvConfig
from src.agents.dqn import DQNAgent, DQNConfig
from src.agents.ppo import PPOAgent, PPOConfig
from src.evaluation.evaluator import StrategyEvaluator, EvaluationConfig
from src.visualization.visualizer import plot_strategy_comparison


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate order execution strategies')
    
    # Agent loading
    parser.add_argument('--agent-path', type=str, default=None,
                       help='Path to trained agent')
    parser.add_argument('--agent-type', type=str, default='dqn', choices=['dqn', 'ppo'],
                       help='Agent type')
    
    # Evaluation parameters
    parser.add_argument('--episodes', type=int, default=100,
                       help='Number of evaluation episodes')
    parser.add_argument('--max-steps', type=int, default=100,
                       help='Maximum steps per episode')
    
    # Environment
    parser.add_argument('--order-size', type=int, default=10000,
                       help='Order size for evaluation')
    parser.add_argument('--side', type=str, default='buy', choices=['buy', 'sell'],
                       help='Order side')
    
    # Baselines
    parser.add_argument('--baselines-only', action='store_true',
                       help='Only evaluate baselines (no RL agent)')
    parser.add_argument('--no-twap', action='store_true',
                       help='Skip TWAP baseline')
    parser.add_argument('--no-vwap', action='store_true',
                       help='Skip VWAP baseline')
    parser.add_argument('--no-random', action='store_true',
                       help='Skip random baseline')
    
    # Output
    parser.add_argument('--save-results', type=str, default=None,
                       help='Path to save results CSV')
    parser.add_argument('--plot', action='store_true',
                       help='Show comparison plots')
    
    # Reproducibility
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    np.random.seed(args.seed)
    
    print("="*60)
    print("Smart Order Router - Evaluation")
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
    
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    print(f"Order Size: {args.order_size}")
    print(f"Side: {args.side}")
    print(f"Episodes: {args.episodes}")
    print("="*60)
    
    # Create evaluator
    eval_config = EvaluationConfig(
        n_episodes=args.episodes,
        max_steps=args.max_steps,
        include_twap=not args.no_twap,
        include_vwap=not args.no_vwap,
        include_random=not args.no_random,
        verbose=True,
    )
    evaluator = StrategyEvaluator(eval_config)
    
    # Load and evaluate RL agent if provided
    if not args.baselines_only and args.agent_path:
        print(f"\nLoading agent from: {args.agent_path}")
        
        if args.agent_type == 'dqn':
            agent = DQNAgent(obs_dim, action_dim, DQNConfig())
        else:
            agent = PPOAgent(obs_dim, action_dim, PPOConfig())
        
        agent.load(args.agent_path)
        
        results_df = evaluator.run_full_evaluation(
            agent=agent,
            agent_name=f'RL ({args.agent_type.upper()})',
            env=env
        )
    else:
        # Only evaluate baselines
        print("\nEvaluating baselines only...")
        
        if not args.no_twap:
            evaluator.evaluate_twap_baseline(env)
        if not args.no_vwap:
            evaluator.evaluate_vwap_baseline(env)
        if not args.no_random:
            evaluator.evaluate_random_baseline(env)
        
        results_df = evaluator.get_comparison_dataframe()
    
    # Print summary
    evaluator.print_summary()
    
    # Save results
    if args.save_results:
        results_df.to_csv(args.save_results, index=False)
        print(f"\nResults saved to: {args.save_results}")
    
    # Plot comparison
    if args.plot and len(results_df) > 0:
        print("\nGenerating comparison plots...")
        fig = plot_strategy_comparison(
            results_df,
            metric='mean_reward',
            title='Strategy Performance Comparison'
        )
        
        if args.save_results:
            plot_path = Path(args.save_results).with_suffix('.png')
            fig.savefig(plot_path, dpi=150, bbox_inches='tight')
            print(f"Plot saved to: {plot_path}")
        
        import matplotlib.pyplot as plt
        plt.show()
    
    return results_df


if __name__ == '__main__':
    main()
