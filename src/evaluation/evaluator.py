"""
Evaluator for comparing RL agents against baseline strategies.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
import torch

from src.environment.trading_env import TradingEnv, ExecutionEnvConfig
from src.agents.dqn import DQNAgent
from src.agents.ppo import PPOAgent
from src.strategies.twap import TWAPStrategy
from src.strategies.vwap import VWAPStrategy
from src.evaluation.metrics import ExecutionMetrics, StrategyComparison


@dataclass
class EvaluationConfig:
    """Configuration for evaluation."""
    
    n_episodes: int = 100
    max_steps: int = 100
    seeds: List[int] = field(default_factory=lambda: [42, 123, 456, 789, 1000])
    
    # Environment config
    env_config: Optional[ExecutionEnvConfig] = None
    
    # Baselines to compare against
    include_twap: bool = True
    include_vwap: bool = True
    include_random: bool = True
    
    # Output
    verbose: bool = True


class StrategyEvaluator:
    """
    Evaluate and compare RL agents against baseline strategies.
    """
    
    def __init__(self, config: Optional[EvaluationConfig] = None):
        self.config = config or EvaluationConfig()
        self.results: Dict[str, List[Dict]] = {}
    
    def evaluate_agent(
        self,
        agent,
        env: TradingEnv,
        agent_name: str,
        n_episodes: Optional[int] = None,
    ) -> List[Dict]:
        """
        Evaluate an RL agent.
        
        Returns list of episode results.
        """
        n_episodes = n_episodes or self.config.n_episodes
        results = []
        
        for episode in range(n_episodes):
            state, _ = env.reset()
            episode_reward = 0
            done = False
            step = 0
            
            while not done and step < self.config.max_steps:
                # Agent selects action (no exploration during eval)
                if isinstance(agent, DQNAgent):
                    action = agent.select_action(state, explore=False)
                elif isinstance(agent, PPOAgent):
                    action, _, _ = agent.select_action(state, explore=False)
                else:
                    action = agent.select_action(state, explore=False)
                
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                episode_reward += reward
                state = next_state
                step += 1
            
            # Get final info
            results.append({
                'episode': episode,
                'reward': episode_reward,
                'steps': step,
                **info
            })
        
        self.results[agent_name] = results
        return results
    
    def evaluate_twap_baseline(
        self,
        env: TradingEnv,
        n_episodes: Optional[int] = None,
    ) -> List[Dict]:
        """
        Evaluate TWAP baseline in the RL environment.
        
        TWAP executes equal portions at each time step.
        """
        n_episodes = n_episodes or self.config.n_episodes
        results = []
        
        for episode in range(n_episodes):
            state, _ = env.reset()
            episode_reward = 0
            done = False
            step = 0
            
            total_steps = env.config.max_steps
            remaining_steps = total_steps
            
            while not done and step < self.config.max_steps:
                # TWAP: execute proportional to remaining time
                # If 10 steps left and 10 slices, execute 1/10 of remaining each step
                if remaining_steps > 0:
                    exec_fraction = 1.0 / remaining_steps
                else:
                    exec_fraction = 1.0
                
                # Convert to discrete action
                action = int(exec_fraction * (env.config.n_discrete_actions - 1))
                action = min(action, env.config.n_discrete_actions - 1)
                
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                episode_reward += reward
                state = next_state
                step += 1
                remaining_steps -= 1
            
            results.append({
                'episode': episode,
                'reward': episode_reward,
                'steps': step,
                **info
            })
        
        self.results['TWAP'] = results
        return results
    
    def evaluate_vwap_baseline(
        self,
        env: TradingEnv,
        n_episodes: Optional[int] = None,
    ) -> List[Dict]:
        """
        Evaluate VWAP baseline.
        
        VWAP adjusts execution based on expected volume pattern.
        Uses typical U-shaped intraday volume profile.
        """
        n_episodes = n_episodes or self.config.n_episodes
        results = []
        
        # Simplified U-shaped volume profile
        volume_profile = VWAPStrategy.DEFAULT_VOLUME_PROFILE
        
        for episode in range(n_episodes):
            state, _ = env.reset()
            episode_reward = 0
            done = False
            step = 0
            
            total_steps = env.config.max_steps
            
            while not done and step < self.config.max_steps:
                # Map current step to volume profile
                profile_idx = int(step / total_steps * len(volume_profile))
                profile_idx = min(profile_idx, len(volume_profile) - 1)
                
                # Execute based on volume fraction
                exec_fraction = volume_profile[profile_idx] * 2  # Scale up
                exec_fraction = min(1.0, exec_fraction)
                
                # Convert to discrete action
                action = int(exec_fraction * (env.config.n_discrete_actions - 1))
                action = min(action, env.config.n_discrete_actions - 1)
                
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                episode_reward += reward
                state = next_state
                step += 1
            
            results.append({
                'episode': episode,
                'reward': episode_reward,
                'steps': step,
                **info
            })
        
        self.results['VWAP'] = results
        return results
    
    def evaluate_random_baseline(
        self,
        env: TradingEnv,
        n_episodes: Optional[int] = None,
    ) -> List[Dict]:
        """Evaluate random action baseline."""
        n_episodes = n_episodes or self.config.n_episodes
        results = []
        
        for episode in range(n_episodes):
            state, _ = env.reset()
            episode_reward = 0
            done = False
            step = 0
            
            while not done and step < self.config.max_steps:
                action = env.action_space.sample()
                
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                episode_reward += reward
                state = next_state
                step += 1
            
            results.append({
                'episode': episode,
                'reward': episode_reward,
                'steps': step,
                **info
            })
        
        self.results['Random'] = results
        return results
    
    def run_full_evaluation(
        self,
        agent,
        agent_name: str = 'RL Agent',
        env: Optional[TradingEnv] = None,
    ) -> pd.DataFrame:
        """
        Run full evaluation including all baselines.
        
        Returns DataFrame comparing all strategies.
        """
        if env is None:
            env_config = self.config.env_config or ExecutionEnvConfig()
            env = TradingEnv(env_config)
        
        # Evaluate agent
        if self.config.verbose:
            print(f"Evaluating {agent_name}...")
        self.evaluate_agent(agent, env, agent_name)
        
        # Evaluate baselines
        if self.config.include_twap:
            if self.config.verbose:
                print("Evaluating TWAP baseline...")
            self.evaluate_twap_baseline(env)
        
        if self.config.include_vwap:
            if self.config.verbose:
                print("Evaluating VWAP baseline...")
            self.evaluate_vwap_baseline(env)
        
        if self.config.include_random:
            if self.config.verbose:
                print("Evaluating Random baseline...")
            self.evaluate_random_baseline(env)
        
        return self.get_comparison_dataframe()
    
    def get_comparison_dataframe(self) -> pd.DataFrame:
        """Create DataFrame comparing all strategies."""
        rows = []
        
        for strategy_name, results in self.results.items():
            rewards = [r['reward'] for r in results]
            fill_rates = [r.get('fill_rate', 1.0) for r in results]
            costs = [r.get('total_cost', 0) for r in results]
            
            rows.append({
                'strategy': strategy_name,
                'mean_reward': np.mean(rewards),
                'std_reward': np.std(rewards),
                'min_reward': np.min(rewards),
                'max_reward': np.max(rewards),
                'mean_fill_rate': np.mean(fill_rates),
                'mean_cost': np.mean(costs),
                'n_episodes': len(results),
            })
        
        df = pd.DataFrame(rows)
        df = df.sort_values('mean_reward', ascending=False)
        df['rank'] = range(1, len(df) + 1)
        
        return df
    
    def get_detailed_stats(self) -> Dict[str, Dict]:
        """Get detailed statistics for each strategy."""
        stats = {}
        
        for strategy_name, results in self.results.items():
            rewards = [r['reward'] for r in results]
            
            stats[strategy_name] = {
                'mean': np.mean(rewards),
                'std': np.std(rewards),
                'median': np.median(rewards),
                'min': np.min(rewards),
                'max': np.max(rewards),
                'percentile_25': np.percentile(rewards, 25),
                'percentile_75': np.percentile(rewards, 75),
                'n_episodes': len(results),
            }
        
        return stats
    
    def print_summary(self):
        """Print evaluation summary."""
        df = self.get_comparison_dataframe()
        
        print("\n" + "="*70)
        print("EVALUATION SUMMARY")
        print("="*70)
        print(df.to_string(index=False))
        print("="*70)
        
        # Best strategy
        best = df.iloc[0]
        print(f"\nBest Strategy: {best['strategy']}")
        print(f"  Mean Reward: {best['mean_reward']:.4f}")
        print(f"  Std Reward:  {best['std_reward']:.4f}")
        
        # Improvement over baselines
        if 'TWAP' in self.results:
            twap_reward = df[df['strategy'] == 'TWAP']['mean_reward'].values[0]
            improvement = (best['mean_reward'] - twap_reward) / abs(twap_reward) * 100
            print(f"  Improvement over TWAP: {improvement:+.2f}%")


def evaluate_trained_agent(
    agent_path: str,
    agent_type: str = 'dqn',
    n_episodes: int = 100,
) -> pd.DataFrame:
    """
    Convenience function to evaluate a trained agent.
    
    Args:
        agent_path: Path to saved agent
        agent_type: 'dqn' or 'ppo'
        n_episodes: Number of evaluation episodes
        
    Returns:
        Comparison DataFrame
    """
    # Create environment
    env_config = ExecutionEnvConfig()
    env = TradingEnv(env_config)
    
    # Load agent
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    if agent_type.lower() == 'dqn':
        agent = DQNAgent(obs_dim, action_dim)
    else:
        agent = PPOAgent(obs_dim, action_dim)
    
    agent.load(agent_path)
    
    # Evaluate
    config = EvaluationConfig(n_episodes=n_episodes)
    evaluator = StrategyEvaluator(config)
    results = evaluator.run_full_evaluation(agent, agent_type.upper(), env)
    
    evaluator.print_summary()
    
    return results
