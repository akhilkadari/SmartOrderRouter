"""
Tests for the RL trading environment.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import numpy as np

from src.environment.trading_env import TradingEnv, ExecutionEnvConfig


class TestTradingEnv:
    """Tests for the TradingEnv class."""
    
    @pytest.fixture
    def env(self):
        config = ExecutionEnvConfig(
            total_quantity=1000,
            side='buy',
            max_steps=20,
            action_type='discrete',
            n_discrete_actions=11,
        )
        return TradingEnv(config)
    
    def test_env_creation(self, env):
        assert env is not None
        assert env.config.total_quantity == 1000
        assert env.action_space.n == 11
    
    def test_reset(self, env):
        obs, info = env.reset()
        
        assert obs is not None
        assert isinstance(obs, np.ndarray)
        assert len(obs) == env.observation_space.shape[0]
        assert info is not None
        assert info['remaining_quantity'] == 1000
    
    def test_step(self, env):
        env.reset()
        
        # Take action 5 (execute 50% of remaining)
        obs, reward, terminated, truncated, info = env.step(5)
        
        assert obs is not None
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert info['remaining_quantity'] < 1000
    
    def test_episode_completion(self, env):
        env.reset()
        
        done = False
        steps = 0
        
        while not done and steps < 100:
            # Always execute 100%
            action = env.config.n_discrete_actions - 1
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            steps += 1
        
        assert done
        assert info['fill_rate'] == 1.0 or steps >= env.config.max_steps
    
    def test_no_action_accumulates_penalty(self, env):
        env.reset()
        
        rewards = []
        for _ in range(5):
            # Execute 0%
            _, reward, _, _, _ = env.step(0)
            rewards.append(reward)
        
        # Inventory penalty should accumulate
        assert all(r <= 0 for r in rewards)
    
    def test_observation_space_bounds(self, env):
        obs, _ = env.reset()
        
        # Should be within bounds (though we use infinite bounds)
        assert not np.any(np.isnan(obs))
        assert not np.any(np.isinf(obs))
    
    def test_render(self, env):
        env = TradingEnv(
            ExecutionEnvConfig(total_quantity=1000),
            render_mode='ansi'
        )
        env.reset()
        
        # Should not raise
        output = env._render_text()
        assert isinstance(output, str)
        assert 'Remaining' in output


class TestExecutionEnvConfig:
    """Tests for ExecutionEnvConfig."""
    
    def test_default_config(self):
        config = ExecutionEnvConfig()
        
        assert config.total_quantity == 10000
        assert config.side == 'buy'
        assert config.max_steps == 100
        assert config.action_type == 'discrete'
    
    def test_custom_config(self):
        config = ExecutionEnvConfig(
            total_quantity=5000,
            side='sell',
            max_steps=50,
        )
        
        assert config.total_quantity == 5000
        assert config.side == 'sell'
        assert config.max_steps == 50


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
