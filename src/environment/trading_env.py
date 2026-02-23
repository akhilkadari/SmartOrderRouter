"""
Reinforcement Learning Environment for Order Execution

A Gymnasium-compatible environment for training RL agents
to optimize order execution.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple, Any
import random

from src.orderbook.lob import LimitOrderBook
from src.orderbook.order import Order
from src.data.replay import ReplayEngine
from src.costs.impact_model import MarketConditions, AlmgrenChrissModel


@dataclass
class ExecutionEnvConfig:
    """Configuration for the trading environment."""
    
    # Order parameters
    total_quantity: int = 10000
    side: str = 'buy'
    
    # Time parameters
    max_steps: int = 100  # Maximum steps per episode
    time_horizon: float = 3600.0  # Total execution time in seconds
    
    # Action space configuration
    action_type: str = 'discrete'  # 'discrete' or 'continuous'
    n_discrete_actions: int = 11  # For discrete: 0%, 10%, 20%, ..., 100%
    
    # State/observation configuration
    n_book_levels: int = 5  # Number of bid/ask levels to observe
    lookback_window: int = 10  # Number of past observations to include
    
    # Reward parameters
    reward_type: str = 'pnl'  # 'pnl', 'is', 'hybrid'
    impact_penalty: float = 1.0  # Penalty for market impact
    inventory_penalty: float = 0.1  # Penalty for holding inventory
    time_penalty: float = 0.01  # Penalty per time step with remaining inventory
    
    # Market simulation
    use_replay: bool = True  # If True, use historical data. If False, use synthetic.
    volatility: float = 0.02  # For synthetic market
    
    # Normalization
    normalize_obs: bool = True
    price_scale: float = 100.0  # Reference price for normalization
    volume_scale: float = 10000.0  # Reference volume for normalization


class TradingEnv(gym.Env):
    """
    Gymnasium environment for order execution optimization.
    
    State Space:
    - Order book features (bid/ask prices and volumes)
    - Time remaining (fraction of horizon)
    - Inventory remaining (fraction of order)
    - Recent price changes
    - Spread
    - Book imbalance
    - Volatility estimate
    
    Action Space (discrete):
    - 0: Execute 0% of remaining
    - 1: Execute 10% of remaining
    - ...
    - 10: Execute 100% of remaining
    
    Action Space (continuous):
    - [0, 1]: Fraction of remaining quantity to execute
    
    Reward:
    - Negative implementation shortfall
    - Penalty for market impact
    - Penalty for holding inventory over time
    """
    
    metadata = {'render_modes': ['human', 'ansi']}
    
    def __init__(
        self,
        config: Optional[ExecutionEnvConfig] = None,
        replay_engine: Optional[ReplayEngine] = None,
        render_mode: Optional[str] = None
    ):
        super().__init__()
        
        self.config = config or ExecutionEnvConfig()
        self.replay_engine = replay_engine
        self.render_mode = render_mode
        
        # Create order book if not using replay
        if self.replay_engine:
            self.lob = self.replay_engine.lob
        else:
            self.lob = LimitOrderBook()
        
        # Impact model for cost estimation
        self.impact_model = AlmgrenChrissModel()
        
        # Define action space
        if self.config.action_type == 'discrete':
            self.action_space = spaces.Discrete(self.config.n_discrete_actions)
            self._action_fractions = np.linspace(0, 1, self.config.n_discrete_actions)
        else:
            self.action_space = spaces.Box(
                low=0.0, high=1.0, shape=(1,), dtype=np.float32
            )
        
        # Define observation space
        obs_dim = self._calculate_obs_dim()
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        
        # Episode state
        self._reset_episode_state()
    
    def _calculate_obs_dim(self) -> int:
        """Calculate the dimension of the observation space."""
        dim = 0
        
        # Book levels: (bid_price, bid_vol, ask_price, ask_vol) per level
        dim += self.config.n_book_levels * 4
        
        # Mid price, spread, imbalance
        dim += 3
        
        # Time remaining, inventory remaining
        dim += 2
        
        # Recent returns (lookback window)
        dim += self.config.lookback_window
        
        # Volatility estimate
        dim += 1
        
        # Recent trade activity
        dim += 1
        
        return dim
    
    def _reset_episode_state(self):
        """Reset internal episode state."""
        self.current_step = 0
        self.remaining_quantity = self.config.total_quantity
        self.total_executed = 0
        self.total_cost = 0.0
        
        self.execution_prices: list[float] = []
        self.execution_quantities: list[int] = []
        self.execution_times: list[float] = []
        
        self.price_history: list[float] = []
        self.arrival_price: Optional[float] = None
        self.current_price: float = self.config.price_scale
        
        self._step_time = self.config.time_horizon / self.config.max_steps
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None
    ) -> Tuple[np.ndarray, dict]:
        """Reset the environment to initial state."""
        super().reset(seed=seed)
        
        self._reset_episode_state()
        
        if self.replay_engine:
            # Reset replay and advance to starting point
            self.replay_engine.reset()
            if self.replay_engine.message_queue:
                # Run some steps to build up book state
                self.replay_engine.run_n_steps(100)
        else:
            # Generate synthetic initial book state
            self._generate_synthetic_book()
        
        # Record arrival price
        self.current_price = self._get_mid_price()
        self.arrival_price = self.current_price
        self.price_history = [self.current_price] * self.config.lookback_window
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """
        Execute one step in the environment.
        
        Args:
            action: The action to take (execution fraction)
            
        Returns:
            observation, reward, terminated, truncated, info
        """
        self.current_step += 1
        
        # Convert action to execution quantity
        if self.config.action_type == 'discrete':
            exec_fraction = self._action_fractions[action]
        else:
            exec_fraction = float(action[0])
        
        exec_quantity = int(self.remaining_quantity * exec_fraction)
        exec_quantity = max(0, min(exec_quantity, self.remaining_quantity))
        
        # Execute the order
        exec_price, exec_cost = self._execute_order(exec_quantity)
        
        # Update state
        old_remaining = self.remaining_quantity
        self.remaining_quantity -= exec_quantity
        self.total_executed += exec_quantity
        self.total_cost += exec_cost
        
        # Advance market
        self._advance_market()
        
        # Update price history
        new_price = self._get_mid_price()
        self.price_history.append(new_price)
        self.price_history = self.price_history[-self.config.lookback_window:]
        self.current_price = new_price
        
        # Calculate reward
        reward = self._calculate_reward(
            exec_quantity, exec_price, old_remaining
        )
        
        # Check termination
        terminated = self.remaining_quantity <= 0
        truncated = self.current_step >= self.config.max_steps
        
        # Force execute remaining at end
        if truncated and self.remaining_quantity > 0:
            final_price, final_cost = self._execute_order(
                self.remaining_quantity, aggressive=True
            )
            reward += self._calculate_final_penalty(final_price)
            self.total_executed += self.remaining_quantity
            self.remaining_quantity = 0
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, reward, terminated, truncated, info
    
    def _execute_order(
        self,
        quantity: int,
        aggressive: bool = False
    ) -> Tuple[float, float]:
        """
        Execute an order and return (avg_price, cost).
        """
        if quantity <= 0:
            return 0.0, 0.0
        
        if self.replay_engine:
            # Use replay engine to execute
            trades = self.replay_engine.inject_market_order(
                self.config.side, quantity
            )
            if trades:
                total_value = sum(t.price * t.quantity for t in trades)
                total_qty = sum(t.quantity for t in trades)
                avg_price = total_value / total_qty if total_qty > 0 else self.current_price
            else:
                # No fills, use mid price with slippage
                avg_price = self._simulate_execution_price(quantity)
        else:
            # Simulate execution
            avg_price = self._simulate_execution_price(quantity, aggressive)
        
        # Record execution
        self.execution_prices.append(avg_price)
        self.execution_quantities.append(quantity)
        self.execution_times.append(self.current_step * self._step_time)
        
        # Calculate cost vs arrival
        if self.config.side == 'buy':
            cost = (avg_price - self.arrival_price) * quantity
        else:
            cost = (self.arrival_price - avg_price) * quantity
        
        return avg_price, cost
    
    def _simulate_execution_price(
        self,
        quantity: int,
        aggressive: bool = False
    ) -> float:
        """Simulate execution price with market impact."""
        mid_price = self._get_mid_price()
        spread = self.lob.spread or 0.02
        
        # Base price (crossing the spread)
        if self.config.side == 'buy':
            base_price = mid_price + spread / 2
        else:
            base_price = mid_price - spread / 2
        
        # Market impact
        market_conditions = MarketConditions(
            volatility=self.config.volatility,
            avg_daily_volume=self.config.volume_scale * 10,
            spread=spread,
            price=mid_price
        )
        
        impact = self.impact_model.estimate_impact(
            quantity, market_conditions, 
            execution_time=1/self.config.max_steps
        )
        
        # Apply impact
        if self.config.side == 'buy':
            exec_price = base_price * (1 + impact)
        else:
            exec_price = base_price * (1 - impact)
        
        # Add noise
        noise = np.random.normal(0, spread * 0.1)
        exec_price += noise
        
        return exec_price
    
    def _advance_market(self):
        """Advance the market simulation by one step."""
        if self.replay_engine:
            # Advance replay
            steps_per_action = max(1, len(self.replay_engine.message_queue) // 
                                   (self.config.max_steps - self.current_step + 1))
            self.replay_engine.run_n_steps(steps_per_action)
        else:
            # Synthetic market: random walk
            mid_price = self._get_mid_price()
            
            # Random price change
            price_change = np.random.normal(0, mid_price * self.config.volatility)
            new_mid = mid_price + price_change
            
            # Update synthetic book
            self._update_synthetic_book(new_mid)
    
    def _calculate_reward(
        self,
        exec_quantity: int,
        exec_price: float,
        old_remaining: int
    ) -> float:
        """Calculate reward for this step."""
        reward = 0.0
        
        if exec_quantity > 0 and exec_price > 0:
            # Price improvement/worsening vs arrival
            if self.config.side == 'buy':
                price_diff = self.arrival_price - exec_price
            else:
                price_diff = exec_price - self.arrival_price
            
            # Scale by quantity (larger trades matter more)
            reward += price_diff * exec_quantity / self.config.price_scale
        
        # Inventory holding penalty (risk of price moving against us)
        remaining_fraction = self.remaining_quantity / self.config.total_quantity
        reward -= self.config.inventory_penalty * remaining_fraction
        
        # Time penalty (urgency to complete)
        time_fraction = self.current_step / self.config.max_steps
        if self.remaining_quantity > 0:
            reward -= self.config.time_penalty * time_fraction
        
        return reward
    
    def _calculate_final_penalty(self, final_price: float) -> float:
        """Penalty for forced execution at end."""
        if self.remaining_quantity <= 0:
            return 0.0
        
        # Assume worse execution for forced trades
        if self.config.side == 'buy':
            slippage = (final_price - self.arrival_price) / self.arrival_price
        else:
            slippage = (self.arrival_price - final_price) / self.arrival_price
        
        penalty = slippage * self.remaining_quantity / self.config.price_scale
        return -abs(penalty) * 2  # Double penalty for forced execution
    
    def _get_observation(self) -> np.ndarray:
        """Construct the observation vector."""
        obs = []
        
        # Book levels
        bid_depth = self.lob.get_depth('buy', self.config.n_book_levels)
        ask_depth = self.lob.get_depth('sell', self.config.n_book_levels)
        
        mid_price = self._get_mid_price()
        
        for i in range(self.config.n_book_levels):
            if i < len(bid_depth):
                bid_price, bid_vol = bid_depth[i]
                obs.append(self._normalize_price(bid_price))
                obs.append(self._normalize_volume(bid_vol))
            else:
                obs.extend([0.0, 0.0])
            
            if i < len(ask_depth):
                ask_price, ask_vol = ask_depth[i]
                obs.append(self._normalize_price(ask_price))
                obs.append(self._normalize_volume(ask_vol))
            else:
                obs.extend([0.0, 0.0])
        
        # Mid price, spread, imbalance
        obs.append(self._normalize_price(mid_price))
        obs.append(self._normalize_spread(self.lob.spread or 0.0))
        obs.append(self.lob.get_book_imbalance(self.config.n_book_levels))
        
        # Time remaining (0 to 1)
        time_remaining = 1.0 - (self.current_step / self.config.max_steps)
        obs.append(time_remaining)
        
        # Inventory remaining (0 to 1)
        inv_remaining = self.remaining_quantity / self.config.total_quantity
        obs.append(inv_remaining)
        
        # Recent returns
        for i in range(1, len(self.price_history)):
            if self.price_history[i-1] > 0:
                ret = (self.price_history[i] - self.price_history[i-1]) / self.price_history[i-1]
            else:
                ret = 0.0
            obs.append(ret * 100)  # Scale returns
        
        # Pad if not enough history
        while len(obs) < self._calculate_obs_dim() - 2:
            obs.append(0.0)
        
        # Volatility estimate (std of recent returns)
        if len(self.price_history) > 1:
            returns = np.diff(self.price_history) / self.price_history[:-1]
            vol = np.std(returns) if len(returns) > 0 else 0.0
        else:
            vol = self.config.volatility
        obs.append(vol * 100)
        
        # Recent trade activity (trades in last step)
        obs.append(len(self.execution_prices) / max(1, self.current_step))
        
        return np.array(obs, dtype=np.float32)
    
    def _get_info(self) -> dict:
        """Get info dict for the current state."""
        execution_vwap = 0.0
        if self.execution_quantities:
            total_value = sum(p * q for p, q in zip(
                self.execution_prices, self.execution_quantities
            ))
            total_qty = sum(self.execution_quantities)
            execution_vwap = total_value / total_qty if total_qty > 0 else 0.0
        
        return {
            'step': self.current_step,
            'remaining_quantity': self.remaining_quantity,
            'total_executed': self.total_executed,
            'total_cost': self.total_cost,
            'arrival_price': self.arrival_price,
            'current_price': self.current_price,
            'execution_vwap': execution_vwap,
            'num_fills': len(self.execution_prices),
            'fill_rate': self.total_executed / self.config.total_quantity,
        }
    
    def _get_mid_price(self) -> float:
        """Get current mid price."""
        if self.lob.mid_price is not None:
            return self.lob.mid_price
        return self.current_price or self.config.price_scale
    
    def _normalize_price(self, price: float) -> float:
        """Normalize price relative to reference."""
        if not self.config.normalize_obs:
            return price
        ref = self.arrival_price or self.config.price_scale
        return (price - ref) / ref * 100 if ref > 0 else 0.0
    
    def _normalize_volume(self, volume: float) -> float:
        """Normalize volume relative to order size."""
        if not self.config.normalize_obs:
            return volume
        return volume / self.config.total_quantity
    
    def _normalize_spread(self, spread: float) -> float:
        """Normalize spread relative to mid price."""
        mid = self._get_mid_price()
        if mid > 0:
            return spread / mid * 10000  # In basis points
        return 0.0
    
    def _generate_synthetic_book(self):
        """Generate a synthetic order book for testing."""
        self.lob.clear()
        
        mid_price = self.config.price_scale
        tick_size = 0.01
        
        # Generate multiple levels
        for level in range(1, 11):
            bid_price = mid_price - level * tick_size
            ask_price = mid_price + level * tick_size
            
            # Volume decreases with distance from mid
            base_volume = int(self.config.volume_scale * np.exp(-level * 0.3))
            bid_volume = base_volume + random.randint(-100, 100)
            ask_volume = base_volume + random.randint(-100, 100)
            
            # Add bid order
            bid_order = Order.create_limit_order(
                side='buy',
                price=bid_price,
                quantity=max(100, bid_volume),
                timestamp=0.0
            )
            self.lob.add_order(bid_order)
            
            # Add ask order
            ask_order = Order.create_limit_order(
                side='sell',
                price=ask_price,
                quantity=max(100, ask_volume),
                timestamp=0.0
            )
            self.lob.add_order(ask_order)
    
    def _update_synthetic_book(self, new_mid: float):
        """Update synthetic book around new mid price."""
        self.lob.clear()
        
        tick_size = 0.01
        
        for level in range(1, 11):
            bid_price = new_mid - level * tick_size
            ask_price = new_mid + level * tick_size
            
            base_volume = int(self.config.volume_scale * np.exp(-level * 0.3))
            bid_volume = base_volume + random.randint(-100, 100)
            ask_volume = base_volume + random.randint(-100, 100)
            
            bid_order = Order.create_limit_order(
                side='buy',
                price=round(bid_price, 2),
                quantity=max(100, bid_volume),
                timestamp=self.current_step
            )
            self.lob.add_order(bid_order)
            
            ask_order = Order.create_limit_order(
                side='sell',
                price=round(ask_price, 2),
                quantity=max(100, ask_volume),
                timestamp=self.current_step
            )
            self.lob.add_order(ask_order)
    
    def render(self):
        """Render the environment."""
        if self.render_mode == 'human':
            print(self._render_text())
        elif self.render_mode == 'ansi':
            return self._render_text()
    
    def _render_text(self) -> str:
        """Generate text representation of current state."""
        info = self._get_info()
        
        return f"""
Step: {info['step']}/{self.config.max_steps}
Remaining: {info['remaining_quantity']:,} / {self.config.total_quantity:,} ({1 - info['fill_rate']:.1%})
Executed: {info['total_executed']:,}
Arrival Price: ${info['arrival_price']:.4f}
Current Price: ${info['current_price']:.4f}
Execution VWAP: ${info['execution_vwap']:.4f}
Book: Bid ${self.lob.best_bid:.2f} | Ask ${self.lob.best_ask:.2f} | Spread ${(self.lob.spread or 0)*10000:.1f}bps
"""
