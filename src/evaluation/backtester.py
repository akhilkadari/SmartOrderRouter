"""
Backtesting Framework for Order Execution Strategies

Run strategies on historical data and collect performance metrics.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Callable
from datetime import datetime
import time

from src.orderbook.lob import LimitOrderBook
from src.data.replay import ReplayEngine
from src.data.loader import LOBSTERLoader, SyntheticDataGenerator
from src.strategies.base import ExecutionStrategy, ExecutionResult
from src.strategies.twap import TWAPStrategy
from src.strategies.vwap import VWAPStrategy
from src.evaluation.metrics import ExecutionMetrics


@dataclass
class BacktestConfig:
    """Configuration for backtesting."""
    
    # Order parameters
    order_sizes: List[int] = field(default_factory=lambda: [1000, 5000, 10000])
    side: str = 'buy'
    
    # Execution parameters
    execution_window_seconds: float = 3600.0  # 1 hour default
    start_time_offset: float = 0.0  # Offset from market open
    
    # Strategies to test
    strategy_names: List[str] = field(default_factory=lambda: ['TWAP', 'VWAP'])
    
    # Simulation parameters
    n_simulations: int = 10  # Run multiple times with different starting points
    random_seed: Optional[int] = None
    
    # Output
    save_results: bool = True
    results_path: str = 'results/'


@dataclass
class BacktestResult:
    """Results from a single backtest run."""
    
    strategy_name: str
    order_size: int
    side: str
    
    # Execution details
    execution_prices: List[float] = field(default_factory=list)
    execution_quantities: List[int] = field(default_factory=list)
    execution_times: List[float] = field(default_factory=list)
    
    # Benchmark prices
    arrival_price: float = 0.0
    market_vwap: float = 0.0
    market_twap: float = 0.0
    closing_price: float = 0.0
    
    # Computed metrics
    metrics: Optional[ExecutionMetrics] = None
    
    # Metadata
    start_time: float = 0.0
    end_time: float = 0.0
    simulation_id: int = 0
    
    def compute_metrics(self, market_volume: int = 0):
        """Compute execution metrics from raw data."""
        self.metrics = ExecutionMetrics.from_execution(
            side=self.side,
            total_quantity=self.order_size,
            execution_prices=self.execution_prices,
            execution_quantities=self.execution_quantities,
            execution_times=self.execution_times,
            arrival_price=self.arrival_price,
            market_vwap=self.market_vwap,
            market_twap=self.market_twap,
            market_volume=market_volume,
            closing_price=self.closing_price,
        )
        return self.metrics


class StrategyBacktester:
    """
    Backtest execution strategies on historical or synthetic data.
    """
    
    def __init__(self, config: Optional[BacktestConfig] = None):
        self.config = config or BacktestConfig()
        self.results: List[BacktestResult] = []
        
        if self.config.random_seed is not None:
            np.random.seed(self.config.random_seed)
    
    def create_strategy(self, name: str) -> ExecutionStrategy:
        """Create a strategy instance by name."""
        if name.upper() == 'TWAP':
            return TWAPStrategy(n_slices=20)
        elif name.upper() == 'VWAP':
            return VWAPStrategy()
        else:
            raise ValueError(f"Unknown strategy: {name}")
    
    def run_backtest(
        self,
        replay_engine: ReplayEngine,
        strategy: ExecutionStrategy,
        order_size: int,
        side: str,
        start_time: float,
        end_time: float,
    ) -> BacktestResult:
        """
        Run a single backtest with a strategy.
        
        Args:
            replay_engine: Engine with loaded data
            strategy: Execution strategy to test
            order_size: Total order size
            side: 'buy' or 'sell'
            start_time: Start of execution window (seconds from midnight)
            end_time: End of execution window
            
        Returns:
            BacktestResult with execution details
        """
        result = BacktestResult(
            strategy_name=strategy.name,
            order_size=order_size,
            side=side,
            start_time=start_time,
            end_time=end_time,
        )
        
        # Get arrival price
        result.arrival_price = replay_engine.lob.mid_price or 100.0
        
        # Generate execution schedule
        schedule = strategy.generate_schedule(
            total_quantity=order_size,
            side=side,
            start_time=start_time,
            end_time=end_time,
            current_price=result.arrival_price,
        )
        
        # Track market prices for VWAP/TWAP calculation
        market_prices = []
        market_volumes = []
        
        # Execute each order in the schedule
        for order in schedule:
            # Advance replay to order time
            replay_engine.run_until(order.timestamp)
            
            # Record market state
            mid_price = replay_engine.lob.mid_price
            if mid_price:
                market_prices.append(mid_price)
                # Estimate volume from book depth
                market_volumes.append(
                    replay_engine.lob.get_total_depth('buy') +
                    replay_engine.lob.get_total_depth('sell')
                )
            
            # Execute the order
            trades = replay_engine.inject_order(order)
            
            if trades:
                for trade in trades:
                    result.execution_prices.append(trade.price)
                    result.execution_quantities.append(trade.quantity)
                    result.execution_times.append(order.timestamp)
            else:
                # Simulate fill at current mid price with slippage
                exec_price = self._simulate_fill_price(
                    replay_engine.lob, order.quantity, side
                )
                result.execution_prices.append(exec_price)
                result.execution_quantities.append(order.quantity)
                result.execution_times.append(order.timestamp)
        
        # Calculate market benchmarks
        if market_prices and market_volumes:
            total_value = sum(p * v for p, v in zip(market_prices, market_volumes))
            total_vol = sum(market_volumes)
            result.market_vwap = total_value / total_vol if total_vol > 0 else result.arrival_price
            result.market_twap = np.mean(market_prices)
        else:
            result.market_vwap = result.arrival_price
            result.market_twap = result.arrival_price
        
        # Get closing price
        result.closing_price = replay_engine.lob.mid_price or result.arrival_price
        
        # Compute metrics
        result.compute_metrics(market_volume=sum(market_volumes) if market_volumes else 0)
        
        return result
    
    def _simulate_fill_price(
        self,
        lob: LimitOrderBook,
        quantity: int,
        side: str
    ) -> float:
        """Simulate fill price by walking the book."""
        mid = lob.mid_price or 100.0
        spread = lob.spread or 0.02
        
        # Start at the crossing price
        if side == 'buy':
            base_price = mid + spread / 2
            depth = lob.get_depth('sell', 10)
        else:
            base_price = mid - spread / 2
            depth = lob.get_depth('buy', 10)
        
        # Walk the book
        remaining = quantity
        total_cost = 0.0
        
        for price, vol in depth:
            fill = min(remaining, vol)
            total_cost += price * fill
            remaining -= fill
            if remaining <= 0:
                break
        
        # If book doesn't have enough depth, add slippage
        if remaining > 0:
            slippage = 0.001 * (remaining / quantity)  # 10 bps per remaining fraction
            if side == 'buy':
                total_cost += remaining * base_price * (1 + slippage)
            else:
                total_cost += remaining * base_price * (1 - slippage)
        
        return total_cost / quantity if quantity > 0 else base_price
    
    def run_full_backtest(
        self,
        data_loader: Optional[LOBSTERLoader] = None,
        use_synthetic: bool = True,
    ) -> pd.DataFrame:
        """
        Run full backtest across all strategies and order sizes.
        
        Returns DataFrame with results.
        """
        all_results = []
        
        for sim_id in range(self.config.n_simulations):
            print(f"Running simulation {sim_id + 1}/{self.config.n_simulations}")
            
            # Create fresh replay engine for each simulation
            lob = LimitOrderBook()
            replay_engine = ReplayEngine(lob)
            
            if use_synthetic:
                # Generate synthetic data
                generator = SyntheticDataGenerator(
                    initial_mid_price=100.0,
                    volatility=0.0002,
                    seed=self.config.random_seed + sim_id if self.config.random_seed else None
                )
                messages = generator.generate_messages(n_messages=50000)
                
                # Convert to expected format
                messages['side'] = messages['direction'].map({1: 'buy', -1: 'sell'})
                messages['price'] = messages['price'] / 10000
                messages['timestamp_raw'] = messages['timestamp']
                
                replay_engine.load_messages(messages)
            else:
                # Use real data
                if data_loader:
                    messages = data_loader.load_messages()
                    replay_engine.load_messages(messages)
                else:
                    raise ValueError("Must provide data_loader if not using synthetic data")
            
            # Warm up the book
            replay_engine.run_n_steps(1000)
            
            # Calculate execution window
            current_time = replay_engine.current_time
            start_time = current_time + self.config.start_time_offset
            end_time = start_time + self.config.execution_window_seconds
            
            for strategy_name in self.config.strategy_names:
                strategy = self.create_strategy(strategy_name)
                
                for order_size in self.config.order_sizes:
                    # Reset LOB state (or could use fresh replay)
                    result = self.run_backtest(
                        replay_engine=replay_engine,
                        strategy=strategy,
                        order_size=order_size,
                        side=self.config.side,
                        start_time=start_time,
                        end_time=end_time,
                    )
                    result.simulation_id = sim_id
                    self.results.append(result)
                    all_results.append(result)
        
        return self._results_to_dataframe(all_results)
    
    def _results_to_dataframe(self, results: List[BacktestResult]) -> pd.DataFrame:
        """Convert results to DataFrame."""
        rows = []
        for r in results:
            if r.metrics:
                rows.append({
                    'strategy': r.strategy_name,
                    'order_size': r.order_size,
                    'side': r.side,
                    'simulation_id': r.simulation_id,
                    'arrival_price': r.arrival_price,
                    'execution_vwap': r.metrics.execution_vwap,
                    'market_vwap': r.metrics.market_vwap,
                    'implementation_shortfall_bps': r.metrics.implementation_shortfall_bps,
                    'vwap_slippage_bps': r.metrics.vwap_slippage_bps,
                    'fill_rate': r.metrics.fill_rate,
                    'num_fills': r.metrics.num_fills,
                    'participation_rate': r.metrics.participation_rate,
                })
        
        return pd.DataFrame(rows)
    
    def get_summary_statistics(self) -> pd.DataFrame:
        """Get summary statistics grouped by strategy and order size."""
        df = self._results_to_dataframe(self.results)
        
        summary = df.groupby(['strategy', 'order_size']).agg({
            'implementation_shortfall_bps': ['mean', 'std', 'min', 'max'],
            'vwap_slippage_bps': ['mean', 'std'],
            'fill_rate': ['mean'],
            'num_fills': ['mean'],
        }).round(4)
        
        return summary
    
    def compare_strategies(self) -> pd.DataFrame:
        """Compare strategies across all order sizes."""
        df = self._results_to_dataframe(self.results)
        
        comparison = df.groupby('strategy').agg({
            'implementation_shortfall_bps': ['mean', 'std'],
            'vwap_slippage_bps': ['mean', 'std'],
            'fill_rate': ['mean'],
        }).round(4)
        
        # Add ranking
        comparison['rank'] = comparison[('implementation_shortfall_bps', 'mean')].rank()
        
        return comparison


def run_quick_backtest(
    n_simulations: int = 5,
    order_sizes: List[int] = None,
) -> pd.DataFrame:
    """
    Quick backtest with default settings.
    
    Returns summary DataFrame.
    """
    if order_sizes is None:
        order_sizes = [1000, 5000, 10000]
    
    config = BacktestConfig(
        order_sizes=order_sizes,
        n_simulations=n_simulations,
        strategy_names=['TWAP', 'VWAP'],
    )
    
    backtester = StrategyBacktester(config)
    results_df = backtester.run_full_backtest(use_synthetic=True)
    
    print("\n" + "="*60)
    print("BACKTEST RESULTS SUMMARY")
    print("="*60)
    print(backtester.get_summary_statistics())
    print("\n" + "="*60)
    print("STRATEGY COMPARISON")
    print("="*60)
    print(backtester.compare_strategies())
    
    return results_df
