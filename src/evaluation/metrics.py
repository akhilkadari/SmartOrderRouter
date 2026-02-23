"""
Execution Quality Metrics

Standard metrics used in Transaction Cost Analysis (TCA) to evaluate
the quality of order execution.
"""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class ExecutionMetrics:
    """
    Comprehensive execution quality metrics.
    
    All costs are expressed from the perspective of the executor:
    - Positive values = costs (bad)
    - Negative values = savings (good)
    """
    
    # Basic execution info
    side: str = 'buy'
    total_quantity: int = 0
    filled_quantity: int = 0
    
    # Price benchmarks
    arrival_price: float = 0.0
    decision_price: float = 0.0
    closing_price: float = 0.0
    market_vwap: float = 0.0
    market_twap: float = 0.0
    
    # Execution prices
    execution_vwap: float = 0.0
    execution_twap: float = 0.0
    first_fill_price: float = 0.0
    last_fill_price: float = 0.0
    worst_fill_price: float = 0.0
    best_fill_price: float = 0.0
    
    # Timing
    start_time: float = 0.0
    end_time: float = 0.0
    duration_seconds: float = 0.0
    
    # Volume analysis
    total_market_volume: int = 0
    participation_rate: float = 0.0
    
    # Computed metrics (in basis points)
    implementation_shortfall_bps: float = 0.0
    vwap_slippage_bps: float = 0.0
    twap_slippage_bps: float = 0.0
    arrival_slippage_bps: float = 0.0
    reversion_bps: float = 0.0
    
    # Cost breakdown
    timing_cost_bps: float = 0.0
    impact_cost_bps: float = 0.0
    spread_cost_bps: float = 0.0
    fee_cost_bps: float = 0.0
    total_cost_bps: float = 0.0
    
    # Fill quality
    fill_rate: float = 0.0
    num_fills: int = 0
    avg_fill_size: float = 0.0
    price_dispersion: float = 0.0
    
    @classmethod
    def from_execution(
        cls,
        side: str,
        total_quantity: int,
        execution_prices: list[float],
        execution_quantities: list[int],
        execution_times: list[float],
        arrival_price: float,
        market_vwap: float,
        market_twap: float,
        market_volume: int,
        closing_price: Optional[float] = None,
        decision_price: Optional[float] = None,
    ) -> 'ExecutionMetrics':
        """Create metrics from raw execution data."""
        
        metrics = cls()
        metrics.side = side
        metrics.total_quantity = total_quantity
        metrics.filled_quantity = sum(execution_quantities)
        metrics.arrival_price = arrival_price
        metrics.decision_price = decision_price or arrival_price
        metrics.closing_price = closing_price or arrival_price
        metrics.market_vwap = market_vwap
        metrics.market_twap = market_twap
        metrics.total_market_volume = market_volume
        
        if not execution_prices or not execution_quantities:
            return metrics
        
        # Calculate execution VWAP/TWAP
        total_value = sum(p * q for p, q in zip(execution_prices, execution_quantities))
        total_qty = sum(execution_quantities)
        
        metrics.execution_vwap = total_value / total_qty if total_qty > 0 else 0
        metrics.execution_twap = np.mean(execution_prices)
        
        # Price stats
        metrics.first_fill_price = execution_prices[0]
        metrics.last_fill_price = execution_prices[-1]
        metrics.best_fill_price = min(execution_prices) if side == 'buy' else max(execution_prices)
        metrics.worst_fill_price = max(execution_prices) if side == 'buy' else min(execution_prices)
        metrics.price_dispersion = np.std(execution_prices)
        
        # Timing
        metrics.start_time = execution_times[0] if execution_times else 0
        metrics.end_time = execution_times[-1] if execution_times else 0
        metrics.duration_seconds = metrics.end_time - metrics.start_time
        
        # Fill stats
        metrics.fill_rate = metrics.filled_quantity / total_quantity if total_quantity > 0 else 0
        metrics.num_fills = len(execution_prices)
        metrics.avg_fill_size = total_qty / len(execution_prices) if execution_prices else 0
        
        # Participation
        metrics.participation_rate = (
            metrics.filled_quantity / market_volume if market_volume > 0 else 0
        )
        
        # Calculate slippages (from buyer's perspective: positive = bad)
        if side == 'buy':
            metrics.implementation_shortfall_bps = (
                (metrics.execution_vwap - metrics.decision_price) / metrics.decision_price * 10000
            ) if metrics.decision_price > 0 else 0
            
            metrics.vwap_slippage_bps = (
                (metrics.execution_vwap - market_vwap) / market_vwap * 10000
            ) if market_vwap > 0 else 0
            
            metrics.twap_slippage_bps = (
                (metrics.execution_twap - market_twap) / market_twap * 10000
            ) if market_twap > 0 else 0
            
            metrics.arrival_slippage_bps = (
                (metrics.execution_vwap - arrival_price) / arrival_price * 10000
            ) if arrival_price > 0 else 0
            
            metrics.reversion_bps = (
                (metrics.closing_price - metrics.execution_vwap) / metrics.execution_vwap * 10000
            ) if metrics.execution_vwap > 0 else 0
        else:
            # For sells, flip the signs
            metrics.implementation_shortfall_bps = (
                (metrics.decision_price - metrics.execution_vwap) / metrics.decision_price * 10000
            ) if metrics.decision_price > 0 else 0
            
            metrics.vwap_slippage_bps = (
                (market_vwap - metrics.execution_vwap) / market_vwap * 10000
            ) if market_vwap > 0 else 0
            
            metrics.twap_slippage_bps = (
                (market_twap - metrics.execution_twap) / market_twap * 10000
            ) if market_twap > 0 else 0
            
            metrics.arrival_slippage_bps = (
                (arrival_price - metrics.execution_vwap) / arrival_price * 10000
            ) if arrival_price > 0 else 0
            
            metrics.reversion_bps = (
                (metrics.execution_vwap - metrics.closing_price) / metrics.execution_vwap * 10000
            ) if metrics.execution_vwap > 0 else 0
        
        # Total cost is implementation shortfall
        metrics.total_cost_bps = metrics.implementation_shortfall_bps
        
        return metrics
    
    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            'side': self.side,
            'total_quantity': self.total_quantity,
            'filled_quantity': self.filled_quantity,
            'fill_rate': self.fill_rate,
            'arrival_price': self.arrival_price,
            'execution_vwap': self.execution_vwap,
            'market_vwap': self.market_vwap,
            'implementation_shortfall_bps': self.implementation_shortfall_bps,
            'vwap_slippage_bps': self.vwap_slippage_bps,
            'participation_rate': self.participation_rate,
            'num_fills': self.num_fills,
            'duration_seconds': self.duration_seconds,
            'total_cost_bps': self.total_cost_bps,
        }
    
    def summary(self) -> str:
        """Generate a human-readable summary."""
        return f"""
Execution Summary
================
Side: {self.side.upper()}
Filled: {self.filled_quantity:,} / {self.total_quantity:,} ({self.fill_rate:.1%})

Price Analysis:
  Arrival Price:    ${self.arrival_price:.4f}
  Execution VWAP:   ${self.execution_vwap:.4f}
  Market VWAP:      ${self.market_vwap:.4f}

Performance (bps):
  Implementation Shortfall: {self.implementation_shortfall_bps:+.2f}
  VWAP Slippage:           {self.vwap_slippage_bps:+.2f}
  Arrival Slippage:        {self.arrival_slippage_bps:+.2f}

Execution Details:
  Number of Fills:  {self.num_fills}
  Avg Fill Size:    {self.avg_fill_size:.0f}
  Duration:         {self.duration_seconds:.1f}s
  Participation:    {self.participation_rate:.2%}
"""


def calculate_implementation_shortfall(
    decision_price: float,
    execution_prices: list[float],
    execution_quantities: list[int],
    side: str,
) -> tuple[float, float]:
    """
    Calculate implementation shortfall.
    
    Implementation Shortfall (IS) measures the difference between
    the paper return (if we could trade at decision price) and
    the actual return.
    
    Returns:
        (shortfall_dollars, shortfall_bps)
    """
    if not execution_prices or not execution_quantities:
        return 0.0, 0.0
    
    total_value = sum(p * q for p, q in zip(execution_prices, execution_quantities))
    total_qty = sum(execution_quantities)
    execution_vwap = total_value / total_qty if total_qty > 0 else 0
    
    if side == 'buy':
        shortfall = (execution_vwap - decision_price) * total_qty
    else:
        shortfall = (decision_price - execution_vwap) * total_qty
    
    shortfall_bps = (shortfall / (decision_price * total_qty) * 10000
                    ) if decision_price > 0 and total_qty > 0 else 0
    
    return shortfall, shortfall_bps


def calculate_vwap_slippage(
    execution_vwap: float,
    market_vwap: float,
    side: str,
) -> float:
    """
    Calculate VWAP slippage in basis points.
    
    Negative = beat the VWAP (good)
    Positive = worse than VWAP (bad)
    """
    if market_vwap <= 0:
        return 0.0
    
    if side == 'buy':
        return (execution_vwap - market_vwap) / market_vwap * 10000
    else:
        return (market_vwap - execution_vwap) / market_vwap * 10000


def calculate_participation_rate(
    executed_volume: int,
    market_volume: int,
) -> float:
    """Calculate participation rate (what % of market volume we were)."""
    if market_volume <= 0:
        return 0.0
    return executed_volume / market_volume


def calculate_market_impact(
    pre_trade_price: float,
    post_trade_price: float,
    side: str,
) -> float:
    """
    Estimate market impact from price change.
    
    Returns impact in basis points (positive = we moved market against us).
    """
    if pre_trade_price <= 0:
        return 0.0
    
    price_change = post_trade_price - pre_trade_price
    
    if side == 'buy':
        # For buys, price going up is bad (we moved it against us)
        impact = price_change / pre_trade_price * 10000
    else:
        # For sells, price going down is bad
        impact = -price_change / pre_trade_price * 10000
    
    return impact


def decompose_implementation_shortfall(
    decision_price: float,
    arrival_price: float,
    execution_vwap: float,
    closing_price: float,
    total_quantity: int,
    side: str,
) -> dict:
    """
    Decompose implementation shortfall into components.
    
    IS = Delay Cost + Trading Cost + Opportunity Cost
    
    - Delay Cost: Price moved between decision and first trade
    - Trading Cost: Impact of our trading
    - Opportunity Cost: Unfilled portion missed price moves
    
    For simplicity, this uses a basic decomposition:
    - Timing: decision_price vs arrival_price
    - Impact: arrival_price vs execution_vwap
    - Reversion: execution_vwap vs closing_price
    """
    mult = 1 if side == 'buy' else -1
    
    timing = mult * (arrival_price - decision_price) / decision_price * 10000
    impact = mult * (execution_vwap - arrival_price) / arrival_price * 10000
    reversion = mult * (closing_price - execution_vwap) / execution_vwap * 10000
    
    total_is = mult * (execution_vwap - decision_price) / decision_price * 10000
    
    return {
        'timing_cost_bps': timing,
        'impact_cost_bps': impact,
        'reversion_bps': reversion,
        'total_is_bps': total_is,
        'timing_pct': abs(timing) / abs(total_is) * 100 if total_is != 0 else 0,
        'impact_pct': abs(impact) / abs(total_is) * 100 if total_is != 0 else 0,
    }


class StrategyComparison:
    """Compare multiple execution strategies on the same dataset."""
    
    def __init__(self):
        self.results: dict[str, list[ExecutionMetrics]] = {}
    
    def add_result(self, strategy_name: str, metrics: ExecutionMetrics):
        """Add execution result for a strategy."""
        if strategy_name not in self.results:
            self.results[strategy_name] = []
        self.results[strategy_name].append(metrics)
    
    def get_summary_stats(self) -> dict:
        """Get summary statistics for all strategies."""
        summary = {}
        
        for name, metrics_list in self.results.items():
            if not metrics_list:
                continue
            
            is_values = [m.implementation_shortfall_bps for m in metrics_list]
            vwap_values = [m.vwap_slippage_bps for m in metrics_list]
            fill_rates = [m.fill_rate for m in metrics_list]
            
            summary[name] = {
                'n_executions': len(metrics_list),
                'avg_is_bps': np.mean(is_values),
                'std_is_bps': np.std(is_values),
                'avg_vwap_slippage_bps': np.mean(vwap_values),
                'std_vwap_slippage_bps': np.std(vwap_values),
                'avg_fill_rate': np.mean(fill_rates),
                'median_is_bps': np.median(is_values),
                'worst_is_bps': max(is_values),
                'best_is_bps': min(is_values),
            }
        
        return summary
    
    def rank_strategies(self, metric: str = 'avg_is_bps') -> list[tuple[str, float]]:
        """Rank strategies by a metric (lower is better for costs)."""
        summary = self.get_summary_stats()
        rankings = [
            (name, stats.get(metric, float('inf')))
            for name, stats in summary.items()
        ]
        return sorted(rankings, key=lambda x: x[1])
