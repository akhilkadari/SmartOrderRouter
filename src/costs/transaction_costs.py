"""
Transaction Cost Models

Includes exchange fees, spreads, and other trading costs.
"""

from dataclasses import dataclass, field
from typing import Optional
from enum import Enum
import numpy as np

from src.costs.impact_model import MarketImpactModel, MarketConditions, AlmgrenChrissModel


class OrderType(Enum):
    MARKET = "market"
    LIMIT = "limit"


@dataclass
class FeeSchedule:
    """
    Exchange fee schedule.
    
    Most exchanges have maker-taker pricing:
    - Makers (add liquidity with limit orders) get rebates or lower fees
    - Takers (remove liquidity with market orders) pay higher fees
    """
    
    # Fees as basis points (1 bp = 0.01% = 0.0001)
    maker_fee_bps: float = -0.2  # Negative = rebate
    taker_fee_bps: float = 0.3
    
    # Fixed per-share fees (some venues have this)
    per_share_fee: float = 0.0
    
    # Minimum/maximum fees per order
    min_fee: float = 0.0
    max_fee: float = float('inf')
    
    # SEC/FINRA regulatory fees (US equities)
    sec_fee_per_dollar: float = 0.0000278  # Section 31 fee
    finra_taf_per_share: float = 0.000145  # FINRA TAF (capped at $7.27)
    
    def calculate_fee(
        self,
        quantity: int,
        price: float,
        is_maker: bool = False,
    ) -> float:
        """Calculate total fees for an order."""
        notional = quantity * price
        
        # Exchange fees
        if is_maker:
            exchange_fee = notional * (self.maker_fee_bps / 10000)
        else:
            exchange_fee = notional * (self.taker_fee_bps / 10000)
        
        # Per-share fees
        exchange_fee += quantity * self.per_share_fee
        
        # Regulatory fees (only on sells for SEC fee)
        regulatory_fee = min(quantity * self.finra_taf_per_share, 7.27)
        
        total_fee = exchange_fee + regulatory_fee
        
        # Apply min/max bounds
        return max(self.min_fee, min(self.max_fee, total_fee))
    
    def fee_as_bps(
        self,
        quantity: int,
        price: float,
        is_maker: bool = False,
    ) -> float:
        """Calculate fee as basis points of notional."""
        notional = quantity * price
        if notional <= 0:
            return 0.0
        fee = self.calculate_fee(quantity, price, is_maker)
        return (fee / notional) * 10000


@dataclass
class TransactionCostModel:
    """
    Complete transaction cost model including:
    - Spread costs (half-spread for crossing)
    - Market impact
    - Exchange fees
    - Slippage
    """
    
    impact_model: MarketImpactModel = field(default_factory=AlmgrenChrissModel)
    fee_schedule: FeeSchedule = field(default_factory=FeeSchedule)
    
    def estimate_spread_cost(
        self,
        quantity: int,
        price: float,
        spread: float,
        is_aggressive: bool = True,
    ) -> float:
        """
        Estimate spread cost.
        
        Aggressive orders (crossing the spread) pay half the spread.
        Passive orders (resting in the book) pay nothing but may not execute.
        """
        if not is_aggressive:
            return 0.0
        
        half_spread = spread / 2
        return half_spread * quantity
    
    def estimate_slippage(
        self,
        quantity: int,
        price: float,
        book_depth: list[tuple[float, int]],
    ) -> float:
        """
        Estimate slippage by walking the book.
        
        book_depth: List of (price, volume) tuples from best to worst
        """
        remaining = quantity
        total_cost = 0.0
        best_price = book_depth[0][0] if book_depth else price
        
        for level_price, level_volume in book_depth:
            fill_qty = min(remaining, level_volume)
            total_cost += fill_qty * level_price
            remaining -= fill_qty
            
            if remaining <= 0:
                break
        
        # If book doesn't have enough depth, assume worse price for remainder
        if remaining > 0:
            worst_price = book_depth[-1][0] if book_depth else price
            # Assume additional slippage for remaining
            penalty_price = worst_price * 1.001  # 10 bps worse
            total_cost += remaining * penalty_price
        
        expected_cost = quantity * best_price
        return total_cost - expected_cost
    
    def estimate_total_cost(
        self,
        order_size: int,
        market_conditions: MarketConditions,
        execution_time: float = 1.0,
        is_aggressive: bool = True,
    ) -> dict:
        """
        Estimate all components of transaction cost.
        
        Returns a breakdown of costs.
        """
        # Market impact cost
        impact_cost = self.impact_model.estimate_cost(
            order_size, market_conditions, execution_time
        )
        
        # Spread cost
        spread_cost = self.estimate_spread_cost(
            order_size,
            market_conditions.price,
            market_conditions.spread,
            is_aggressive
        )
        
        # Exchange fees
        fee_cost = self.fee_schedule.calculate_fee(
            order_size,
            market_conditions.price,
            is_maker=not is_aggressive
        )
        
        # Total
        total_cost = impact_cost + spread_cost + fee_cost
        notional = order_size * market_conditions.price
        
        return {
            'impact_cost': impact_cost,
            'spread_cost': spread_cost,
            'fee_cost': fee_cost,
            'total_cost': total_cost,
            'notional': notional,
            'total_bps': (total_cost / notional * 10000) if notional > 0 else 0,
            'impact_bps': (impact_cost / notional * 10000) if notional > 0 else 0,
            'spread_bps': (spread_cost / notional * 10000) if notional > 0 else 0,
            'fee_bps': (fee_cost / notional * 10000) if notional > 0 else 0,
        }


@dataclass
class TotalCostModel:
    """
    High-level cost model for strategy comparison.
    
    Combines implementation shortfall analysis with cost predictions.
    """
    
    transaction_costs: TransactionCostModel = field(default_factory=TransactionCostModel)
    
    def calculate_implementation_shortfall(
        self,
        decision_price: float,
        execution_prices: list[float],
        execution_quantities: list[int],
        side: str,  # 'buy' or 'sell'
    ) -> dict:
        """
        Calculate implementation shortfall (IS).
        
        IS = Decision Price - Execution Price (for buys)
        IS = Execution Price - Decision Price (for sells)
        
        Positive IS means you did worse than the decision price.
        """
        if not execution_prices or not execution_quantities:
            return {
                'shortfall': 0.0,
                'shortfall_bps': 0.0,
                'vwap': None,
                'total_quantity': 0,
            }
        
        total_value = sum(p * q for p, q in zip(execution_prices, execution_quantities))
        total_qty = sum(execution_quantities)
        vwap = total_value / total_qty if total_qty > 0 else 0
        
        if side == 'buy':
            shortfall = vwap - decision_price
        else:
            shortfall = decision_price - vwap
        
        shortfall_bps = (shortfall / decision_price * 10000) if decision_price > 0 else 0
        
        return {
            'shortfall': shortfall,
            'shortfall_bps': shortfall_bps,
            'vwap': vwap,
            'decision_price': decision_price,
            'total_quantity': total_qty,
            'total_value': total_value,
            'num_fills': len(execution_prices),
        }
    
    def calculate_vwap_slippage(
        self,
        execution_vwap: float,
        market_vwap: float,
        side: str,
    ) -> dict:
        """
        Calculate slippage relative to market VWAP.
        
        Negative slippage means you beat the market VWAP (good).
        Positive slippage means you did worse than market VWAP (bad).
        """
        if side == 'buy':
            slippage = execution_vwap - market_vwap
        else:
            slippage = market_vwap - execution_vwap
        
        slippage_bps = (slippage / market_vwap * 10000) if market_vwap > 0 else 0
        
        return {
            'slippage': slippage,
            'slippage_bps': slippage_bps,
            'execution_vwap': execution_vwap,
            'market_vwap': market_vwap,
            'beat_vwap': slippage < 0,
        }
    
    def estimate_cost_frontier(
        self,
        order_size: int,
        market_conditions: MarketConditions,
        time_horizons: list[float],
    ) -> list[dict]:
        """
        Calculate the cost frontier across different execution times.
        
        Shows the tradeoff between execution speed and cost.
        """
        results = []
        
        for exec_time in time_horizons:
            costs = self.transaction_costs.estimate_total_cost(
                order_size,
                market_conditions,
                exec_time,
            )
            costs['execution_time'] = exec_time
            results.append(costs)
        
        return results
