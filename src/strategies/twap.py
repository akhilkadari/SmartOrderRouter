"""
Time-Weighted Average Price (TWAP) Strategy

TWAP splits an order into equal-sized slices executed at regular intervals.
Simple and predictable, but ignores market conditions.
"""

from typing import Optional, Generator
import numpy as np

from src.strategies.base import ExecutionStrategy, ExecutionOrder, ExecutionResult


class TWAPStrategy(ExecutionStrategy):
    """
    TWAP - Time-Weighted Average Price Strategy.
    
    Divides the order into N equal slices and executes one slice
    at each time interval. The simplest benchmark strategy.
    
    Pros:
    - Simple and predictable
    - Easy to implement and monitor
    - Provides a baseline for comparison
    
    Cons:
    - Ignores market conditions (volume, volatility)
    - Predictable patterns can be detected/exploited
    - May not be optimal for large orders in illiquid markets
    """
    
    def __init__(
        self,
        n_slices: int = 10,
        use_market_orders: bool = False,
        limit_offset_bps: float = 5.0,  # How aggressive to price limits
        randomize: bool = False,  # Add randomness to timing/size
        name: str = "TWAP"
    ):
        """
        Args:
            n_slices: Number of slices to divide the order into
            use_market_orders: If True, use market orders. If False, use limits.
            limit_offset_bps: For limit orders, offset from mid in bps
            randomize: Add randomness to reduce predictability
        """
        super().__init__(name)
        self.n_slices = n_slices
        self.use_market_orders = use_market_orders
        self.limit_offset_bps = limit_offset_bps
        self.randomize = randomize
    
    def generate_schedule(
        self,
        total_quantity: int,
        side: str,
        start_time: float,
        end_time: float,
        current_price: Optional[float] = None,
        **kwargs
    ) -> list[ExecutionOrder]:
        """
        Generate TWAP execution schedule.
        
        Divides order into equal slices at equal time intervals.
        """
        if total_quantity <= 0:
            return []
        
        # Calculate time intervals
        duration = end_time - start_time
        time_step = duration / self.n_slices
        
        # Calculate slice sizes
        base_slice_qty = total_quantity // self.n_slices
        remainder = total_quantity % self.n_slices
        
        orders = []
        
        for i in range(self.n_slices):
            # Distribute remainder across first few slices
            slice_qty = base_slice_qty + (1 if i < remainder else 0)
            
            if slice_qty <= 0:
                continue
            
            # Calculate execution time
            exec_time = start_time + (i + 0.5) * time_step  # Middle of interval
            
            if self.randomize:
                # Add random jitter (±25% of time step)
                jitter = np.random.uniform(-0.25, 0.25) * time_step
                exec_time += jitter
                
                # Add random size variation (±10%)
                size_var = np.random.uniform(0.9, 1.1)
                slice_qty = int(slice_qty * size_var)
                slice_qty = max(1, slice_qty)
            
            # Determine order type and price
            if self.use_market_orders:
                order_type = 'market'
                price = None
            else:
                order_type = 'limit'
                # Price will be set based on current market at execution time
                # For now, use a placeholder
                price = current_price if current_price else None
            
            orders.append(ExecutionOrder(
                quantity=slice_qty,
                side=side,
                order_type=order_type,
                price=price,
                timestamp=exec_time,
                slice_index=i,
                urgency=0.5,  # Medium urgency for TWAP
            ))
        
        # Ensure total quantity is correct after randomization
        if self.randomize:
            total_scheduled = sum(o.quantity for o in orders)
            if total_scheduled != total_quantity and orders:
                orders[-1].quantity += (total_quantity - total_scheduled)
        
        return orders
    
    def generate_orders_adaptive(
        self,
        total_quantity: int,
        side: str,
        start_time: float,
        end_time: float,
        **kwargs
    ) -> Generator[ExecutionOrder, dict, None]:
        """
        Generate TWAP orders adaptively with market feedback.
        
        Updates limit prices based on current market conditions.
        """
        schedule = self.generate_schedule(
            total_quantity, side, start_time, end_time, **kwargs
        )
        
        remaining = total_quantity
        
        for order in schedule:
            if remaining <= 0:
                break
            
            # Adjust quantity if we've under/over executed
            order.quantity = min(order.quantity, remaining)
            
            # Receive market state and update price
            market_state = yield order
            
            if market_state:
                # Update price based on current market
                mid_price = market_state.get('mid_price')
                if mid_price and not self.use_market_orders:
                    offset = mid_price * (self.limit_offset_bps / 10000)
                    if side == 'buy':
                        order.price = mid_price + offset  # Slightly above mid
                    else:
                        order.price = mid_price - offset  # Slightly below mid
                
                # Track fills
                fills = market_state.get('fills', [])
                filled_qty = sum(f.get('quantity', 0) for f in fills)
                remaining -= filled_qty
    
    def get_expected_schedule(
        self,
        total_quantity: int,
        start_time: float,
        end_time: float,
    ) -> list[tuple[float, int]]:
        """
        Get expected execution schedule as (time, quantity) pairs.
        Useful for visualization and planning.
        """
        duration = end_time - start_time
        time_step = duration / self.n_slices
        
        base_qty = total_quantity // self.n_slices
        remainder = total_quantity % self.n_slices
        
        schedule = []
        for i in range(self.n_slices):
            exec_time = start_time + (i + 0.5) * time_step
            qty = base_qty + (1 if i < remainder else 0)
            if qty > 0:
                schedule.append((exec_time, qty))
        
        return schedule
    
    @staticmethod
    def calculate_benchmark_twap(
        prices: list[float],
        weights: Optional[list[float]] = None
    ) -> float:
        """
        Calculate TWAP benchmark price from a series of prices.
        
        If weights are provided, calculates weighted average.
        Otherwise, simple arithmetic mean.
        """
        if not prices:
            return 0.0
        
        if weights:
            if len(weights) != len(prices):
                raise ValueError("Weights must match prices length")
            return sum(p * w for p, w in zip(prices, weights)) / sum(weights)
        
        return sum(prices) / len(prices)
