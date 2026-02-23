"""
Volume-Weighted Average Price (VWAP) Strategy

VWAP executes proportionally to expected market volume,
attempting to match or beat the market VWAP.
"""

from typing import Optional, Generator
import numpy as np

from src.strategies.base import ExecutionStrategy, ExecutionOrder, ExecutionResult


class VWAPStrategy(ExecutionStrategy):
    """
    VWAP - Volume-Weighted Average Price Strategy.
    
    Trades proportionally to historical volume patterns to match
    the market VWAP. More sophisticated than TWAP as it adapts
    to intraday volume patterns.
    
    Pros:
    - Blends with natural market activity
    - Good benchmark for passive execution
    - Reduces market impact by trading with the flow
    
    Cons:
    - Still somewhat predictable
    - Relies on historical volume patterns holding
    - May not adapt well to unusual days
    """
    
    # Default intraday volume profile (US equity market typical pattern)
    # U-shaped: high volume at open/close, low during midday
    DEFAULT_VOLUME_PROFILE = [
        0.12,  # 9:30-10:00 - Opening auction, high volume
        0.10,  # 10:00-10:30
        0.08,  # 10:30-11:00
        0.07,  # 11:00-11:30
        0.06,  # 11:30-12:00 - Lunch lull begins
        0.05,  # 12:00-12:30
        0.05,  # 12:30-13:00
        0.06,  # 13:00-13:30
        0.07,  # 13:30-14:00
        0.08,  # 14:00-14:30
        0.10,  # 14:30-15:00
        0.08,  # 15:00-15:30
        0.08,  # 15:30-16:00 - Closing auction
    ]
    
    def __init__(
        self,
        volume_profile: Optional[list[float]] = None,
        participation_rate: float = 0.1,  # Target 10% of interval volume
        min_slice_pct: float = 0.02,  # Minimum 2% of order per slice
        max_slice_pct: float = 0.25,  # Maximum 25% of order per slice
        use_market_orders: bool = False,
        limit_offset_bps: float = 5.0,
        adaptive: bool = True,  # Adapt to real-time volume
        name: str = "VWAP"
    ):
        """
        Args:
            volume_profile: Expected volume at each interval as fractions summing to 1
            participation_rate: Target participation as fraction of market volume
            min_slice_pct: Minimum slice as fraction of total order
            max_slice_pct: Maximum slice as fraction of total order
            use_market_orders: Use market orders instead of limits
            limit_offset_bps: Offset from mid price for limit orders
            adaptive: If True, adapt to real-time volume deviations
        """
        super().__init__(name)
        self.volume_profile = volume_profile or self.DEFAULT_VOLUME_PROFILE
        self.participation_rate = participation_rate
        self.min_slice_pct = min_slice_pct
        self.max_slice_pct = max_slice_pct
        self.use_market_orders = use_market_orders
        self.limit_offset_bps = limit_offset_bps
        self.adaptive = adaptive
        
        # Normalize volume profile
        total = sum(self.volume_profile)
        if total > 0:
            self.volume_profile = [v / total for v in self.volume_profile]
    
    def generate_schedule(
        self,
        total_quantity: int,
        side: str,
        start_time: float,
        end_time: float,
        current_price: Optional[float] = None,
        custom_profile: Optional[list[float]] = None,
        **kwargs
    ) -> list[ExecutionOrder]:
        """
        Generate VWAP execution schedule.
        
        Allocates quantity to each interval proportionally to expected volume.
        """
        if total_quantity <= 0:
            return []
        
        profile = custom_profile or self.volume_profile
        n_intervals = len(profile)
        
        # Normalize profile
        total_profile = sum(profile)
        if total_profile > 0:
            profile = [v / total_profile for v in profile]
        else:
            profile = [1.0 / n_intervals] * n_intervals
        
        # Calculate time intervals
        duration = end_time - start_time
        time_step = duration / n_intervals
        
        orders = []
        allocated = 0
        
        for i, vol_frac in enumerate(profile):
            # Calculate target quantity for this interval
            target_qty = int(total_quantity * vol_frac)
            
            # Apply min/max constraints
            min_qty = int(total_quantity * self.min_slice_pct)
            max_qty = int(total_quantity * self.max_slice_pct)
            
            slice_qty = max(min_qty, min(max_qty, target_qty))
            
            # Don't exceed remaining quantity
            remaining = total_quantity - allocated
            slice_qty = min(slice_qty, remaining)
            
            if slice_qty <= 0:
                continue
            
            # Calculate execution time (middle of interval)
            exec_time = start_time + (i + 0.5) * time_step
            
            order_type = 'market' if self.use_market_orders else 'limit'
            
            orders.append(ExecutionOrder(
                quantity=slice_qty,
                side=side,
                order_type=order_type,
                price=current_price,
                timestamp=exec_time,
                slice_index=i,
                urgency=vol_frac,  # Higher urgency during high-volume periods
            ))
            
            allocated += slice_qty
        
        # Allocate any remainder to the last interval
        remainder = total_quantity - allocated
        if remainder > 0 and orders:
            orders[-1].quantity += remainder
        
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
        Generate VWAP orders with real-time adaptation.
        
        Adjusts execution pace based on observed market volume
        relative to expected volume.
        """
        schedule = self.generate_schedule(
            total_quantity, side, start_time, end_time, **kwargs
        )
        
        remaining = total_quantity
        total_executed = 0
        expected_executed = 0
        
        for i, order in enumerate(schedule):
            if remaining <= 0:
                break
            
            # Calculate expected progress at this point
            expected_pct = sum(self.volume_profile[:i+1])
            expected_executed = int(total_quantity * expected_pct)
            
            # Check if we're behind or ahead of schedule
            execution_gap = expected_executed - total_executed
            
            if self.adaptive:
                # Adjust quantity based on execution gap
                adjusted_qty = order.quantity
                if execution_gap > 0:
                    # Behind schedule - increase quantity
                    catch_up = min(execution_gap, order.quantity * 0.5)
                    adjusted_qty = int(order.quantity + catch_up)
                elif execution_gap < 0:
                    # Ahead of schedule - decrease quantity
                    slow_down = min(abs(execution_gap), order.quantity * 0.3)
                    adjusted_qty = int(order.quantity - slow_down)
                
                order.quantity = max(1, min(adjusted_qty, remaining))
            else:
                order.quantity = min(order.quantity, remaining)
            
            # Receive market state
            market_state = yield order
            
            if market_state:
                # Update price
                mid_price = market_state.get('mid_price')
                if mid_price and not self.use_market_orders:
                    offset = mid_price * (self.limit_offset_bps / 10000)
                    if side == 'buy':
                        order.price = mid_price + offset
                    else:
                        order.price = mid_price - offset
                
                # Track actual execution
                fills = market_state.get('fills', [])
                filled_qty = sum(f.get('quantity', 0) for f in fills)
                total_executed += filled_qty
                remaining -= filled_qty
                
                # Update based on observed volume
                observed_volume = market_state.get('interval_volume', 0)
                expected_volume = market_state.get('expected_volume', 0)
                
                if self.adaptive and expected_volume > 0:
                    volume_ratio = observed_volume / expected_volume
                    # If volume is higher than expected, we could trade more
                    # If volume is lower, we should slow down
                    # (Applied to next iteration)
    
    def calculate_volume_profile(
        self,
        historical_volumes: list[list[float]],
    ) -> list[float]:
        """
        Calculate volume profile from historical data.
        
        Args:
            historical_volumes: List of daily volume profiles
                Each inner list has volume for each interval of the day
                
        Returns:
            Average normalized volume profile
        """
        if not historical_volumes:
            return self.DEFAULT_VOLUME_PROFILE
        
        # Ensure all days have same number of intervals
        n_intervals = len(historical_volumes[0])
        
        # Average across days
        avg_profile = [0.0] * n_intervals
        for daily_volumes in historical_volumes:
            daily_total = sum(daily_volumes)
            if daily_total > 0:
                for i, vol in enumerate(daily_volumes):
                    avg_profile[i] += vol / daily_total
        
        # Normalize
        n_days = len(historical_volumes)
        avg_profile = [v / n_days for v in avg_profile]
        
        return avg_profile
    
    @staticmethod
    def calculate_market_vwap(
        prices: list[float],
        volumes: list[int]
    ) -> float:
        """
        Calculate market VWAP from price/volume data.
        
        VWAP = Σ(Price × Volume) / Σ(Volume)
        """
        if not prices or not volumes:
            return 0.0
        
        if len(prices) != len(volumes):
            raise ValueError("Prices and volumes must have same length")
        
        total_value = sum(p * v for p, v in zip(prices, volumes))
        total_volume = sum(volumes)
        
        return total_value / total_volume if total_volume > 0 else 0.0
    
    def get_participation_schedule(
        self,
        total_quantity: int,
        expected_market_volumes: list[int],
    ) -> list[tuple[int, int]]:
        """
        Calculate execution schedule based on participation rate.
        
        Returns list of (our_quantity, market_volume) per interval.
        """
        schedule = []
        remaining = total_quantity
        
        for market_vol in expected_market_volumes:
            target_qty = int(market_vol * self.participation_rate)
            actual_qty = min(target_qty, remaining)
            schedule.append((actual_qty, market_vol))
            remaining -= actual_qty
            
            if remaining <= 0:
                break
        
        return schedule
