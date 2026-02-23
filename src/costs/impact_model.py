"""
Market Impact Models

Market impact is the price change caused by executing an order.
These models estimate how much your trade will move the market.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class MarketConditions:
    """Current market state for impact calculation."""
    volatility: float  # Daily volatility (σ)
    avg_daily_volume: float  # Average daily volume (ADV)
    spread: float  # Current bid-ask spread
    price: float  # Current price
    
    @property
    def relative_spread(self) -> float:
        """Spread as fraction of price."""
        return self.spread / self.price if self.price > 0 else 0


class MarketImpactModel(ABC):
    """Abstract base class for market impact models."""
    
    @abstractmethod
    def estimate_impact(
        self,
        order_size: float,
        market_conditions: MarketConditions,
        execution_time: float,
    ) -> float:
        """
        Estimate the market impact of an order.
        
        Args:
            order_size: Number of shares to execute
            market_conditions: Current market state
            execution_time: Time to execute the order (in days)
            
        Returns:
            Estimated price impact as a fraction of current price
        """
        pass
    
    @abstractmethod
    def estimate_cost(
        self,
        order_size: float,
        market_conditions: MarketConditions,
        execution_time: float,
    ) -> float:
        """
        Estimate the total cost (in price terms) of executing an order.
        
        Returns:
            Estimated cost in dollars
        """
        pass


class AlmgrenChrissModel(MarketImpactModel):
    """
    Almgren-Chriss Market Impact Model.
    
    From "Optimal Execution of Portfolio Transactions" (2001).
    
    Total Impact = Permanent Impact + Temporary Impact
    
    Permanent Impact: Affects the price permanently (information leakage)
    Temporary Impact: Affects only your execution, price reverts after
    
    Parameters:
        gamma: Permanent impact coefficient
        eta: Temporary impact coefficient
        
    Impact = σ * √(Q/V) * (γ + η * execution_rate)
    
    Where:
        σ = daily volatility
        Q = order size
        V = daily volume
        execution_rate = Q / (T * V)  where T = execution time in days
    """
    
    def __init__(
        self,
        gamma: float = 0.1,  # Permanent impact coefficient
        eta: float = 0.1,    # Temporary impact coefficient
    ):
        self.gamma = gamma
        self.eta = eta
    
    def estimate_impact(
        self,
        order_size: float,
        market_conditions: MarketConditions,
        execution_time: float = 1.0,
    ) -> float:
        """
        Estimate market impact as fraction of price.
        
        Returns a positive value representing the adverse price movement
        (cost to the trader).
        """
        if order_size <= 0 or market_conditions.avg_daily_volume <= 0:
            return 0.0
        
        # Participation rate
        participation = order_size / market_conditions.avg_daily_volume
        
        # Execution rate (fraction of ADV per day)
        if execution_time > 0:
            execution_rate = participation / execution_time
        else:
            execution_rate = participation  # Immediate execution
        
        # Square root market impact
        sqrt_participation = np.sqrt(participation)
        
        # Permanent impact (affects all remaining shares)
        permanent = self.gamma * sqrt_participation
        
        # Temporary impact (affects current execution only)
        temporary = self.eta * sqrt_participation * np.sqrt(execution_rate)
        
        # Total impact scaled by volatility
        total_impact = market_conditions.volatility * (permanent + temporary)
        
        return total_impact
    
    def estimate_cost(
        self,
        order_size: float,
        market_conditions: MarketConditions,
        execution_time: float = 1.0,
    ) -> float:
        """Estimate total cost in dollars."""
        impact = self.estimate_impact(order_size, market_conditions, execution_time)
        return impact * market_conditions.price * order_size
    
    def optimal_execution_time(
        self,
        order_size: float,
        market_conditions: MarketConditions,
        risk_aversion: float = 1e-6,
    ) -> float:
        """
        Calculate optimal execution time balancing impact vs timing risk.
        
        Higher risk aversion = faster execution (less timing risk)
        Lower risk aversion = slower execution (less impact)
        
        Returns:
            Optimal execution time in days
        """
        if order_size <= 0 or market_conditions.avg_daily_volume <= 0:
            return 0.0
        
        participation = order_size / market_conditions.avg_daily_volume
        
        # Simplified optimal T from Almgren-Chriss
        # T* ∝ (η / (λσ²))^(1/2) where λ is risk aversion
        if risk_aversion > 0:
            sigma_sq = market_conditions.volatility ** 2
            optimal_t = np.sqrt(self.eta / (risk_aversion * sigma_sq))
            # Cap at reasonable bounds
            return min(max(optimal_t, 0.1), 5.0)
        
        return 1.0


class LinearImpactModel(MarketImpactModel):
    """
    Simple linear market impact model.
    
    Impact = κ * (Q / V)
    
    Where κ is the impact coefficient.
    """
    
    def __init__(self, kappa: float = 0.1):
        self.kappa = kappa
    
    def estimate_impact(
        self,
        order_size: float,
        market_conditions: MarketConditions,
        execution_time: float = 1.0,
    ) -> float:
        if market_conditions.avg_daily_volume <= 0:
            return 0.0
        
        participation = order_size / market_conditions.avg_daily_volume
        impact = self.kappa * participation * market_conditions.volatility
        
        # Faster execution = more impact
        if execution_time > 0:
            impact *= np.sqrt(1 / execution_time)
        
        return impact
    
    def estimate_cost(
        self,
        order_size: float,
        market_conditions: MarketConditions,
        execution_time: float = 1.0,
    ) -> float:
        impact = self.estimate_impact(order_size, market_conditions, execution_time)
        return impact * market_conditions.price * order_size


class SquareRootImpactModel(MarketImpactModel):
    """
    Square-root market impact model (most commonly used in practice).
    
    Impact = σ * κ * √(Q / V)
    
    This model captures the empirical observation that impact
    scales with the square root of order size.
    """
    
    def __init__(self, kappa: float = 0.1):
        self.kappa = kappa
    
    def estimate_impact(
        self,
        order_size: float,
        market_conditions: MarketConditions,
        execution_time: float = 1.0,
    ) -> float:
        if market_conditions.avg_daily_volume <= 0:
            return 0.0
        
        participation = order_size / market_conditions.avg_daily_volume
        base_impact = self.kappa * np.sqrt(participation)
        
        # Scale by volatility
        impact = market_conditions.volatility * base_impact
        
        # Faster execution = more impact (sqrt relationship)
        if execution_time > 0 and execution_time < 1.0:
            impact *= np.sqrt(1 / execution_time)
        
        return impact
    
    def estimate_cost(
        self,
        order_size: float,
        market_conditions: MarketConditions,
        execution_time: float = 1.0,
    ) -> float:
        impact = self.estimate_impact(order_size, market_conditions, execution_time)
        return impact * market_conditions.price * order_size


def estimate_volatility(prices: np.ndarray, window: int = 20) -> float:
    """
    Estimate daily volatility from price series.
    Uses standard deviation of log returns.
    """
    if len(prices) < 2:
        return 0.0
    
    log_returns = np.diff(np.log(prices))
    
    if len(log_returns) >= window:
        recent_returns = log_returns[-window:]
    else:
        recent_returns = log_returns
    
    return np.std(recent_returns) * np.sqrt(252)  # Annualized


def estimate_adv(volumes: np.ndarray, window: int = 20) -> float:
    """Estimate average daily volume."""
    if len(volumes) == 0:
        return 0.0
    
    if len(volumes) >= window:
        return np.mean(volumes[-window:])
    return np.mean(volumes)
