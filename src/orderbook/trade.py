from dataclasses import dataclass, field
from typing import Optional
import uuid


@dataclass
class Trade:
    """Represents an executed trade between two orders."""
    price: float
    quantity: int
    buyer_order_id: str
    seller_order_id: str
    timestamp: float = 0.0
    trade_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    aggressor_side: str = 'buy'  # 'buy' or 'sell' - who initiated the trade
    
    @property
    def notional_value(self) -> float:
        """Total value of the trade."""
        return self.price * self.quantity
    
    def __repr__(self) -> str:
        return (
            f"Trade(id={self.trade_id[:8]}..., price={self.price:.2f}, "
            f"qty={self.quantity}, aggressor={self.aggressor_side})"
        )