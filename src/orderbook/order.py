from dataclasses import dataclass, field
from typing import Optional
import uuid


@dataclass
class Order:
    order_id: str
    timestamp: float
    side: str  # 'buy' or 'sell'
    price: Optional[float]  # Limit price (None for market orders)
    quantity: int  # original quantity of shares
    order_type: str  # 'limit' or 'market'
    remaining_qty: int  # how much is left unfilled
    
    def __post_init__(self):
        if self.side not in ('buy', 'sell'):
            raise ValueError(f"side must be 'buy' or 'sell', got {self.side}")
        if self.order_type not in ('limit', 'market'):
            raise ValueError(f"order_type must be 'limit' or 'market', got {self.order_type}")
        if self.order_type == 'limit' and self.price is None:
            raise ValueError("Limit orders must have a price")
        if self.quantity <= 0:
            raise ValueError("Quantity must be positive")
    
    @classmethod
    def create_limit_order(
        cls,
        side: str,
        price: float,
        quantity: int,
        timestamp: float = 0.0,
        order_id: Optional[str] = None
    ) -> 'Order':
        return cls(
            order_id=order_id or str(uuid.uuid4()),
            timestamp=timestamp,
            side=side,
            price=price,
            quantity=quantity,
            order_type='limit',
            remaining_qty=quantity
        )
    
    @classmethod
    def create_market_order(
        cls,
        side: str,
        quantity: int,
        timestamp: float = 0.0,
        order_id: Optional[str] = None
    ) -> 'Order':
        return cls(
            order_id=order_id or str(uuid.uuid4()),
            timestamp=timestamp,
            side=side,
            price=None,
            quantity=quantity,
            order_type='market',
            remaining_qty=quantity
        )
    
    @property
    def is_filled(self) -> bool:
        return self.remaining_qty == 0
    
    @property
    def filled_qty(self) -> int:
        return self.quantity - self.remaining_qty
