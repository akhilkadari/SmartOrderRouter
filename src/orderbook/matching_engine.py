from typing import Optional, Callable
from src.orderbook.lob import LimitOrderBook
from src.orderbook.order import Order
from src.orderbook.trade import Trade


class MatchingEngine:
    """
    A matching engine that wraps a LimitOrderBook and provides
    additional functionality like order validation, event callbacks,
    and market data generation.
    """
    
    def __init__(self, symbol: str = "UNKNOWN"):
        self.symbol = symbol
        self.orderbook = LimitOrderBook()
        self.trade_history: list[Trade] = []
        self.order_history: list[Order] = []
        self._order_counter = 0
        self._on_trade_callbacks: list[Callable[[Trade], None]] = []
        self._on_book_update_callbacks: list[Callable[[dict], None]] = []
    
    def submit_order(self, order: Order) -> list[Trade]:
        """
        Submit an order to the matching engine.
        Returns list of trades that resulted from the order.
        """
        self.order_history.append(order)
        trades = self.orderbook.add_order(order)
        
        if trades:
            self.trade_history.extend(trades)
            for trade in trades:
                self._notify_trade(trade)
        
        self._notify_book_update()
        return trades
    
    def cancel_order(self, order_id: str) -> bool:
        """Cancel an order by ID."""
        result = self.orderbook.cancel_order(order_id)
        if result:
            self._notify_book_update()
        return result
    
    def modify_order(self, order_id: str, new_quantity: int) -> bool:
        """Modify an order's quantity."""
        result = self.orderbook.modify_order(order_id, new_quantity)
        if result:
            self._notify_book_update()
        return result
    
    def create_and_submit_limit_order(
        self,
        side: str,
        price: float,
        quantity: int,
        timestamp: float = 0.0
    ) -> tuple[Order, list[Trade]]:
        """Convenience method to create and submit a limit order."""
        self._order_counter += 1
        order = Order.create_limit_order(
            side=side,
            price=price,
            quantity=quantity,
            timestamp=timestamp,
            order_id=f"O{self._order_counter:08d}"
        )
        trades = self.submit_order(order)
        return order, trades
    
    def create_and_submit_market_order(
        self,
        side: str,
        quantity: int,
        timestamp: float = 0.0
    ) -> tuple[Order, list[Trade]]:
        """Convenience method to create and submit a market order."""
        self._order_counter += 1
        order = Order.create_market_order(
            side=side,
            quantity=quantity,
            timestamp=timestamp,
            order_id=f"O{self._order_counter:08d}"
        )
        trades = self.submit_order(order)
        return order, trades
    
    def on_trade(self, callback: Callable[[Trade], None]):
        """Register a callback for trade events."""
        self._on_trade_callbacks.append(callback)
    
    def on_book_update(self, callback: Callable[[dict], None]):
        """Register a callback for book update events."""
        self._on_book_update_callbacks.append(callback)
    
    def _notify_trade(self, trade: Trade):
        """Notify all trade callbacks."""
        for callback in self._on_trade_callbacks:
            callback(trade)
    
    def _notify_book_update(self):
        """Notify all book update callbacks."""
        snapshot = self.orderbook.get_snapshot()
        for callback in self._on_book_update_callbacks:
            callback(snapshot)
    
    def get_vwap(self, n_trades: Optional[int] = None) -> Optional[float]:
        """Calculate VWAP from trade history."""
        trades = self.trade_history[-n_trades:] if n_trades else self.trade_history
        if not trades:
            return None
        
        total_value = sum(t.price * t.quantity for t in trades)
        total_volume = sum(t.quantity for t in trades)
        
        return total_value / total_volume if total_volume > 0 else None
    
    def get_last_trade_price(self) -> Optional[float]:
        """Get the last traded price."""
        return self.trade_history[-1].price if self.trade_history else None
    
    def get_trade_volume(self) -> int:
        """Get total traded volume."""
        return sum(t.quantity for t in self.trade_history)
    
    def reset(self):
        """Reset the matching engine to initial state."""
        self.orderbook.clear()
        self.trade_history.clear()
        self.order_history.clear()
        self._order_counter = 0
    
    @property
    def best_bid(self) -> Optional[float]:
        return self.orderbook.best_bid
    
    @property
    def best_ask(self) -> Optional[float]:
        return self.orderbook.best_ask
    
    @property
    def mid_price(self) -> Optional[float]:
        return self.orderbook.mid_price
    
    @property
    def spread(self) -> Optional[float]:
        return self.orderbook.spread
    
    def __repr__(self) -> str:
        return f"MatchingEngine(symbol={self.symbol}, {self.orderbook})"
