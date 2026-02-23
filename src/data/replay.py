import pandas as pd
from typing import Optional, Callable
from datetime import datetime
from src.orderbook.lob import LimitOrderBook
from src.orderbook.order import Order
from src.orderbook.trade import Trade


class ReplayEngine:
    """
    Historical market data replay engine.

    Feeds historical messages through a LOB simulator to:
    - Reconstruct order book state at any point in history
    - Test execution strategies by injecting your own orders
    - Validate your LOB implementation against real market data 
    """

    MSG_NEW_ORDER = 1
    MSG_PARTIAL_CANCEL = 2
    MSG_FULL_CANCEL = 3
    MSG_EXECUTION_VISIBLE = 4
    MSG_EXECUTION_HIDDEN = 5
    MSG_TRADING_HALT = 7

    def __init__(self, lob: Optional[LimitOrderBook] = None):
        self.lob = lob or LimitOrderBook()
        self.current_time: float = 0.0
        self.current_datetime: Optional[datetime] = None

        self.message_queue: list[dict] = []
        self.trade_log: list[Trade] = []
        self.message_count = 0
        self.total_messages = 0
        
        # Track injected orders separately
        self.injected_orders: list[Order] = []
        self.injected_trades: list[Trade] = []
        
        # Callbacks for event handling
        self._on_trade_callbacks: list[Callable[[Trade], None]] = []
        self._on_message_callbacks: list[Callable[[dict], None]] = []

    def load_messages(self, messages: pd.DataFrame):
        """
        Load messages into the replay queue.
        Expects a DataFrame with columns from LOBSTERLoader.
        """
        self.message_queue = messages.to_dict('records')
        self.message_count = 0
        self.total_messages = len(self.message_queue)
        print(f"Loaded {self.total_messages} messages for replay")

    def step(self) -> Optional[dict]:
        """
        Process the next message in the queue.
        Returns dict with message details, trades, and book state.
        """
        if not self.message_queue:
            return None
        
        msg = self.message_queue.pop(0)
        self._update_time(msg)
        self.message_count += 1

        trades = self._process_message(msg)
        self.trade_log.extend(trades)
        
        # Notify callbacks
        for callback in self._on_message_callbacks:
            callback(msg)
        for trade in trades:
            for callback in self._on_trade_callbacks:
                callback(trade)

        return {
            'message': msg,
            'trades': trades,
            'book_state': self._get_book_state(),
            'message_number': self.message_count,
            'progress': self.message_count / self.total_messages if self.total_messages > 0 else 1.0
        }
    
    def _update_time(self, msg: dict):
        """Update current time from message."""
        if 'timestamp' in msg:
            ts = msg['timestamp']
            if isinstance(ts, datetime):
                self.current_datetime = ts
                # Extract seconds since midnight for compatibility
                self.current_time = (
                    ts.hour * 3600 + ts.minute * 60 + ts.second + ts.microsecond / 1e6
                )
            else:
                self.current_time = float(ts)
        if 'timestamp_raw' in msg:
            self.current_time = float(msg['timestamp_raw'])

    def _process_message(self, msg: dict) -> list[Trade]:
        """
        Convert a LOBSTER message into LOB operations.
        """
        msg_type = msg['type']

        if msg_type == self.MSG_NEW_ORDER:
            return self._handle_new_order(msg)
        
        elif msg_type == self.MSG_PARTIAL_CANCEL:
            return self._handle_partial_cancel(msg)
        
        elif msg_type == self.MSG_FULL_CANCEL:
            return self._handle_full_cancel(msg)
        
        elif msg_type == self.MSG_EXECUTION_VISIBLE:
            return self._handle_execution(msg, hidden=False)
        
        elif msg_type == self.MSG_EXECUTION_HIDDEN:
            return self._handle_execution(msg, hidden=True)
        
        elif msg_type == self.MSG_TRADING_HALT:
            return self._handle_trading_halt(msg)
        
        return []
    
    def _handle_new_order(self, msg: dict) -> list[Trade]:
        """Handle new order message."""
        order = Order(
            order_id=str(msg['order_id']),
            timestamp=self.current_time,
            side=msg['side'],
            price=msg['price'],
            quantity=msg['size'],
            order_type='limit',
            remaining_qty=msg['size']
        )
        return self.lob.add_order(order)
    
    def _handle_partial_cancel(self, msg: dict) -> list[Trade]:
        """Handle partial cancellation (reduce order size)."""
        order_id = str(msg['order_id'])
        new_size = msg['size']
        self.lob.modify_order(order_id, new_size)
        return []
    
    def _handle_full_cancel(self, msg: dict) -> list[Trade]:
        """Handle full cancellation (remove order)."""
        order_id = str(msg['order_id'])
        self.lob.cancel_order(order_id)
        return []
    
    def _handle_execution(self, msg: dict, hidden: bool = False) -> list[Trade]:
        """
        Handle execution message.
        
        In LOBSTER data, execution messages indicate that an order was matched.
        The matching already happened, so we just update our state.
        """
        order_id = str(msg['order_id'])
        exec_size = msg['size']
        
        # Get the order from our book
        order = self.lob.orders.get(order_id)
        
        if order:
            # Reduce the order size
            new_remaining = order.remaining_qty - exec_size
            if new_remaining <= 0:
                self.lob.cancel_order(order_id)
            else:
                self.lob.modify_order(order_id, new_remaining)
        
        return []
    
    def _handle_trading_halt(self, msg: dict) -> list[Trade]:
        """Handle trading halt message."""
        # Could clear the book or pause, depending on use case
        return []
    
    def _get_book_state(self) -> dict:
        """Get current state of the order book."""
        return self.lob.get_snapshot()
    
    def run_until(self, target_time: float) -> list[dict]:
        """
        Process all messages until target timestamp.
        Returns list of all step results.
        """
        results = []
        while self.message_queue:
            next_time = self.message_queue[0].get('timestamp_raw', 
                         self.message_queue[0].get('timestamp', float('inf')))
            
            if isinstance(next_time, datetime):
                next_time = next_time.hour * 3600 + next_time.minute * 60 + next_time.second
            
            if next_time > target_time:
                break
            
            result = self.step()
            if result:
                results.append(result)
        
        return results
    
    def run_n_steps(self, n: int) -> list[dict]:
        """Process the next N messages."""
        results = []
        for _ in range(n):
            result = self.step()
            if result is None:
                break
            results.append(result)
        return results
    
    def run_all(self, progress_interval: int = 10000) -> list[dict]:
        """
        Process all remaining messages.
        Prints progress every progress_interval messages.
        """
        results = []
        while self.message_queue:
            result = self.step()
            if result:
                results.append(result)
                
                if self.message_count % progress_interval == 0:
                    progress = self.message_count / self.total_messages * 100
                    print(f"Progress: {self.message_count}/{self.total_messages} ({progress:.1f}%)")
        
        print(f"Replay complete: {self.message_count} messages processed")
        return results
    
    def inject_order(self, order: Order) -> list[Trade]:
        """
        Inject your own order into the simulation.
        This is how you test execution strategies.
        """
        order.timestamp = self.current_time
        self.injected_orders.append(order)
        
        trades = self.lob.add_order(order)
        self.injected_trades.extend(trades)
        self.trade_log.extend(trades)
        
        return trades
    
    def inject_market_order(self, side: str, quantity: int) -> list[Trade]:
        """Convenience method to inject a market order."""
        order = Order.create_market_order(
            side=side,
            quantity=quantity,
            timestamp=self.current_time
        )
        return self.inject_order(order)
    
    def inject_limit_order(self, side: str, price: float, quantity: int) -> list[Trade]:
        """Convenience method to inject a limit order."""
        order = Order.create_limit_order(
            side=side,
            price=price,
            quantity=quantity,
            timestamp=self.current_time
        )
        return self.inject_order(order)
    
    def get_execution_stats(self) -> dict:
        """Get statistics about injected order executions."""
        if not self.injected_trades:
            return {
                'total_trades': 0,
                'total_volume': 0,
                'total_value': 0,
                'avg_price': None,
                'vwap': None
            }
        
        total_volume = sum(t.quantity for t in self.injected_trades)
        total_value = sum(t.price * t.quantity for t in self.injected_trades)
        
        return {
            'total_trades': len(self.injected_trades),
            'total_volume': total_volume,
            'total_value': total_value,
            'avg_price': total_value / total_volume if total_volume > 0 else None,
            'vwap': total_value / total_volume if total_volume > 0 else None,
            'prices': [t.price for t in self.injected_trades],
            'quantities': [t.quantity for t in self.injected_trades]
        }
    
    def on_trade(self, callback: Callable[[Trade], None]):
        """Register a callback for trade events."""
        self._on_trade_callbacks.append(callback)
    
    def on_message(self, callback: Callable[[dict], None]):
        """Register a callback for message events."""
        self._on_message_callbacks.append(callback)
    
    def reset(self):
        """Reset the replay engine to initial state."""
        self.lob.clear()
        self.current_time = 0.0
        self.current_datetime = None
        self.message_queue.clear()
        self.trade_log.clear()
        self.message_count = 0
        self.total_messages = 0
        self.injected_orders.clear()
        self.injected_trades.clear()
    
    @property
    def is_complete(self) -> bool:
        """Check if all messages have been processed."""
        return len(self.message_queue) == 0
    
    @property
    def remaining_messages(self) -> int:
        """Number of messages left to process."""
        return len(self.message_queue)
    
    def __repr__(self) -> str:
        return (
            f"ReplayEngine(processed={self.message_count}, "
            f"remaining={self.remaining_messages}, "
            f"trades={len(self.trade_log)})"
        )
