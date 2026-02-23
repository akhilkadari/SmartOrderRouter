from collections import deque
from typing import Optional
from src.orderbook.order import Order


class PriceLevel:
    """
    Represents a single price level in the order book.
    Contains a FIFO queue of orders at this price.
    """
    
    def __init__(self, price: float):
        self.price = price
        self.orders: deque[Order] = deque()
        self.total_volume = 0
    
    def add_order(self, order: Order):
        """Add an order to the back of the queue."""
        self.orders.append(order)
        self.total_volume += order.remaining_qty
    
    def remove_order(self, order_id: str) -> Optional[Order]:
        """Remove an order by ID. Returns the order if found, None otherwise."""
        for i, order in enumerate(self.orders):
            if order.order_id == order_id:
                self.orders.remove(order)
                self.total_volume -= order.remaining_qty
                return order
        return None
    
    def modify_order_quantity(self, order_id: str, new_remaining_qty: int) -> bool:
        """
        Modify the remaining quantity of an order.
        If increasing, the order loses time priority (moved to back of queue).
        If decreasing, the order keeps its priority.
        """
        for order in self.orders:
            if order.order_id == order_id:
                old_qty = order.remaining_qty
                
                if new_remaining_qty > old_qty:
                    # Increasing quantity - lose time priority
                    self.orders.remove(order)
                    order.remaining_qty = new_remaining_qty
                    self.orders.append(order)
                    self.total_volume += (new_remaining_qty - old_qty)
                else:
                    # Decreasing quantity - keep priority
                    order.remaining_qty = new_remaining_qty
                    self.total_volume -= (old_qty - new_remaining_qty)
                
                return True
        return False

    def match(self, quantity: int) -> list[tuple[Order, int]]:
        """
        Match an incoming order against this price level.
        Returns list of (resting_order, fill_quantity) tuples.
        Removes fully filled orders from the queue.
        """
        fills = []
        remaining = quantity 

        while remaining > 0 and self.orders:
            order = self.orders[0]
            fill_qty = min(remaining, order.remaining_qty)
            fills.append((order, fill_qty))

            remaining -= fill_qty
            self.total_volume -= fill_qty
            order.remaining_qty -= fill_qty

            if order.remaining_qty == 0:
                self.orders.popleft()

        return fills
    
    def peek_front(self) -> Optional[Order]:
        """Return the first order without removing it."""
        return self.orders[0] if self.orders else None
    
    @property
    def order_count(self) -> int:
        return len(self.orders)
    
    def __len__(self) -> int:
        return len(self.orders)
    
    def __bool__(self) -> bool:
        return len(self.orders) > 0