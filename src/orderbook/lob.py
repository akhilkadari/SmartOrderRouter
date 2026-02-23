from sortedcontainers import SortedDict
from typing import Optional
from src.orderbook.price_level import PriceLevel
from src.orderbook.order import Order
from src.orderbook.trade import Trade


class LimitOrderBook:
    """
    A Limit Order Book implementation using sorted dictionaries for efficient
    price level management.
    
    Bids (buy orders) are sorted high-to-low (best bid = highest price)
    Asks (sell orders) are sorted low-to-high (best ask = lowest price)
    """
    
    def __init__(self):
        self.bids: SortedDict[float, PriceLevel] = SortedDict()
        self.asks: SortedDict[float, PriceLevel] = SortedDict()
        self.orders: dict[str, Order] = {}
        self._trade_counter = 0
    
    def add_order(self, order: Order) -> list[Trade]:
        """
        Add an order to the book.
        If the order is marketable (can execute immediately), match it first.
        Any remaining quantity is added to the book (for limit orders).
        Returns list of trades that occurred.
        """
        trades = []
        
        if order.order_type == 'market':
            trades = self._execute_market_order(order)
        else:
            trades = self._execute_limit_order(order)
        
        return trades
    
    def _execute_market_order(self, order: Order) -> list[Trade]:
        """Execute a market order - matches against best available prices."""
        trades = []
        
        if order.side == 'buy':
            while order.remaining_qty > 0 and self.asks:
                best_ask_price = self.asks.keys()[0]
                price_level = self.asks[best_ask_price]
                fills = price_level.match(order.remaining_qty)
                
                for matched_order, fill_qty in fills:
                    trade = self._create_trade(
                        buyer_order_id=order.order_id,
                        seller_order_id=matched_order.order_id,
                        price=best_ask_price,
                        quantity=fill_qty,
                        timestamp=order.timestamp,
                        aggressor_side='buy'
                    )
                    trades.append(trade)
                    order.remaining_qty -= fill_qty
                    
                    if matched_order.remaining_qty == 0:
                        del self.orders[matched_order.order_id]
                
                if price_level.total_volume == 0:
                    del self.asks[best_ask_price]
        else:
            while order.remaining_qty > 0 and self.bids:
                best_bid_price = self.bids.keys()[-1]  # Highest bid
                price_level = self.bids[best_bid_price]
                fills = price_level.match(order.remaining_qty)
                
                for matched_order, fill_qty in fills:
                    trade = self._create_trade(
                        buyer_order_id=matched_order.order_id,
                        seller_order_id=order.order_id,
                        price=best_bid_price,
                        quantity=fill_qty,
                        timestamp=order.timestamp,
                        aggressor_side='sell'
                    )
                    trades.append(trade)
                    order.remaining_qty -= fill_qty
                    
                    if matched_order.remaining_qty == 0:
                        del self.orders[matched_order.order_id]
                
                if price_level.total_volume == 0:
                    del self.bids[best_bid_price]
        
        return trades
    
    def _execute_limit_order(self, order: Order) -> list[Trade]:
        """Execute a limit order - matches if marketable, then adds remainder to book."""
        trades = []
        
        if order.side == 'buy':
            # Match against asks while our price >= best ask
            while order.remaining_qty > 0 and self.asks:
                best_ask_price = self.asks.keys()[0]
                
                if best_ask_price > order.price:
                    break  # Too expensive, stop matching
                
                price_level = self.asks[best_ask_price]
                fills = price_level.match(order.remaining_qty)
                
                for matched_order, fill_qty in fills:
                    trade = self._create_trade(
                        buyer_order_id=order.order_id,
                        seller_order_id=matched_order.order_id,
                        price=best_ask_price,
                        quantity=fill_qty,
                        timestamp=order.timestamp,
                        aggressor_side='buy'
                    )
                    trades.append(trade)
                    order.remaining_qty -= fill_qty
                    
                    if matched_order.remaining_qty == 0:
                        del self.orders[matched_order.order_id]
                
                if price_level.total_volume == 0:
                    del self.asks[best_ask_price]
            
            # Add remainder to bids
            if order.remaining_qty > 0:
                self._add_to_bids(order)
        else:
            # Match against bids while our price <= best bid
            while order.remaining_qty > 0 and self.bids:
                best_bid_price = self.bids.keys()[-1]  # Highest bid
                
                if best_bid_price < order.price:
                    break  # Too cheap, stop matching
                
                price_level = self.bids[best_bid_price]
                fills = price_level.match(order.remaining_qty)
                
                for matched_order, fill_qty in fills:
                    trade = self._create_trade(
                        buyer_order_id=matched_order.order_id,
                        seller_order_id=order.order_id,
                        price=best_bid_price,
                        quantity=fill_qty,
                        timestamp=order.timestamp,
                        aggressor_side='sell'
                    )
                    trades.append(trade)
                    order.remaining_qty -= fill_qty
                    
                    if matched_order.remaining_qty == 0:
                        del self.orders[matched_order.order_id]
                
                if price_level.total_volume == 0:
                    del self.bids[best_bid_price]
            
            # Add remainder to asks
            if order.remaining_qty > 0:
                self._add_to_asks(order)
        
        return trades
    
    def _add_to_bids(self, order: Order):
        """Add an order to the bids side."""
        if order.price not in self.bids:
            self.bids[order.price] = PriceLevel(order.price)
        self.bids[order.price].add_order(order)
        self.orders[order.order_id] = order
    
    def _add_to_asks(self, order: Order):
        """Add an order to the asks side."""
        if order.price not in self.asks:
            self.asks[order.price] = PriceLevel(order.price)
        self.asks[order.price].add_order(order)
        self.orders[order.order_id] = order
    
    def _create_trade(
        self,
        buyer_order_id: str,
        seller_order_id: str,
        price: float,
        quantity: int,
        timestamp: float,
        aggressor_side: str
    ) -> Trade:
        """Create a trade record."""
        self._trade_counter += 1
        return Trade(
            trade_id=f"T{self._trade_counter:08d}",
            timestamp=timestamp,
            price=price,
            quantity=quantity,
            buyer_order_id=buyer_order_id,
            seller_order_id=seller_order_id,
            aggressor_side=aggressor_side
        )
    
    def cancel_order(self, order_id: str) -> bool:
        """
        Remove an order from the book by ID.
        Returns True if found and cancelled, False otherwise.
        """
        order = self.orders.get(order_id)
        if order is None:
            return False
        
        if order.side == 'buy':
            price_level = self.bids.get(order.price)
            if price_level:
                price_level.remove_order(order_id)
                if price_level.total_volume == 0:
                    del self.bids[order.price]
        else:
            price_level = self.asks.get(order.price)
            if price_level:
                price_level.remove_order(order_id)
                if price_level.total_volume == 0:
                    del self.asks[order.price]
        
        del self.orders[order_id]
        return True
    
    def modify_order(self, order_id: str, new_quantity: int) -> bool:
        """
        Modify the remaining quantity of an existing order.
        If increasing quantity, order loses time priority.
        If decreasing, order keeps priority.
        Returns True if found and modified, False otherwise.
        """
        order = self.orders.get(order_id)
        if order is None:
            return False
        
        if order.side == 'buy':
            price_level = self.bids.get(order.price)
        else:
            price_level = self.asks.get(order.price)
        
        if price_level is None:
            return False
        
        return price_level.modify_order_quantity(order_id, new_quantity)
    
    @property
    def best_bid(self) -> Optional[float]:
        """Highest buy price, or None if no bids."""
        if self.bids:
            return self.bids.keys()[-1]
        return None
    
    @property
    def best_ask(self) -> Optional[float]:
        """Lowest sell price, or None if no asks."""
        if self.asks:
            return self.asks.keys()[0]
        return None
    
    @property
    def mid_price(self) -> Optional[float]:
        """Mid-point between best bid and best ask."""
        if self.best_bid is not None and self.best_ask is not None:
            return (self.best_bid + self.best_ask) / 2
        return None
    
    @property
    def spread(self) -> Optional[float]:
        """Difference between best ask and best bid."""
        if self.best_bid is not None and self.best_ask is not None:
            return self.best_ask - self.best_bid
        return None
    
    @property
    def spread_bps(self) -> Optional[float]:
        """Spread in basis points relative to mid price."""
        if self.spread is not None and self.mid_price:
            return (self.spread / self.mid_price) * 10000
        return None
    
    def get_depth(self, side: str, levels: int = 5) -> list[tuple[float, int]]:
        """
        Get the top N price levels for a side.
        Returns list of (price, total_volume) tuples.
        """
        if side == 'buy':
            # Bids: return from highest to lowest price
            result = []
            for price in reversed(self.bids.keys()):
                if len(result) >= levels:
                    break
                result.append((price, self.bids[price].total_volume))
            return result
        else:
            # Asks: return from lowest to highest price
            result = []
            for price in self.asks.keys():
                if len(result) >= levels:
                    break
                result.append((price, self.asks[price].total_volume))
            return result
    
    def get_volume_at_price(self, side: str, price: float) -> int:
        """Get total volume at a specific price level."""
        if side == 'buy':
            level = self.bids.get(price)
        else:
            level = self.asks.get(price)
        return level.total_volume if level else 0
    
    def get_total_depth(self, side: str, price_limit: Optional[float] = None) -> int:
        """
        Get total volume on one side of the book.
        Optionally limit to prices at or better than price_limit.
        """
        if side == 'buy':
            total = 0
            for p, level in self.bids.items():
                if price_limit is None or p >= price_limit:
                    total += level.total_volume
            return total
        else:
            total = 0
            for p, level in self.asks.items():
                if price_limit is None or p <= price_limit:
                    total += level.total_volume
            return total
    
    def get_book_imbalance(self, levels: int = 5) -> float:
        """
        Calculate order book imbalance.
        Returns value between -1 (all asks) and 1 (all bids).
        """
        bid_depth = self.get_depth('buy', levels)
        ask_depth = self.get_depth('sell', levels)
        
        bid_volume = sum(vol for _, vol in bid_depth)
        ask_volume = sum(vol for _, vol in ask_depth)
        
        total = bid_volume + ask_volume
        if total == 0:
            return 0.0
        
        return (bid_volume - ask_volume) / total
    
    def get_snapshot(self) -> dict:
        """Get a complete snapshot of the current book state."""
        return {
            'best_bid': self.best_bid,
            'best_ask': self.best_ask,
            'mid_price': self.mid_price,
            'spread': self.spread,
            'spread_bps': self.spread_bps,
            'bid_depth': self.get_depth('buy', 10),
            'ask_depth': self.get_depth('sell', 10),
            'imbalance': self.get_book_imbalance(),
            'total_bid_volume': self.get_total_depth('buy'),
            'total_ask_volume': self.get_total_depth('sell'),
            'order_count': len(self.orders)
        }
    
    def clear(self):
        """Clear the entire order book."""
        self.bids.clear()
        self.asks.clear()
        self.orders.clear()
        self._trade_counter = 0
    
    def __repr__(self) -> str:
        return (
            f"LimitOrderBook(bid={self.best_bid}, ask={self.best_ask}, "
            f"spread={self.spread}, orders={len(self.orders)})"
        )
