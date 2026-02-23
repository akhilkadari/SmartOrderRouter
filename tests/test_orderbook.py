"""
Tests for the Limit Order Book implementation.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from src.orderbook.order import Order
from src.orderbook.price_level import PriceLevel
from src.orderbook.lob import LimitOrderBook
from src.orderbook.trade import Trade


class TestOrder:
    """Tests for the Order class."""
    
    def test_create_limit_order(self):
        order = Order.create_limit_order(
            side='buy',
            price=100.0,
            quantity=100
        )
        
        assert order.side == 'buy'
        assert order.price == 100.0
        assert order.quantity == 100
        assert order.remaining_qty == 100
        assert order.order_type == 'limit'
        assert not order.is_filled
    
    def test_create_market_order(self):
        order = Order.create_market_order(
            side='sell',
            quantity=500
        )
        
        assert order.side == 'sell'
        assert order.price is None
        assert order.quantity == 500
        assert order.order_type == 'market'
    
    def test_invalid_side(self):
        with pytest.raises(ValueError):
            Order(
                order_id='1',
                timestamp=0.0,
                side='invalid',
                price=100.0,
                quantity=100,
                order_type='limit',
                remaining_qty=100
            )
    
    def test_limit_order_requires_price(self):
        with pytest.raises(ValueError):
            Order(
                order_id='1',
                timestamp=0.0,
                side='buy',
                price=None,
                quantity=100,
                order_type='limit',
                remaining_qty=100
            )


class TestPriceLevel:
    """Tests for the PriceLevel class."""
    
    def test_add_order(self):
        level = PriceLevel(100.0)
        order = Order.create_limit_order('buy', 100.0, 100)
        
        level.add_order(order)
        
        assert level.total_volume == 100
        assert len(level) == 1
    
    def test_remove_order(self):
        level = PriceLevel(100.0)
        order = Order.create_limit_order('buy', 100.0, 100, order_id='test1')
        
        level.add_order(order)
        removed = level.remove_order('test1')
        
        assert removed == order
        assert level.total_volume == 0
        assert len(level) == 0
    
    def test_match_partial(self):
        level = PriceLevel(100.0)
        order = Order.create_limit_order('buy', 100.0, 100)
        level.add_order(order)
        
        fills = level.match(50)
        
        assert len(fills) == 1
        assert fills[0][1] == 50  # Fill quantity
        assert level.total_volume == 50
        assert order.remaining_qty == 50
    
    def test_match_full(self):
        level = PriceLevel(100.0)
        order = Order.create_limit_order('buy', 100.0, 100)
        level.add_order(order)
        
        fills = level.match(100)
        
        assert len(fills) == 1
        assert fills[0][1] == 100
        assert level.total_volume == 0
        assert len(level) == 0
    
    def test_fifo_priority(self):
        level = PriceLevel(100.0)
        order1 = Order.create_limit_order('buy', 100.0, 100, timestamp=1.0, order_id='1')
        order2 = Order.create_limit_order('buy', 100.0, 100, timestamp=2.0, order_id='2')
        
        level.add_order(order1)
        level.add_order(order2)
        
        fills = level.match(150)
        
        # First order should be filled completely
        assert fills[0][0].order_id == '1'
        assert fills[0][1] == 100
        
        # Second order should be partially filled
        assert fills[1][0].order_id == '2'
        assert fills[1][1] == 50


class TestLimitOrderBook:
    """Tests for the LimitOrderBook class."""
    
    def test_add_limit_order_to_empty_book(self):
        lob = LimitOrderBook()
        order = Order.create_limit_order('buy', 100.0, 100)
        
        trades = lob.add_order(order)
        
        assert len(trades) == 0
        assert lob.best_bid == 100.0
        assert lob.best_ask is None
    
    def test_add_order_both_sides(self):
        lob = LimitOrderBook()
        
        buy = Order.create_limit_order('buy', 100.0, 100)
        sell = Order.create_limit_order('sell', 100.05, 100)
        
        lob.add_order(buy)
        lob.add_order(sell)
        
        assert lob.best_bid == 100.0
        assert lob.best_ask == 100.05
        assert lob.spread == 0.05
        assert lob.mid_price == 100.025
    
    def test_matching_buy_order(self):
        lob = LimitOrderBook()
        
        # Add sell order
        sell = Order.create_limit_order('sell', 100.05, 100, order_id='sell1')
        lob.add_order(sell)
        
        # Add marketable buy order
        buy = Order.create_limit_order('buy', 100.10, 50, order_id='buy1')
        trades = lob.add_order(buy)
        
        assert len(trades) == 1
        assert trades[0].quantity == 50
        assert trades[0].price == 100.05  # Trades at resting order's price
        assert trades[0].buyer_order_id == 'buy1'
        assert trades[0].seller_order_id == 'sell1'
    
    def test_matching_sell_order(self):
        lob = LimitOrderBook()
        
        # Add buy order
        buy = Order.create_limit_order('buy', 100.00, 100, order_id='buy1')
        lob.add_order(buy)
        
        # Add marketable sell order
        sell = Order.create_limit_order('sell', 99.95, 50, order_id='sell1')
        trades = lob.add_order(sell)
        
        assert len(trades) == 1
        assert trades[0].quantity == 50
        assert trades[0].price == 100.00  # Trades at resting order's price
    
    def test_market_order_execution(self):
        lob = LimitOrderBook()
        
        # Add multiple sell levels
        lob.add_order(Order.create_limit_order('sell', 100.05, 50))
        lob.add_order(Order.create_limit_order('sell', 100.10, 50))
        
        # Market buy
        buy = Order.create_market_order('buy', 75)
        trades = lob.add_order(buy)
        
        assert len(trades) == 2
        assert trades[0].price == 100.05
        assert trades[0].quantity == 50
        assert trades[1].price == 100.10
        assert trades[1].quantity == 25
    
    def test_cancel_order(self):
        lob = LimitOrderBook()
        order = Order.create_limit_order('buy', 100.0, 100, order_id='test1')
        
        lob.add_order(order)
        assert lob.best_bid == 100.0
        
        result = lob.cancel_order('test1')
        
        assert result is True
        assert lob.best_bid is None
    
    def test_get_depth(self):
        lob = LimitOrderBook()
        
        lob.add_order(Order.create_limit_order('buy', 100.00, 100))
        lob.add_order(Order.create_limit_order('buy', 99.95, 200))
        lob.add_order(Order.create_limit_order('sell', 100.05, 150))
        
        bid_depth = lob.get_depth('buy', 5)
        ask_depth = lob.get_depth('sell', 5)
        
        assert len(bid_depth) == 2
        assert bid_depth[0] == (100.00, 100)  # Best bid first
        assert bid_depth[1] == (99.95, 200)
        
        assert len(ask_depth) == 1
        assert ask_depth[0] == (100.05, 150)
    
    def test_book_imbalance(self):
        lob = LimitOrderBook()
        
        # More bids than asks
        lob.add_order(Order.create_limit_order('buy', 100.00, 1000))
        lob.add_order(Order.create_limit_order('sell', 100.05, 100))
        
        imbalance = lob.get_book_imbalance()
        
        # (1000 - 100) / (1000 + 100) ≈ 0.818
        assert imbalance > 0.8


class TestTrade:
    """Tests for the Trade class."""
    
    def test_create_trade(self):
        trade = Trade(
            price=100.0,
            quantity=100,
            buyer_order_id='buyer1',
            seller_order_id='seller1',
            timestamp=1234567890.0,
            aggressor_side='buy'
        )
        
        assert trade.price == 100.0
        assert trade.quantity == 100
        assert trade.notional_value == 10000.0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
