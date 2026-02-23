import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional
import random


class LOBSTERLoader:
    """
    Data loader for LOBSTER format order book data.
    
    LOBSTER provides two files per trading day:
    - Message file: Order events (new, cancel, execute)
    - Orderbook file: Book snapshots after each message
    """

    MSG_NEW_ORDER = 1
    MSG_PARTIAL_CANCEL = 2
    MSG_FULL_CANCEL = 3
    MSG_EXECUTION_VISIBLE = 4
    MSG_EXECUTION_HIDDEN = 5
    MSG_TRADING_HALT = 7

    def __init__(self, data_dir: str, symbol: str, date: str):
        self.data_dir = Path(data_dir)
        self.symbol = symbol
        self.date = date

        self.message_file = self.data_dir / f"{symbol}_{date}_message.csv"
        self.orderbook_file = self.data_dir / f"{symbol}_{date}_orderbook.csv"
        
        self.trading_date = datetime.strptime(date, "%Y-%m-%d")
        
        self._messages_cache: Optional[pd.DataFrame] = None
        self._snapshots_cache: Optional[pd.DataFrame] = None

    def load_messages(self, use_cache: bool = True) -> pd.DataFrame:
        """
        Load and parse message file.
        
        Returns DataFrame with columns:
        - timestamp: datetime of the event
        - type: message type (1-7)
        - order_id: unique order identifier
        - size: order size
        - price: order price (in dollars)
        - direction: 1 (buy) or -1 (sell)
        - side: 'buy' or 'sell'
        - type_name: human-readable message type
        """
        if use_cache and self._messages_cache is not None:
            return self._messages_cache
        
        columns = ['timestamp', 'type', 'order_id', 'size', 'price', 'direction']
        df = pd.read_csv(self.message_file, names=columns)

        # Convert price from integer format (hundredths of cents) to dollars
        df['price'] = df['price'] / 10000

        # Convert timestamp (seconds since midnight) to datetime
        df['timestamp_raw'] = df['timestamp']  # Keep raw for calculations
        df['timestamp'] = df['timestamp'].apply(self._seconds_to_datetime)

        # Map direction to side
        df['side'] = df['direction'].map({1: 'buy', -1: 'sell'})

        # Add human-readable type names
        df['type_name'] = df['type'].map({
            1: 'new_order',
            2: 'partial_cancel',
            3: 'full_cancel',
            4: 'execution_visible',
            5: 'execution_hidden',
            7: 'trading_halt'
        })
        
        self._messages_cache = df
        return df

    def load_orderbook_snapshots(self, levels: int = 10, use_cache: bool = True) -> pd.DataFrame:
        """
        Load orderbook snapshots.
        
        Each row represents the state of the book after the corresponding message.
        Columns: ask_price_1, ask_size_1, bid_price_1, bid_size_1, ... for each level.
        """
        if use_cache and self._snapshots_cache is not None:
            return self._snapshots_cache
        
        columns = []
        for i in range(1, levels + 1):
            columns.extend([
                f'ask_price_{i}',
                f'ask_size_{i}',
                f'bid_price_{i}',
                f'bid_size_{i}'
            ])
        
        df = pd.read_csv(self.orderbook_file, names=columns)

        # Convert prices from integer format to dollars
        price_columns = [col for col in df.columns if 'price' in col]
        for col in price_columns:
            df[col] = df[col] / 10000

        self._snapshots_cache = df
        return df
    
    def load_combined(self, levels: int = 10) -> pd.DataFrame:
        """Load messages and snapshots combined into a single DataFrame."""
        messages = self.load_messages()
        snapshots = self.load_orderbook_snapshots(levels=levels)

        if len(messages) != len(snapshots):
            raise ValueError(
                f"Message count ({len(messages)}) != snapshot count ({len(snapshots)})"
            )
        
        combined = pd.concat([messages.reset_index(drop=True), 
                             snapshots.reset_index(drop=True)], axis=1)
        return combined

    def _seconds_to_datetime(self, seconds: float) -> datetime:
        """Convert seconds since midnight to datetime."""
        return self.trading_date + timedelta(seconds=seconds)
    
    def get_messages_by_type(self, msg_type: int) -> pd.DataFrame:
        """Filter messages by type."""
        messages = self.load_messages()
        return messages[messages['type'] == msg_type]

    def get_executions(self) -> pd.DataFrame:
        """Get all execution messages."""
        messages = self.load_messages()
        return messages[messages['type'].isin([
            self.MSG_EXECUTION_VISIBLE,
            self.MSG_EXECUTION_HIDDEN
        ])]
    
    def get_new_orders(self) -> pd.DataFrame:
        """Get all new order messages."""
        return self.get_messages_by_type(self.MSG_NEW_ORDER)
    
    def get_cancellations(self) -> pd.DataFrame:
        """Get all cancellation messages (partial and full)."""
        messages = self.load_messages()
        return messages[messages['type'].isin([
            self.MSG_PARTIAL_CANCEL,
            self.MSG_FULL_CANCEL
        ])]
    
    def get_summary(self) -> dict:
        """Get summary statistics for the trading day."""
        messages = self.load_messages()
        executions = self.get_executions()

        return {
            'symbol': self.symbol,
            'date': self.date,
            'total_messages': len(messages),
            'new_orders': len(messages[messages['type'] == self.MSG_NEW_ORDER]),
            'cancellations': len(messages[messages['type'].isin([
                self.MSG_PARTIAL_CANCEL, self.MSG_FULL_CANCEL
            ])]),
            'executions': len(executions),
            'total_volume': executions['size'].sum() if len(executions) > 0 else 0,
            'first_timestamp': messages['timestamp'].min(),
            'last_timestamp': messages['timestamp'].max(),
            'price_range': (
                messages[messages['price'] > 0]['price'].min(),
                messages[messages['price'] > 0]['price'].max()
            ) if len(messages[messages['price'] > 0]) > 0 else (None, None)
        }
    
    def clear_cache(self):
        """Clear cached data to free memory."""
        self._messages_cache = None
        self._snapshots_cache = None


class SyntheticDataGenerator:
    """
    Generate synthetic order book data for testing.
    Produces data in LOBSTER-compatible format.
    """
    
    def __init__(
        self,
        symbol: str = "SYNTH",
        initial_mid_price: float = 100.0,
        tick_size: float = 0.01,
        avg_spread_ticks: int = 3,
        volatility: float = 0.0002,
        seed: Optional[int] = None
    ):
        self.symbol = symbol
        self.initial_mid_price = initial_mid_price
        self.tick_size = tick_size
        self.avg_spread_ticks = avg_spread_ticks
        self.volatility = volatility
        
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
    
    def generate_messages(
        self,
        n_messages: int = 10000,
        start_time: float = 34200.0,  # 9:30 AM in seconds since midnight
        end_time: float = 57600.0      # 4:00 PM
    ) -> pd.DataFrame:
        """
        Generate synthetic order book messages.
        
        Message type probabilities:
        - 60% new orders
        - 25% cancellations
        - 15% executions (simulated as aggressive orders)
        """
        messages = []
        active_orders: dict[int, dict] = {}
        order_id = 1
        mid_price = self.initial_mid_price
        
        time_step = (end_time - start_time) / n_messages
        
        for i in range(n_messages):
            timestamp = start_time + i * time_step + random.uniform(0, time_step * 0.9)
            
            # Random walk for mid price
            mid_price *= (1 + np.random.normal(0, self.volatility))
            
            # Determine message type
            action = random.choices(
                ['new', 'cancel', 'execute'],
                weights=[0.6, 0.25, 0.15]
            )[0]
            
            if action == 'new' or len(active_orders) < 10:
                # New order
                side = random.choice(['buy', 'sell'])
                direction = 1 if side == 'buy' else -1
                
                # Price relative to mid
                spread_offset = random.randint(1, self.avg_spread_ticks * 2)
                if side == 'buy':
                    price = mid_price - spread_offset * self.tick_size
                else:
                    price = mid_price + spread_offset * self.tick_size
                
                price = round(price, 2)
                size = random.choice([100, 200, 300, 500, 1000])
                
                messages.append({
                    'timestamp': timestamp,
                    'type': 1,
                    'order_id': order_id,
                    'size': size,
                    'price': int(price * 10000),  # LOBSTER format
                    'direction': direction
                })
                
                active_orders[order_id] = {
                    'price': price,
                    'size': size,
                    'side': side,
                    'direction': direction
                }
                order_id += 1
                
            elif action == 'cancel' and active_orders:
                # Cancel existing order
                cancel_id = random.choice(list(active_orders.keys()))
                order = active_orders[cancel_id]
                
                if random.random() < 0.7:
                    # Full cancel
                    messages.append({
                        'timestamp': timestamp,
                        'type': 3,
                        'order_id': cancel_id,
                        'size': order['size'],
                        'price': int(order['price'] * 10000),
                        'direction': order['direction']
                    })
                    del active_orders[cancel_id]
                else:
                    # Partial cancel
                    new_size = order['size'] // 2
                    if new_size > 0:
                        messages.append({
                            'timestamp': timestamp,
                            'type': 2,
                            'order_id': cancel_id,
                            'size': new_size,
                            'price': int(order['price'] * 10000),
                            'direction': order['direction']
                        })
                        active_orders[cancel_id]['size'] = new_size
                        
            elif action == 'execute' and active_orders:
                # Execute against existing order
                exec_id = random.choice(list(active_orders.keys()))
                order = active_orders[exec_id]
                
                exec_size = min(order['size'], random.choice([100, 200, 300]))
                
                messages.append({
                    'timestamp': timestamp,
                    'type': 4,
                    'order_id': exec_id,
                    'size': exec_size,
                    'price': int(order['price'] * 10000),
                    'direction': order['direction']
                })
                
                active_orders[exec_id]['size'] -= exec_size
                if active_orders[exec_id]['size'] <= 0:
                    del active_orders[exec_id]
        
        df = pd.DataFrame(messages)
        return df
    
    def generate_and_save(
        self,
        output_dir: str,
        date: str,
        n_messages: int = 10000
    ) -> Path:
        """Generate synthetic data and save to files."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        messages = self.generate_messages(n_messages)
        
        # Save message file
        message_file = output_path / f"{self.symbol}_{date}_message.csv"
        messages.to_csv(message_file, index=False, header=False)
        
        # Generate corresponding orderbook snapshots (simplified)
        snapshots = self._generate_snapshots_from_messages(messages)
        orderbook_file = output_path / f"{self.symbol}_{date}_orderbook.csv"
        snapshots.to_csv(orderbook_file, index=False, header=False)
        
        return output_path
    
    def _generate_snapshots_from_messages(
        self,
        messages: pd.DataFrame,
        levels: int = 10
    ) -> pd.DataFrame:
        """Generate orderbook snapshots from message flow."""
        snapshots = []
        
        # Track current book state (simplified)
        bids: dict[float, int] = {}  # price -> volume
        asks: dict[float, int] = {}
        
        for _, msg in messages.iterrows():
            price = msg['price'] / 10000
            size = msg['size']
            direction = msg['direction']
            msg_type = msg['type']
            
            if msg_type == 1:  # New order
                if direction == 1:  # Buy
                    bids[price] = bids.get(price, 0) + size
                else:  # Sell
                    asks[price] = asks.get(price, 0) + size
                    
            elif msg_type in [2, 3]:  # Cancel
                if direction == 1:
                    if price in bids:
                        bids[price] = max(0, bids[price] - size)
                        if bids[price] == 0:
                            del bids[price]
                else:
                    if price in asks:
                        asks[price] = max(0, asks[price] - size)
                        if asks[price] == 0:
                            del asks[price]
                            
            elif msg_type in [4, 5]:  # Execution
                if direction == 1:
                    if price in bids:
                        bids[price] = max(0, bids[price] - size)
                        if bids[price] == 0:
                            del bids[price]
                else:
                    if price in asks:
                        asks[price] = max(0, asks[price] - size)
                        if asks[price] == 0:
                            del asks[price]
            
            # Create snapshot
            snapshot = {}
            
            # Sort asks ascending, bids descending
            sorted_asks = sorted(asks.items(), key=lambda x: x[0])
            sorted_bids = sorted(bids.items(), key=lambda x: x[0], reverse=True)
            
            for i in range(1, levels + 1):
                if i <= len(sorted_asks):
                    snapshot[f'ask_price_{i}'] = int(sorted_asks[i-1][0] * 10000)
                    snapshot[f'ask_size_{i}'] = sorted_asks[i-1][1]
                else:
                    snapshot[f'ask_price_{i}'] = 0
                    snapshot[f'ask_size_{i}'] = 0
                    
                if i <= len(sorted_bids):
                    snapshot[f'bid_price_{i}'] = int(sorted_bids[i-1][0] * 10000)
                    snapshot[f'bid_size_{i}'] = sorted_bids[i-1][1]
                else:
                    snapshot[f'bid_price_{i}'] = 0
                    snapshot[f'bid_size_{i}'] = 0
            
            snapshots.append(snapshot)
        
        # Reorder columns to match LOBSTER format
        columns = []
        for i in range(1, levels + 1):
            columns.extend([
                f'ask_price_{i}',
                f'ask_size_{i}',
                f'bid_price_{i}',
                f'bid_size_{i}'
            ])
        
        return pd.DataFrame(snapshots)[columns]
