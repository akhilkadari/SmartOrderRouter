# Smart Order Router Simulator

A reinforcement learning-based smart order routing simulator that optimizes execution of large orders across venues to minimize market impact, slippage, and transaction costs.

## 🎯 Project Overview

This simulator addresses the core problem institutional traders face: **How to execute a large order without moving the market against yourself?**

The system includes:
- **Limit Order Book (LOB) Simulator** - Realistic order book mechanics with price-time priority
- **Historical Data Replay** - Feed historical LOBSTER-format data through the simulator
- **Cost Models** - Almgren-Chriss market impact model and transaction cost analysis
- **Baseline Strategies** - TWAP and VWAP implementations
- **RL Agents** - DQN and PPO agents that learn optimal execution policies
- **Evaluation Framework** - Comprehensive backtesting and strategy comparison

## 📁 Project Structure

```
SmartOrderRouter/
├── config/
│   └── config.yaml              # Hyperparameters and settings
├── data/                        # Data directory (LOBSTER format)
├── models/                      # Saved trained agents
├── scripts/
│   ├── train.py                 # Train RL agents
│   ├── evaluate.py              # Evaluate and compare strategies
│   ├── backtest.py              # Run backtests
│   └── generate_data.py         # Generate synthetic data
├── src/
│   ├── orderbook/
│   │   ├── order.py             # Order data structure
│   │   ├── price_level.py       # Price level with FIFO queue
│   │   ├── lob.py               # Limit Order Book
│   │   ├── matching_engine.py   # Order matching logic
│   │   └── trade.py             # Trade records
│   ├── data/
│   │   ├── loader.py            # LOBSTER data loader
│   │   └── replay.py            # Historical replay engine
│   ├── costs/
│   │   ├── impact_model.py      # Market impact models
│   │   └── transaction_costs.py # Fee and cost models
│   ├── strategies/
│   │   ├── base.py              # Base strategy class
│   │   ├── twap.py              # Time-Weighted Average Price
│   │   └── vwap.py              # Volume-Weighted Average Price
│   ├── environment/
│   │   └── trading_env.py       # Gym-compatible RL environment
│   ├── agents/
│   │   ├── dqn.py               # Deep Q-Network agent
│   │   └── ppo.py               # Proximal Policy Optimization agent
│   ├── evaluation/
│   │   ├── metrics.py           # Execution quality metrics
│   │   ├── backtester.py        # Backtesting framework
│   │   └── evaluator.py         # Agent evaluation
│   └── visualization/
│       └── visualizer.py        # Plotting utilities
├── tests/                       # Unit tests
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Generate Synthetic Data

```bash
python scripts/generate_data.py --output data/synthetic --messages 50000
```

### Train an RL Agent

```bash
# Train DQN agent
python scripts/train.py --agent dqn --episodes 1000 --save-path models/dqn_agent.pt

# Train PPO agent
python scripts/train.py --agent ppo --episodes 2000 --save-path models/ppo_agent.pt
```

### Evaluate Strategies

```bash
# Compare trained agent against baselines
python scripts/evaluate.py --agent-path models/dqn_agent.pt --agent-type dqn --plot

# Evaluate baselines only
python scripts/evaluate.py --baselines-only --episodes 100
```

### Run Backtests

```bash
# Quick backtest with defaults
python scripts/backtest.py --quick

# Full backtest
python scripts/backtest.py --strategies TWAP VWAP --order-sizes 1000 5000 10000 --simulations 10
```

## 📊 Key Concepts

### State Space (RL Environment)
- Order book features (bid/ask prices and volumes at multiple levels)
- Time remaining (fraction of execution window)
- Inventory remaining (fraction of order unfilled)
- Recent price returns
- Spread and book imbalance
- Volatility estimate

### Action Space
- **Discrete**: Execute 0%, 10%, 20%, ..., 100% of remaining quantity
- **Continuous**: Execute any fraction [0, 1] of remaining quantity

### Reward Function
```
R = -execution_cost - market_impact_penalty - inventory_holding_penalty
```

## 📈 Metrics

| Metric | Description |
|--------|-------------|
| **Implementation Shortfall** | Difference between decision price and execution VWAP |
| **VWAP Slippage** | Difference between execution VWAP and market VWAP |
| **Participation Rate** | Your volume / Market volume |
| **Fill Rate** | Executed quantity / Total order quantity |

## 🧪 Example Usage

### Using the Order Book

```python
from src.orderbook import LimitOrderBook, Order

# Create order book
lob = LimitOrderBook()

# Add a buy limit order
buy_order = Order.create_limit_order(
    side='buy',
    price=100.00,
    quantity=100
)
trades = lob.add_order(buy_order)

# Check best prices
print(f"Best Bid: {lob.best_bid}")
print(f"Best Ask: {lob.best_ask}")
print(f"Spread: {lob.spread}")
```

### Training Custom Agent

```python
from src.environment import TradingEnv, ExecutionEnvConfig
from src.agents import DQNAgent, DQNConfig

# Configure environment
env_config = ExecutionEnvConfig(
    total_quantity=10000,
    side='buy',
    max_steps=100
)
env = TradingEnv(env_config)

# Create agent
agent = DQNAgent(
    obs_dim=env.observation_space.shape[0],
    n_actions=env.action_space.n
)

# Training loop
for episode in range(1000):
    state, _ = env.reset()
    done = False
    
    while not done:
        action = agent.select_action(state)
        next_state, reward, terminated, truncated, info = env.step(action)
        agent.store_transition(state, action, reward, next_state, terminated or truncated)
        agent.train_step()
        state = next_state
        done = terminated or truncated
```

## 📚 References

- Almgren, R., & Chriss, N. (2001). Optimal execution of portfolio transactions
- Kissell, R., & Glantz, M. (2003). Optimal Trading Strategies
- Harris, L. (2003). Trading and Exchanges
- Sutton, R., & Barto, A. (2018). Reinforcement Learning: An Introduction

## 📝 License

MIT License
