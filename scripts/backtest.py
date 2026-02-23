#!/usr/bin/env python3
"""
Backtesting script for execution strategies.

Usage:
    python scripts/backtest.py --simulations 10 --order-sizes 1000 5000 10000
    python scripts/backtest.py --strategies TWAP VWAP --save-results results/backtest.csv
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from src.evaluation.backtester import StrategyBacktester, BacktestConfig, run_quick_backtest


def parse_args():
    parser = argparse.ArgumentParser(description='Backtest execution strategies')
    
    # Strategy selection
    parser.add_argument('--strategies', nargs='+', default=['TWAP', 'VWAP'],
                       help='Strategies to test')
    
    # Order parameters
    parser.add_argument('--order-sizes', nargs='+', type=int, default=[1000, 5000, 10000],
                       help='Order sizes to test')
    parser.add_argument('--side', type=str, default='buy', choices=['buy', 'sell'],
                       help='Order side')
    
    # Simulation parameters
    parser.add_argument('--simulations', type=int, default=10,
                       help='Number of simulations per configuration')
    parser.add_argument('--execution-window', type=float, default=3600.0,
                       help='Execution window in seconds')
    
    # Output
    parser.add_argument('--save-results', type=str, default=None,
                       help='Path to save results CSV')
    parser.add_argument('--verbose', action='store_true',
                       help='Print detailed output')
    
    # Quick mode
    parser.add_argument('--quick', action='store_true',
                       help='Run quick backtest with defaults')
    
    # Reproducibility
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("="*60)
    print("Smart Order Router - Backtesting")
    print("="*60)
    
    if args.quick:
        print("Running quick backtest...")
        results_df = run_quick_backtest(
            n_simulations=5,
            order_sizes=[1000, 5000]
        )
    else:
        print(f"Strategies: {args.strategies}")
        print(f"Order sizes: {args.order_sizes}")
        print(f"Simulations: {args.simulations}")
        print(f"Execution window: {args.execution_window}s")
        print("="*60)
        
        config = BacktestConfig(
            order_sizes=args.order_sizes,
            side=args.side,
            execution_window_seconds=args.execution_window,
            strategy_names=args.strategies,
            n_simulations=args.simulations,
            random_seed=args.seed,
        )
        
        backtester = StrategyBacktester(config)
        results_df = backtester.run_full_backtest(use_synthetic=True)
        
        print("\n" + "="*60)
        print("SUMMARY STATISTICS")
        print("="*60)
        print(backtester.get_summary_statistics())
        
        print("\n" + "="*60)
        print("STRATEGY COMPARISON")
        print("="*60)
        print(backtester.compare_strategies())
    
    if args.save_results:
        results_df.to_csv(args.save_results, index=False)
        print(f"\nResults saved to: {args.save_results}")
    
    return results_df


if __name__ == '__main__':
    main()
