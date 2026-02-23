#!/usr/bin/env python3
"""
Generate synthetic order book data for testing.

Usage:
    python scripts/generate_data.py --output data/synthetic --messages 50000
    python scripts/generate_data.py --symbol AAPL --date 2024-01-15
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.loader import SyntheticDataGenerator


def parse_args():
    parser = argparse.ArgumentParser(description='Generate synthetic LOB data')
    
    parser.add_argument('--output', type=str, default='data/synthetic',
                       help='Output directory')
    parser.add_argument('--symbol', type=str, default='SYNTH',
                       help='Symbol name')
    parser.add_argument('--date', type=str, default='2024-01-15',
                       help='Date string for filename')
    parser.add_argument('--messages', type=int, default=50000,
                       help='Number of messages to generate')
    parser.add_argument('--mid-price', type=float, default=100.0,
                       help='Initial mid price')
    parser.add_argument('--volatility', type=float, default=0.0002,
                       help='Price volatility')
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed for reproducibility')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("="*60)
    print("Synthetic Data Generator")
    print("="*60)
    print(f"Symbol: {args.symbol}")
    print(f"Date: {args.date}")
    print(f"Messages: {args.messages:,}")
    print(f"Initial Price: ${args.mid_price:.2f}")
    print(f"Volatility: {args.volatility}")
    print("="*60)
    
    generator = SyntheticDataGenerator(
        symbol=args.symbol,
        initial_mid_price=args.mid_price,
        volatility=args.volatility,
        seed=args.seed
    )
    
    output_path = generator.generate_and_save(
        output_dir=args.output,
        date=args.date,
        n_messages=args.messages
    )
    
    print(f"\nData saved to: {output_path}")
    print(f"  Message file: {args.symbol}_{args.date}_message.csv")
    print(f"  Orderbook file: {args.symbol}_{args.date}_orderbook.csv")


if __name__ == '__main__':
    main()
