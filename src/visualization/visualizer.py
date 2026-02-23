"""
Visualization Utilities for Smart Order Router

Provides plotting functions for:
- Order book visualization
- Execution trajectory analysis
- Training curves
- Strategy comparison
"""

import numpy as np
import pandas as pd
from typing import Optional, List, Dict, Any, Tuple
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.figure import Figure
from matplotlib.axes import Axes


def plot_order_book(
    bid_depth: List[Tuple[float, int]],
    ask_depth: List[Tuple[float, int]],
    title: str = "Order Book Depth",
    figsize: Tuple[int, int] = (12, 6),
    ax: Optional[Axes] = None,
) -> Figure:
    """
    Plot order book depth as a bar chart.
    
    Args:
        bid_depth: List of (price, volume) for bids
        ask_depth: List of (price, volume) for asks
        title: Plot title
        figsize: Figure size
        ax: Optional matplotlib axes
        
    Returns:
        matplotlib Figure
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()
    
    # Prepare data
    bid_prices = [p for p, _ in bid_depth]
    bid_volumes = [v for _, v in bid_depth]
    ask_prices = [p for p, _ in ask_depth]
    ask_volumes = [v for _, v in ask_depth]
    
    # Plot bids (green, pointing left)
    ax.barh(
        range(len(bid_prices)),
        [-v for v in bid_volumes],
        tick_label=[f"${p:.2f}" for p in bid_prices],
        color='green',
        alpha=0.7,
        label='Bids'
    )
    
    # Plot asks (red, pointing right)
    ax.barh(
        range(len(ask_prices)),
        ask_volumes,
        tick_label=[f"${p:.2f}" for p in ask_prices],
        color='red',
        alpha=0.7,
        label='Asks'
    )
    
    ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    ax.set_xlabel('Volume')
    ax.set_ylabel('Price Level')
    ax.set_title(title)
    ax.legend()
    
    plt.tight_layout()
    return fig


def plot_order_book_heatmap(
    snapshots: List[Dict],
    n_levels: int = 10,
    figsize: Tuple[int, int] = (14, 8),
) -> Figure:
    """
    Plot order book evolution as a heatmap.
    
    Args:
        snapshots: List of book state dicts with bid_depth and ask_depth
        n_levels: Number of price levels to show
        figsize: Figure size
        
    Returns:
        matplotlib Figure
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True)
    
    n_snapshots = len(snapshots)
    
    # Build volume matrices
    bid_matrix = np.zeros((n_levels, n_snapshots))
    ask_matrix = np.zeros((n_levels, n_snapshots))
    
    for i, snap in enumerate(snapshots):
        bid_depth = snap.get('bid_depth', [])
        ask_depth = snap.get('ask_depth', [])
        
        for j, (_, vol) in enumerate(bid_depth[:n_levels]):
            bid_matrix[j, i] = vol
        for j, (_, vol) in enumerate(ask_depth[:n_levels]):
            ask_matrix[j, i] = vol
    
    # Plot heatmaps
    im1 = ax1.imshow(
        ask_matrix,
        aspect='auto',
        cmap='Reds',
        origin='lower'
    )
    ax1.set_ylabel('Ask Level')
    ax1.set_title('Ask Side Volume Over Time')
    plt.colorbar(im1, ax=ax1, label='Volume')
    
    im2 = ax2.imshow(
        bid_matrix,
        aspect='auto',
        cmap='Greens',
        origin='lower'
    )
    ax2.set_ylabel('Bid Level')
    ax2.set_xlabel('Time Step')
    ax2.set_title('Bid Side Volume Over Time')
    plt.colorbar(im2, ax=ax2, label='Volume')
    
    plt.tight_layout()
    return fig


def plot_execution_trajectory(
    execution_times: List[float],
    execution_prices: List[float],
    execution_quantities: List[int],
    market_prices: Optional[List[float]] = None,
    arrival_price: Optional[float] = None,
    vwap: Optional[float] = None,
    title: str = "Execution Trajectory",
    figsize: Tuple[int, int] = (14, 8),
) -> Figure:
    """
    Plot execution trajectory overlaid on market prices.
    
    Args:
        execution_times: Timestamps of executions
        execution_prices: Prices of executions
        execution_quantities: Quantities of executions
        market_prices: Optional market price series
        arrival_price: Optional arrival price benchmark
        vwap: Optional VWAP benchmark
        title: Plot title
        figsize: Figure size
        
    Returns:
        matplotlib Figure
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, height_ratios=[2, 1])
    
    # Price trajectory
    ax1.scatter(
        execution_times,
        execution_prices,
        s=[q/10 for q in execution_quantities],  # Size by quantity
        c='blue',
        alpha=0.6,
        label='Executions',
        zorder=5
    )
    
    if market_prices is not None:
        ax1.plot(
            range(len(market_prices)),
            market_prices,
            'k-',
            alpha=0.5,
            label='Market Price',
            linewidth=1
        )
    
    if arrival_price is not None:
        ax1.axhline(
            y=arrival_price,
            color='green',
            linestyle='--',
            label=f'Arrival: ${arrival_price:.4f}'
        )
    
    if vwap is not None:
        ax1.axhline(
            y=vwap,
            color='orange',
            linestyle='--',
            label=f'VWAP: ${vwap:.4f}'
        )
    
    # Calculate execution VWAP
    if execution_prices and execution_quantities:
        total_value = sum(p * q for p, q in zip(execution_prices, execution_quantities))
        total_qty = sum(execution_quantities)
        exec_vwap = total_value / total_qty
        ax1.axhline(
            y=exec_vwap,
            color='blue',
            linestyle=':',
            label=f'Exec VWAP: ${exec_vwap:.4f}'
        )
    
    ax1.set_ylabel('Price ($)')
    ax1.set_title(title)
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    
    # Quantity bars
    ax2.bar(
        execution_times,
        execution_quantities,
        width=max(execution_times) / len(execution_times) * 0.8 if execution_times else 1,
        color='blue',
        alpha=0.6
    )
    ax2.set_xlabel('Time')
    ax2.set_ylabel('Quantity')
    ax2.set_title('Execution Schedule')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_training_curves(
    episode_rewards: List[float],
    episode_lengths: Optional[List[int]] = None,
    losses: Optional[List[float]] = None,
    window: int = 100,
    title: str = "Training Progress",
    figsize: Tuple[int, int] = (14, 10),
) -> Figure:
    """
    Plot training curves for RL agent.
    
    Args:
        episode_rewards: Rewards per episode
        episode_lengths: Optional episode lengths
        losses: Optional loss values
        window: Smoothing window size
        title: Plot title
        figsize: Figure size
        
    Returns:
        matplotlib Figure
    """
    n_plots = 1 + (episode_lengths is not None) + (losses is not None)
    fig, axes = plt.subplots(n_plots, 1, figsize=figsize, sharex=True)
    
    if n_plots == 1:
        axes = [axes]
    
    plot_idx = 0
    
    # Rewards
    ax = axes[plot_idx]
    ax.plot(episode_rewards, alpha=0.3, color='blue', label='Raw')
    
    # Smoothed rewards
    if len(episode_rewards) >= window:
        smoothed = pd.Series(episode_rewards).rolling(window).mean()
        ax.plot(smoothed, color='blue', linewidth=2, label=f'{window}-ep Moving Avg')
    
    ax.set_ylabel('Episode Reward')
    ax.set_title(f'{title} - Rewards')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plot_idx += 1
    
    # Episode lengths
    if episode_lengths is not None:
        ax = axes[plot_idx]
        ax.plot(episode_lengths, alpha=0.3, color='green', label='Raw')
        
        if len(episode_lengths) >= window:
            smoothed = pd.Series(episode_lengths).rolling(window).mean()
            ax.plot(smoothed, color='green', linewidth=2, label=f'{window}-ep Moving Avg')
        
        ax.set_ylabel('Episode Length')
        ax.set_title('Episode Lengths')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plot_idx += 1
    
    # Losses
    if losses is not None:
        ax = axes[plot_idx]
        ax.plot(losses, alpha=0.3, color='red', label='Raw')
        
        if len(losses) >= window:
            smoothed = pd.Series(losses).rolling(window).mean()
            ax.plot(smoothed, color='red', linewidth=2, label=f'{window}-step Moving Avg')
        
        ax.set_ylabel('Loss')
        ax.set_xlabel('Training Step')
        ax.set_title('Training Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    axes[-1].set_xlabel('Episode')
    
    plt.tight_layout()
    return fig


def plot_strategy_comparison(
    results_df: pd.DataFrame,
    metric: str = 'mean_reward',
    title: str = "Strategy Comparison",
    figsize: Tuple[int, int] = (10, 6),
) -> Figure:
    """
    Plot bar chart comparing strategies.
    
    Args:
        results_df: DataFrame with strategy results
        metric: Column to plot
        title: Plot title
        figsize: Figure size
        
    Returns:
        matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    strategies = results_df['strategy'].values
    values = results_df[metric].values
    
    # Color by performance
    colors = ['green' if v >= 0 else 'red' for v in values]
    
    bars = ax.bar(strategies, values, color=colors, alpha=0.7)
    
    # Add error bars if std column exists
    std_col = metric.replace('mean', 'std')
    if std_col in results_df.columns:
        stds = results_df[std_col].values
        ax.errorbar(
            strategies, values, yerr=stds,
            fmt='none', color='black', capsize=5
        )
    
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.set_ylabel(metric.replace('_', ' ').title())
    ax.set_title(title)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Rotate x labels if needed
    if len(strategies) > 4:
        plt.xticks(rotation=45, ha='right')
    
    plt.tight_layout()
    return fig


def plot_implementation_shortfall_distribution(
    is_values: Dict[str, List[float]],
    title: str = "Implementation Shortfall Distribution",
    figsize: Tuple[int, int] = (12, 6),
) -> Figure:
    """
    Plot distribution of implementation shortfall for multiple strategies.
    
    Args:
        is_values: Dict mapping strategy names to lists of IS values (in bps)
        title: Plot title
        figsize: Figure size
        
    Returns:
        matplotlib Figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Box plot
    strategies = list(is_values.keys())
    data = [is_values[s] for s in strategies]
    
    bp = ax1.boxplot(data, labels=strategies, patch_artist=True)
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(strategies)))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    
    ax1.axhline(y=0, color='black', linestyle='--', linewidth=0.5)
    ax1.set_ylabel('Implementation Shortfall (bps)')
    ax1.set_title('Distribution by Strategy')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Histogram overlay
    for i, (strategy, values) in enumerate(is_values.items()):
        ax2.hist(
            values,
            bins=30,
            alpha=0.5,
            label=strategy,
            color=colors[i]
        )
    
    ax2.axvline(x=0, color='black', linestyle='--', linewidth=0.5)
    ax2.set_xlabel('Implementation Shortfall (bps)')
    ax2.set_ylabel('Frequency')
    ax2.set_title('IS Distribution')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    return fig


def plot_execution_schedule(
    schedule: List[Tuple[float, int]],
    total_quantity: int,
    strategy_name: str = "Strategy",
    figsize: Tuple[int, int] = (10, 5),
) -> Figure:
    """
    Plot planned execution schedule.
    
    Args:
        schedule: List of (time, quantity) tuples
        total_quantity: Total order quantity
        strategy_name: Name of strategy
        figsize: Figure size
        
    Returns:
        matplotlib Figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    times = [t for t, _ in schedule]
    quantities = [q for _, q in schedule]
    cumulative = np.cumsum(quantities)
    
    # Bar chart of individual slices
    ax1.bar(range(len(quantities)), quantities, color='steelblue', alpha=0.7)
    ax1.set_xlabel('Slice Number')
    ax1.set_ylabel('Quantity')
    ax1.set_title(f'{strategy_name} - Slice Sizes')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Cumulative execution
    ax2.fill_between(
        range(len(cumulative)),
        0,
        cumulative,
        alpha=0.3,
        color='steelblue'
    )
    ax2.plot(cumulative, 'b-', linewidth=2)
    ax2.axhline(
        y=total_quantity,
        color='red',
        linestyle='--',
        label=f'Target: {total_quantity:,}'
    )
    ax2.set_xlabel('Slice Number')
    ax2.set_ylabel('Cumulative Quantity')
    ax2.set_title('Cumulative Execution')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle(f'{strategy_name} Execution Schedule', fontsize=12)
    plt.tight_layout()
    return fig


class ExecutionVisualizer:
    """
    High-level interface for creating execution visualizations.
    """
    
    def __init__(self, style: str = 'seaborn-v0_8-whitegrid'):
        """Initialize visualizer with matplotlib style."""
        try:
            plt.style.use(style)
        except:
            pass  # Use default if style not available
    
    def plot_full_analysis(
        self,
        execution_times: List[float],
        execution_prices: List[float],
        execution_quantities: List[int],
        market_prices: List[float],
        arrival_price: float,
        book_snapshots: Optional[List[Dict]] = None,
        save_path: Optional[str] = None,
    ) -> List[Figure]:
        """
        Generate complete analysis visualization.
        
        Returns list of figures.
        """
        figures = []
        
        # Execution trajectory
        fig = plot_execution_trajectory(
            execution_times,
            execution_prices,
            execution_quantities,
            market_prices,
            arrival_price,
        )
        figures.append(fig)
        
        # Book heatmap if available
        if book_snapshots:
            fig = plot_order_book_heatmap(book_snapshots)
            figures.append(fig)
        
        if save_path:
            for i, fig in enumerate(figures):
                fig.savefig(f"{save_path}_plot_{i}.png", dpi=150, bbox_inches='tight')
        
        return figures
    
    @staticmethod
    def show():
        """Display all figures."""
        plt.show()
    
    @staticmethod
    def close_all():
        """Close all figures."""
        plt.close('all')
