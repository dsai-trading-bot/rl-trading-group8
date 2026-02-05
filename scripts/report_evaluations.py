import argparse
from datetime import datetime, timedelta
import os
from pathlib import Path

from matplotlib.ticker import ScalarFormatter
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import yfinance as yf
from utils import load_config

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def main():
    """
    Main function for executing financial data analysis workflows.

    This function is the primary entry point to run several financial data analysis tasks,
    including parsing arguments, loading configurations, fetching and analyzing time-series
    data, computing buy-and-hold returns, plotting various performance metrics, and generating
    visualizations for equity, price, and sentiment data. It processes multiple symbols and
    handles a variety of output visualizations and performance metrics.

    Notes
    -----
    - The script requires valid file paths for configuration files and data sources.
    - Ensure all required libraries such as pandas, argparse, and custom modules
      (`buy_and_hold_returns`, `plot_rl_results_with_offset`, etc.) are available.

    Attributes:

    START_DATE : str
        The start date for the analysis window. Hardcoded as "2024-01-01".

    END_DATE : str
        The end date for the analysis window. Hardcoded as "2025-12-31".

    Methods:
    None

    Parameters:
    None

    Raises:
        None
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="./scripts/configs/vis_config.py")
    parser.add_argument("--create_dfs", default=False, type=bool) # Ensure type=bool if calling from CLI like --create_dfs True
    parser.add_argument("--optuna", default=False, type=bool)
   
    args = parser.parse_args()
    cfg = load_config(args.config)

    START_DATE = "2024-01-01"
    END_DATE = "2025-12-31"
    df = pd.read_csv("results/time_series/report/data/T_2016-01-01_2025-12-31.csv",
                     index_col=0, parse_dates=True)


    for symbol in cfg.SYMBOLS:
        print(symbol)
        returns = buy_and_hold_returns(
        symbol=symbol,
        start_date="2024-01-01",
        end_date="2025-12-31"
    )

        for k, v in returns.items():
            print(f"{k}: {v:.2f}%")
        print("-"*20)
    csv = "results/time_series/report/final_comparison_results_reference.csv"
    plot_rl_results_with_offset(csv, cfg = cfg)
    print("-"*25)
    print("ALL PERFORMANCE")
    print_performance_table(csv, cfg)
    print("-"*25)
    print("BEST PERFORMANCE")
    print_best_performance_table(csv,cfg)
    plot_sentiment_waterfall(csv, cfg, vis_config=cfg)  # Added vis_config=cfg
    plot_metrics_waterfall(csv, cfg, vis_config=cfg)     # Added vis_config=cfg

    plot_optuna_histories()

    plot_equity_and_price(csv_path="results/time_series/report/rl_models/no_sentiment/profit/MSTR/daily_log_backtest.csv",
                          save_path="results/plots/mstr_profit_nosent.png")
    plot_equity_and_price(csv_path="results/time_series/report/rl_models/with_sentiment/sharpe/BA/daily_log_backtest.csv",
                          save_path="results/plots/ba_largest_win.png")
    plot_equity_and_price(csv_path="results/time_series/report/rl_models/with_sentiment/profit/NVDA/daily_log_backtest.csv",
                          save_path="results/plots/nvda_largest_loss.png")
    plot_equity_and_price(csv_path="results/time_series/report/rl_models/no_sentiment/profit/NVDA/daily_log_backtest.csv",
                          save_path="results/plots/nvda_largest_win.png")
    analyze_detailed_metrics("results/time_series/report/compare_models/model_comparison_reference.csv")
def analyze_detailed_metrics(file_path):
    df = pd.read_csv(file_path)
    
    # Convert DA percentage strings to floats
    if df['DA'].dtype == object:
        df['DA'] = df['DA'].str.rstrip('%').astype('float') / 100.0
        
    # Task 1: Average across assets for all models at H=1
    h1_avg = df[df['H'] == 1].groupby('Model')[['mae', 'DA', 'sharpe_long']].mean()
    print("--- Average Metrics for all Models at Horizon 1 ---")
    print(h1_avg)
    
    # Task 2: Metrics for Chronos and LSTM for each specific horizon
    filtered_models = df[df['Model'].isin(['chronos', 'lstm'])]
    horizon_breakdown = filtered_models.groupby(['H', 'Model'])[['mae', 'DA', 'sharpe_long']].mean()
    
    print("\n--- Average Metrics for Chronos and LSTM per Horizon ---")
    print(horizon_breakdown)


def plot_equity_and_price(csv_path, save_path=None, figsize=(8, 6)):
    """
    Visualizes an RL agent's equity curve compared to the underlying asset's price.

    Both values are indexed to 100 at the start of the period to facilitate 
    direct performance comparison (Alpha generation).

    Parameters:
        csv_path : str
            Path to the backtest log CSV ('day', 'equity', 'price').
        save_path : str, optional
            File path to save the generated figure. Displays if None.
        figsize : tuple, default (8, 6)
            Width and height of the figure in inches.

    Returns:
        tuple
            (matplotlib.figure.Figure, matplotlib.axes.Axes)
    """
    
    # Load backtest logs
    df = pd.read_csv(csv_path)
    df = df.sort_values('day') # Ensure chronological order
    # Map relative step indices to calendar dates starting Jan 1, 2024
    start_date = datetime(2024, 1, 1)
    df['date'] = [start_date + timedelta(days=int(day)) for day in df['day']]
    
    colors = plt.cm.tab10.colors
    fig, ax = plt.subplots(figsize=figsize)
    
    # Standardize both series to a base of 100 for percentage-based tracking
    equity_normalized = (df['equity'] / df['equity'].iloc[0]) * 100
    price_normalized = (df['price'] / df['price'].iloc[0]) * 100

    # Apply global bold styling
    plt.rcParams.update({
        'font.weight': 'bold',
        'axes.labelweight': 'bold',
        'axes.titleweight': 'bold',
        'axes.labelsize': 18,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        'legend.fontsize': 12
    })
    # explicitly bold for mstr, has some weird interactions otherwise.
    for label in ax.get_xticklabels():
        label.set_fontweight('bold')
    for label in ax.get_yticklabels():
        label.set_fontweight('bold')
    # Plot performance curves
    ax.plot(df['date'], equity_normalized, color=colors[0], linewidth=2.5, label='Equity', alpha=0.8)
    ax.plot(df['date'], price_normalized, color=colors[1], linewidth=2.5, label='Price', alpha=0.8)
    
    ax.tick_params(axis='both', which='both', bottom=True, left=True)

    # Format the X-axis for monthly readability
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1)) 
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    plt.xticks(rotation=45) 

    ax.set_xlabel('Date', fontsize=18, fontweight='bold')
    ax.set_ylabel('Indexed Value (Base = 100)', fontsize=18, fontweight='bold')
    
    # Modern plot styling (removing spines)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(2.5)
    ax.spines['bottom'].set_linewidth(2.5)
    
    legend = ax.legend(loc='upper left', frameon=True, framealpha=0.9)
    for text in legend.get_texts():
        text.set_fontsize(15)
        text.set_fontweight('bold')

    #ax.set_title('Performance Comparison: Equity vs. Share-Price', pad=20)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig, ax


def plot_optuna_histories(base_path='results/time_series/report/rl_models', 
                          save_path="results/plots/optuna.png", 
                          figsize=(6, 4)):
    """
    Plots the optimization histories from Optuna for different configurations.

    This function reads the optimization histories stored in CSV files for various
    configurations (e.g., with/without sentiment, different metrics) and plots the
    cumulative best values achieved over trials. Each configuration is plotted
    with a unique combination of color and line style for clarity. The plot is saved
    to the specified path or displayed interactively if no save path is provided.

    Parameters:

    base_path : str, optional
        Base directory containing the Optuna history CSV files. The directory is
        expected to have subfolders named after the configurations
        ('no_sentiment' and 'with_sentiment'), each containing further subfolders
        for the metrics ('profit', 'sharpe', 'sortino'), where the Optuna history
        is stored as 'optuna_history.csv'. Default is 'results/time_series/report/rl_models'.

    save_path : str, optional
        File path to save the generated plot. If set to None, the plot will be
        displayed interactively instead of being saved. Default is
        'results/plots/optuna.png'.

    figsize : tuple of int, optional
        Width and height in inches of the generated plot. Default is (6, 4).

    Returns:
    fig : matplotlib.figure.Figure
        Figure object of the generated plot.

    ax : matplotlib.axes._subplots.AxesSubplot
        Axes object of the generated plot.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from pathlib import Path
    import pandas as pd
    
    configs = [
        ('no_sentiment', 'profit', 'No Sentiment - Profit'),
        ('no_sentiment', 'sharpe', 'No Sentiment - Sharpe'),
        ('no_sentiment', 'sortino', 'No Sentiment - Sortino'),
        ('with_sentiment', 'profit', 'With Sentiment - Profit'),
        ('with_sentiment', 'sharpe', 'With Sentiment - Sharpe'),
        ('with_sentiment', 'sortino', 'With Sentiment - Sortino'),
    ]
    
    colors = plt.cm.tab10.colors
    line_styles = ['-', '--', '-.', '-', '--', '-.']
    
    fig, ax = plt.subplots(figsize=figsize)
    
    ax.tick_params(
        axis='both',
        which='both',
        bottom=True,
        top=False,
        left=True,
        right=False,
        labelbottom=True,
        labelleft=True
    )
    
    for idx, (sentiment, metric, label) in enumerate(configs):
        file_path = Path(base_path) / sentiment / metric / 'optuna_history.csv'
        df = pd.read_csv(file_path)
        
        cumulative_best = df['value'].cummin()
        
        ax.plot(
            df['number'],
            cumulative_best,
            color=colors[idx],
            linestyle=line_styles[idx],
            linewidth=2.5,
            alpha=0.75
        )
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)
    
    ax.set_xlabel('Trial Number', fontsize=10, fontweight='bold')
    ax.set_ylabel('Best Value', fontsize=10, fontweight='bold')
    ax.set_title('Optuna Optimization History', fontsize=11, fontweight='bold', pad=20)
    
    ax.tick_params(axis='both', which='major', labelsize=10, width=2, length=4)
    ax.grid(False)
    
    # --- Clean legend without line styles ---
    legend_handles = [
        Line2D([0], [0], color=colors[i], lw=2.5)
        for i in range(len(configs))
    ]
    
    legend = ax.legend(
        legend_handles,
        [label for _, _, label in configs],
        title='PPO Configuration',
        loc='best',
        frameon=True,
        fontsize=8,
        edgecolor = "inherit"
    )
    
    legend.get_title().set_fontsize(10)
    legend.get_title().set_fontweight('bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    else:
        plt.show()
    
    return fig, ax

def plot_sentiment_waterfall(csv_path, cfg, vis_config):
    """
    Plots a waterfall chart comparing average returns per symbol based on sentiment.

    The function reads a CSV file, calculates average returns grouped by sentiment and
    plots a side-by-side bar chart for each symbol. It visually compares the performance
    differences when sentiment data is included versus when it is not. Additionally,
    the function prints summary statistics to summarize the comparative performance.

    Parameters:

    csv_path : str
        Path to the CSV file containing columns `Symbol`, `Sentiment`, and `Return %`.
    cfg : object
        General configuration object. This might hold various settings used during
        processing, though not explicitly used in the current implementation.
    vis_config : object
        Visualization configuration object. It must contain a `PALETTE` attribute,
        which is a list of colors for plotting. `PALETTE[0]` will be used for
        "No Sentiment" and `PALETTE[1]` for "With Sentiment".

    Returns:
         None

    Raises:

    None
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import os
    
    df = pd.read_csv(csv_path)
    
    # --- Calculate average returns for each sentiment per symbol ---
    sentiment_comparison = (
        df.groupby(['Symbol', 'Sentiment'])['Return %']
        .mean()
        .unstack()
        .sort_index()
    )
    
    # Handle boolean or integer sentiment encoding
    if True in sentiment_comparison.columns:
        no_sent_col = False
        with_sent_col = True
    else:
        no_sent_col = 0
        with_sent_col = 1
    
    symbols = sentiment_comparison.index.tolist()
    no_sent_returns = sentiment_comparison[no_sent_col].tolist()
    with_sent_returns = sentiment_comparison[with_sent_col].tolist()
    
    # --- Create plot (MATCH metrics waterfall) ---
    fig, ax = plt.subplots(figsize=(9, 6))
    
    x = np.arange(len(symbols))
    width = 0.35
    
    palette = getattr(vis_config, 'PALETTE', ['steelblue', 'seagreen'])
    color_no_sent = palette[0]
    color_with_sent = palette[1]
    
    bars1 = ax.bar(
        x - width / 2,
        no_sent_returns,
        width,
        label='No Sentiment',
        color=color_no_sent,
        alpha=0.75
    )
    
    bars2 = ax.bar(
        x + width / 2,
        with_sent_returns,
        width,
        label='With Sentiment',
        color=color_with_sent,
        alpha=0.75
    )
    
    # --- Axis formatting (IDENTICAL to metrics) ---
    ax.tick_params(
        axis='both',
        which='both',
        bottom=True,
        top=False,
        left=True,
        right=False,
        labelbottom=True,
        labelleft=True
    )
    
    ax.set_xlabel('Symbol', fontweight='bold', fontsize=13, color='black')
    ax.set_ylabel('Average Return (%)', fontweight='bold', fontsize=13, color='black')
    ax.set_title(
        'PPO-Agent Sentiment Ablation Performance Comparison',
        fontweight='bold',
        fontsize=14,
        pad=18,
        color='black'
    )
    
    ax.set_xticks(x)
    ax.set_xticklabels(symbols, fontsize=12, rotation=45, ha='right', color='black')
    ax.tick_params(axis='both', colors='black', width=2)
    ax.legend(loc='upper left', fontsize=12, frameon=True, edgecolor='black')
    
    # --- Spines (MATCH metrics) ---
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)
    
    ax.grid(False)
    ax.axhline(y=0, color='black', linewidth=0.8)
    
    plt.tight_layout()
    os.makedirs("results/plots/", exist_ok=True)
    plt.savefig("results/plots/rl_sentiment.png", dpi=300)
    
    # --- Print summary statistics (MATCH metrics style) ---
    print("\n" + "=" * 70)
    print("SENTIMENT ABLATION COMPARISON")
    print("-" * 70)
    print(f"{'Symbol':<10} {'No Sent':<14} {'With Sent':<14} {'Best':<10}")
    print("-" * 70)
    
    for i, sym in enumerate(symbols):
        if with_sent_returns[i] > no_sent_returns[i]:
            best = 'With Sent'
        else:
            best = 'No Sent'
        
        print(
            f"{sym:<10} "
            f"{no_sent_returns[i]:>12.2f}% "
            f"{with_sent_returns[i]:>12.2f}% "
            f"{best:<10}"
        )
    
    print("=" * 70)
    print("Average returns:")
    print(f"  No Sentiment:  {np.mean(no_sent_returns):>8.2f}%")
    print(f"  With Sentiment:{np.mean(with_sent_returns):>8.2f}%")
    
    best_counts = {'No Sent': 0, 'With Sent': 0}
    for i in range(len(symbols)):
        if with_sent_returns[i] > no_sent_returns[i]:
            best_counts['With Sent'] += 1
        else:
            best_counts['No Sent'] += 1
    
    print("\nBest configuration per symbol:")
    for k, v in best_counts.items():
        print(f"  {k}: {v}/{len(symbols)} symbols")
    print("=" * 70 + "\n")


def plot_metrics_waterfall(csv_path, cfg, vis_config):
    """
    Plots a waterfall chart comparing the average returns of three reward metrics—Profit,
    Sharpe, and Sortino—grouped by financial symbols.

    The chart visualizes performance metrics for different symbols, with bars representing
    average returns for each metric. This can be used to evaluate and compare how these metrics
    perform across various financial symbols.

    Parameters:

    csv_path : str
        Path to the CSV file containing metrics data. The file must include columns:
        'Symbol', 'Metric', and 'Return %'.
    cfg : Any
        Configuration object (unused in this function).
    vis_config : Any
        Visualization configuration containing attributes (e.g., PALETTE) to define
        color styling for the chart.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    df = pd.read_csv(csv_path)
    
    # Calculate average returns for each metric per symbol
    metrics_comparison = df.groupby(['Symbol', 'Metric'])['Return %'].mean().unstack()
    
    # Sort by symbol
    metrics_comparison = metrics_comparison.sort_index()
    
    symbols = metrics_comparison.index.tolist()
    profit_returns = metrics_comparison['profit'].tolist()
    sharpe_returns = metrics_comparison['sharpe'].tolist()
    sortino_returns = metrics_comparison['sortino'].tolist()
    
    # Create plot
    fig, ax = plt.subplots(figsize=(9, 6))
    
    x = np.arange(len(symbols))
    width = 0.25
    
    # Use colors from vis_config - use getattr() like in plot_rl_results_with_offset
    palette = getattr(vis_config, 'PALETTE', ['steelblue', 'seagreen', 'coral'])
    color_profit = palette[0]
    color_sharpe = palette[1]
    color_sortino = palette[2]
    
    # Plot bars for each metric
    bars1 = ax.bar(x - width, profit_returns, width, label='Profit', 
                   color=color_profit, alpha=0.75)
    bars2 = ax.bar(x, sharpe_returns, width, label='Sharpe', 
                   color=color_sharpe, alpha=0.75)
    bars3 = ax.bar(x + width, sortino_returns, width, label='Sortino', 
                   color=color_sortino, alpha=0.75)
    
    # Add difference annotations for best performing metric per symbol
    """for i, sym in enumerate(symbols):
        max_return = max(profit_returns[i], sharpe_returns[i], sortino_returns[i])
        y_pos = max_return + 20
        
        # Determine which metric performed best
        if max_return == profit_returns[i]:
            best = 'P'
        elif max_return == sharpe_returns[i]:
            best = 'Sh'
        else:
            best = 'So'
        
        ax.text(i, y_pos, best, ha='center', va='bottom', 
                fontweight='bold', color='black', fontsize=10)"""
    ax.tick_params(
    axis='both',
    which='both',
    bottom=True,
    top=False,
    left=True,
    right=False,
    labelbottom=True,
    labelleft=True
)
    # Formatting
    ax.set_xlabel('Symbol', fontweight='bold', fontsize=13, color='black')
    ax.set_ylabel('Average Return (%)', fontweight='bold', fontsize=13, color='black')
    ax.set_title('PPO-Agent Reward Metric Performance Comparison', 
                 fontweight='bold', fontsize=14, pad=18, color='black')
    ax.set_xticks(x)
    ax.set_xticklabels(symbols, fontsize = 12,rotation=45, ha='right', color='black')
    ax.tick_params(axis='both', colors='black', width=2)
    ax.legend(loc='upper left', fontsize=12, frameon=True, edgecolor='black')
    
    # Remove top and right spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Make remaining spines thicker
    ax.spines['left'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)
    
    # Remove grid
    ax.grid(False)
    
    # Keep the zero line
    ax.axhline(y=0, color='black', linewidth=0.8, linestyle='-')
    
    plt.tight_layout()
    os.makedirs(("results/plots/"), exist_ok=True)
    plt.savefig('results/plots/rl_metrics.png', dpi=300)
    
    # Print summary statistics
    print("\n" + "=" * 70)
    print("REWARD METRIC COMPARISON")
    print("-" * 70)
    print(f"{'Symbol':<10} {'Profit':<14} {'Sharpe':<14} {'Sortino':<14} {'Best':<10}")
    print("-" * 70)
    for i, sym in enumerate(symbols):
        max_return = max(profit_returns[i], sharpe_returns[i], sortino_returns[i])
        if max_return == profit_returns[i]:
            best = 'Profit'
        elif max_return == sharpe_returns[i]:
            best = 'Sharpe'
        else:
            best = 'Sortino'
        
        print(f"{sym:<10} {profit_returns[i]:>12.2f}% {sharpe_returns[i]:>12.2f}% "
              f"{sortino_returns[i]:>12.2f}% {best:<10}")
    
    print("=" * 70)
    print(f"Average returns:")
    print(f"  Profit:  {np.mean(profit_returns):>8.2f}%")
    print(f"  Sharpe:  {np.mean(sharpe_returns):>8.2f}%")
    print(f"  Sortino: {np.mean(sortino_returns):>8.2f}%")
    print(f"\nBest metric per symbol:")
    
    best_counts = {'Profit': 0, 'Sharpe': 0, 'Sortino': 0}
    for i in range(len(symbols)):
        max_return = max(profit_returns[i], sharpe_returns[i], sortino_returns[i])
        if max_return == profit_returns[i]:
            best_counts['Profit'] += 1
        elif max_return == sharpe_returns[i]:
            best_counts['Sharpe'] += 1
        else:
            best_counts['Sortino'] += 1
    
    for metric, count in best_counts.items():
        print(f"  {metric}: {count}/{len(symbols)} symbols")
    print("=" * 70 + "\n")
def plot_rl_results_with_offset(csv_path, cfg):
    df = pd.read_csv(csv_path)
    
    # --- Prepare horizontal offsets ---
    symbols = sorted(df['Symbol'].unique())
    symbol_to_idx = {sym: i for i, sym in enumerate(symbols)}
    metrics = sorted(df['Metric'].unique())
    offsets = np.linspace(-0.2, 0.2, len(metrics))
    metric_to_offset = {met: off for met, off in zip(metrics, offsets)}
    
    df['x_jittered'] = df.apply(
        lambda row: symbol_to_idx[row['Symbol']] + metric_to_offset[row['Metric']], 
        axis=1
    )

    # --- Global Visual Styling ---
    plt.rcParams.update({
        'font.weight': 'bold',
        'axes.labelweight': 'bold',
        'axes.titleweight': 'bold',
        'axes.labelsize': 18,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        'legend.fontsize': 12
    })

    plt.figure(figsize=(12, 8))
    sns.set_style("white") 
    
    ax = sns.scatterplot(
        data=df, 
        x='x_jittered', 
        y='Return %', 
        hue='Metric', 
        style='Sentiment',
        s=180, 
        alpha=0.85, 
        edgecolor='black', 
        palette=getattr(cfg, 'PALETTE', 'viridis') 
    )

    # --- Benchmarks ---
    for i, sym in enumerate(symbols):
        res = buy_and_hold_returns(sym, "2024-01-01", "2025-12-31")
        
        # Updated Labels for Benchmarks
        plt.hlines(y=res['price_return_pct'], xmin=i-0.35, xmax=i+0.35, 
                   colors=getattr(cfg, 'PRICE_BENCHMARK_COLOR', 'red'), 
                   linestyles='--', lw=2, label='B&H No Dividends' if i == 0 else "")
        
        plt.hlines(y=res['dividends_reinvested_pct'], xmin=i-0.35, xmax=i+0.35, 
                   colors=getattr(cfg, 'TOTAL_BENCHMARK_COLOR', 'black'), 
                   linestyles='-', lw=2, label='B&H Dividends' if i == 0 else "")

    # --- Axis Formatting ---
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(2.5)
    ax.spines['bottom'].set_linewidth(2.5)
    ax.tick_params(axis='both', width=2.5, length=4)
    plt.yscale('symlog', linthresh=100)
    plt.gca().yaxis.set_major_formatter(ScalarFormatter())
    
    plt.xticks(ticks=range(len(symbols)), labels=symbols, rotation=45)
    plt.title('Performance Comparison: RL Agents vs. Buy & Hold', pad=20, fontsize=18)
    plt.ylabel('Return in Percent (Logarithmic Scale)')
    plt.xlabel('Symbol')
    
    # --- Clean Legend Logic ---
    handles, labels = ax.get_legend_handles_labels()
    
    new_handles = []
    new_labels = []
    
    # Filter out Seaborn's automatic titles and rename booleans
    for h, l in zip(handles, labels):
        if l in ['Metric', 'Sentiment']:
            continue
        
        # Rename Sentiment values
        if l == 'True':
            l = 'Sentiment Integration'
        elif l == 'False':
            l = 'Sentiment Ablation'
            
        new_handles.append(h)
        new_labels.append(l)

    legend = plt.legend(
        new_handles, 
        new_labels, 
        title='Metrics & Benchmarks', 
        loc='upper left',
        frameon=True,
        framealpha=0.9,
        edgecolor='inherit'
    )
    
    legend.get_title().set_fontsize(14)
    plt.tight_layout()
    os.makedirs(("results/plots/"), exist_ok=True)
    plt.savefig('results/plots/rl_42.png', dpi=300)
    #plt.show()
# Usage:
# df = pd.read_csv('final_comparison_results.csv')
# plot_performance_scatter(df)
def buy_and_hold_returns(symbol, start_date, end_date):
    """
    Calculates buy-and-hold returns for a given financial symbol over a specified date range.

    The function computes two types of returns:
    1. Price return percentage, which considers only price changes without including dividends.
    2. Total return percentage with dividends reinvested, which is calculated using the adjusted
       close prices.

    Parameters:

    symbol : str
        The ticker symbol of the financial instrument (e.g., 'AAPL' for Apple Inc.).
    start_date : str
        The start date of the desired time period in 'YYYY-MM-DD' format.
    end_date : str
        The end date of the desired time period in 'YYYY-MM-DD' format.

    Returns:

    dict
        A dictionary containing the following keys:
        - "price_return_pct": float
            The price return percentage over the specified date range.
        - "dividends_reinvested_pct": float
            The total return percentage with dividends reinvested over the specified date range.

    Raises:

    ValueError
        If no data is returned for the provided symbol or date range.
    """
    data = yf.download(
        symbol,
        start=start_date,
        end=end_date,
        auto_adjust=False,
        progress=False,
    )
    
    if data.empty:
        raise ValueError("No data returned. Check symbol or date range.")
    
    # Flatten MultiIndex columns if present
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    
    start_price = data["Close"].iloc[0]
    end_price = data["Close"].iloc[-1]
    start_adj_price = data["Adj Close"].iloc[0]
    end_adj_price = data["Adj Close"].iloc[-1]
    
    # Price return (no dividends)
    price_return_pct = (end_price / start_price - 1) * 100
    
    # Total return with dividends reinvested (using Adj Close)
    dividends_reinvested_pct = (end_adj_price / start_adj_price - 1) * 100
    
    return {
        "price_return_pct": price_return_pct,
        "dividends_reinvested_pct": dividends_reinvested_pct,
    }
def print_performance_table(csv_path, cfg):
    """
    Prints a formatted performance comparison table for a financial strategy based
    on a given CSV file and configuration. The table includes various financial metrics,
    sentiments, and calculated benchmarks for each stock symbol.

    Parameters:

    csv_path : str
        The file path to the CSV file containing the data to be processed. The CSV
        should include columns for 'Symbol', 'Metric', 'Sentiment', and 'Return %'.
    cfg : object
        Configuration object provided for additional settings, if required.
    """
    df = pd.read_csv(csv_path)
    
    # Sort by symbol, then metric, then sentiment
    df = df.sort_values(['Symbol', 'Metric', 'Sentiment'])
    
    # Define Column Widths
    # s_w = symbol, bh_w = b&h, ret_w = return, m_w = metric, sent_w = sentiment, mg_w = margin
    s_w, bh_w, ret_w, mg_w, m_w, sent_w = 8, 12, 12, 12, 18, 12
    
    # Header
    header = (f"{'Symbol':<{s_w}} {'B&H No Div':<{bh_w}} {'B&H w/ Div':<{bh_w}} "
              f"{'Bot Ret':<{ret_w}} {'Margin ND':<{mg_w}} {'Margin WD':<{mg_w}} "
              f"{'Reward Metric':<{m_w}} {'Sentiment':<{sent_w}}")
    
    print("\n" + "=" * len(header))
    print("      STRATEGY PERFORMANCE COMPARISON")
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    
    for _, row in df.iterrows():
        symbol = row['Symbol']
        sentiment = row['Sentiment']
        metric = row['Metric']
        bot_return = row['Return %']
        
        # Calculate Benchmarks using your existing method
        try:
            # Note: Dates hardcoded to match your previous logic
            benchmarks = buy_and_hold_returns(symbol, "2024-01-01", "2025-12-31")
            bh_no_div = benchmarks['price_return_pct']
            bh_with_div = benchmarks['dividends_reinvested_pct']
            
            # Calculate margins
            margin_no_div = bot_return - bh_no_div
            margin_with_div = bot_return - bh_with_div
            
            bh_no_div_str = f"{bh_no_div:.2f}%"
            bh_with_div_str = f"{bh_with_div:.2f}%"
            margin_no_div_str = f"{margin_no_div:+.2f}%"  # + sign for positive values
            margin_with_div_str = f"{margin_with_div:+.2f}%"
        except Exception:
            bh_no_div_str = "N/A"
            bh_with_div_str = "N/A"
            margin_no_div_str = "N/A"
            margin_with_div_str = "N/A"
        
        # Print formatted row
        print(f"{symbol:<{s_w}} {bh_no_div_str:<{bh_w}} {bh_with_div_str:<{bh_w}} "
              f"{bot_return:<{ret_w}.2f}% {margin_no_div_str:<{mg_w}} {margin_with_div_str:<{mg_w}} "
              f"{metric:<{m_w}} {sentiment:<{sent_w}}")
    
    print("=" * len(header) + "\n")

def print_best_performance_table(csv_path, cfg):
    """
    Prints a table of the best-performing bots per symbol based on their returns. The table includes
    return comparisons with buy-and-hold benchmarks (with and without dividends), performance margins,
    and additional bot performance metrics.

    The function reads data from a CSV file, processes the information to extract the best-performing
    bot for each symbol, and formats the data into a comprehensive and structured table for output. It
    also computes and displays buy-and-hold benchmarks, as well as the performance margins of the
    bots relative to these benchmarks.

    Parameters:

    csv_path : str
        Path to the input CSV file, which must contain the necessary columns, such as 'Symbol',
        'Return %', 'Sentiment', and 'Metric'.
    cfg : dict
        Configuration dictionary that may include runtime or contextual options for functionality.

    """
    df = pd.read_csv(csv_path)
    
    # Get the best performing bot for each symbol (highest return)
    df_best = df.loc[df.groupby('Symbol')['Return %'].idxmax()]
    
    # Sort by symbol
    df_best = df_best.sort_values('Symbol')
    
    # Define Column Widths
    s_w, bh_w, ret_w, mg_w, m_w, sent_w = 8, 12, 12, 12, 18, 12
    
    # Header
    header = (f"{'Symbol':<{s_w}} {'B&H No Div':<{bh_w}} {'B&H w/ Div':<{bh_w}} "
              f"{'Bot Ret':<{ret_w}} {'Margin ND':<{mg_w}} {'Margin WD':<{mg_w}} "
              f"{'Reward Metric':<{m_w}} {'Sentiment':<{sent_w}}")
    
    print("\n" + "=" * len(header))
    print("      BEST PERFORMING BOT PER SYMBOL")
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    
    for _, row in df_best.iterrows():
        symbol = row['Symbol']
        sentiment = row['Sentiment']
        metric = row['Metric']
        bot_return = row['Return %']
        
        # Calculate Benchmarks
        try:
            benchmarks = buy_and_hold_returns(symbol, "2024-01-01", "2025-12-31")
            bh_no_div = benchmarks['price_return_pct']
            bh_with_div = benchmarks['dividends_reinvested_pct']
            
            # Calculate margins
            margin_no_div = bot_return - bh_no_div
            margin_with_div = bot_return - bh_with_div
            
            bh_no_div_str = f"{bh_no_div:.2f}%"
            bh_with_div_str = f"{bh_with_div:.2f}%"
            margin_no_div_str = f"{margin_no_div:+.2f}%"
            margin_with_div_str = f"{margin_with_div:+.2f}%"
        except Exception:
            bh_no_div_str = "N/A"
            bh_with_div_str = "N/A"
            margin_no_div_str = "N/A"
            margin_with_div_str = "N/A"
        
        # Print formatted row
        print(f"{symbol:<{s_w}} {bh_no_div_str:<{bh_w}} {bh_with_div_str:<{bh_w}} "
              f"{bot_return:<{ret_w}.2f}% {margin_no_div_str:<{mg_w}} {margin_with_div_str:<{mg_w}} "
              f"{metric:<{m_w}} {sentiment:<{sent_w}}")
    
    print("=" * len(header) + "\n")
if __name__ == "__main__":
    main()