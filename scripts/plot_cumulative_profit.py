"""
Generate plots for cumulative profit from portfolio optimization strategies.
"""

import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# Set style
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except:
    plt.style.use('seaborn-darkgrid')
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 10

def load_backtest_results():
    """Load backtest results for both strategies."""
    results_dir = Path(__file__).parent.parent / "results"
    
    mv_df = pd.read_csv(
        results_dir / "backtest_classification_mean_variance.csv",
        parse_dates=['Date']
    )
    
    cvar_df = pd.read_csv(
        results_dir / "backtest_classification_cvar.csv",
        parse_dates=['Date']
    )
    
    return mv_df, cvar_df

def plot_cumulative_profit(mv_df, cvar_df, save_path=None):
    """Plot cumulative profit for both strategies."""
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Portfolio Performance: Mean-Variance vs CVaR Optimization', 
                 fontsize=16, fontweight='bold')
    
    # Convert portfolio values to cumulative returns (profit)
    mv_df = mv_df.sort_values('Date')
    cvar_df = cvar_df.sort_values('Date')
    
    # Calculate cumulative returns (starting from 1.0 = 100%)
    mv_cumulative_return = (mv_df['Portfolio_Value'] - 1.0) * 100  # Convert to percentage
    cvar_cumulative_return = (cvar_df['Portfolio_Value'] - 1.0) * 100
    
    # Plot 1: Cumulative Profit Over Time
    ax1 = axes[0, 0]
    ax1.plot(mv_df['Date'], mv_cumulative_return, 
             label='Mean-Variance', linewidth=2, color='#2E86AB', alpha=0.8)
    ax1.plot(cvar_df['Date'], cvar_cumulative_return, 
             label='CVaR', linewidth=2, color='#A23B72', alpha=0.8)
    ax1.axhline(y=0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
    ax1.set_xlabel('Date', fontsize=11)
    ax1.set_ylabel('Cumulative Profit (%)', fontsize=11)
    ax1.set_title('Cumulative Profit Over Time', fontsize=12, fontweight='bold')
    ax1.legend(loc='best', fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Portfolio Value Over Time
    ax2 = axes[0, 1]
    ax2.plot(mv_df['Date'], mv_df['Portfolio_Value'], 
             label='Mean-Variance', linewidth=2, color='#2E86AB', alpha=0.8)
    ax2.plot(cvar_df['Date'], cvar_df['Portfolio_Value'], 
             label='CVaR', linewidth=2, color='#A23B72', alpha=0.8)
    ax2.axhline(y=1.0, color='black', linestyle='--', linewidth=0.8, alpha=0.5, label='Initial Capital')
    ax2.set_xlabel('Date', fontsize=11)
    ax2.set_ylabel('Portfolio Value', fontsize=11)
    ax2.set_title('Portfolio Value Over Time', fontsize=12, fontweight='bold')
    ax2.legend(loc='best', fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Daily Returns Distribution
    ax3 = axes[1, 0]
    ax3.hist(mv_df['Portfolio_Return'] * 100, bins=50, alpha=0.6, 
             label='Mean-Variance', color='#2E86AB', density=True)
    ax3.hist(cvar_df['Portfolio_Return'] * 100, bins=50, alpha=0.6, 
             label='CVaR', color='#A23B72', density=True)
    ax3.axvline(x=0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
    ax3.set_xlabel('Daily Return (%)', fontsize=11)
    ax3.set_ylabel('Density', fontsize=11)
    ax3.set_title('Distribution of Daily Returns', fontsize=12, fontweight='bold')
    ax3.legend(loc='best', fontsize=10)
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Drawdown Analysis
    ax4 = axes[1, 1]
    
    # Calculate drawdowns
    def calculate_drawdown(values):
        running_max = values.expanding().max()
        drawdown = (values - running_max) / running_max * 100
        return drawdown
    
    mv_drawdown = calculate_drawdown(mv_df['Portfolio_Value'])
    cvar_drawdown = calculate_drawdown(cvar_df['Portfolio_Value'])
    
    ax4.fill_between(mv_df['Date'], mv_drawdown, 0, 
                      alpha=0.4, color='#2E86AB', label='Mean-Variance')
    ax4.fill_between(cvar_df['Date'], cvar_drawdown, 0, 
                      alpha=0.4, color='#A23B72', label='CVaR')
    ax4.set_xlabel('Date', fontsize=11)
    ax4.set_ylabel('Drawdown (%)', fontsize=11)
    ax4.set_title('Portfolio Drawdown Over Time', fontsize=12, fontweight='bold')
    ax4.legend(loc='best', fontsize=10)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved plot to {save_path}")
    
    return fig

def plot_weight_evolution(mv_df, cvar_df, save_path=None):
    """Plot how portfolio weights evolve over time for top stocks."""
    
    import ast
    
    def parse_weights(weight_str):
        try:
            return ast.literal_eval(weight_str)
        except:
            return {}
    
    # Get top stocks by average weight
    mv_weights_list = [parse_weights(w) for w in mv_df['Weights']]
    cvar_weights_list = [parse_weights(w) for w in cvar_df['Weights']]
    
    # Find top 5 stocks for each strategy
    all_stocks = set()
    for w in mv_weights_list + cvar_weights_list:
        all_stocks.update(w.keys())
    
    # Calculate average weights
    mv_avg = {}
    cvar_avg = {}
    for stock in all_stocks:
        mv_avg[stock] = np.mean([w.get(stock, 0) for w in mv_weights_list])
        cvar_avg[stock] = np.mean([w.get(stock, 0) for w in cvar_weights_list])
    
    # Top 5 for each
    top_mv_stocks = sorted(mv_avg.items(), key=lambda x: x[1], reverse=True)[:5]
    top_cvar_stocks = sorted(cvar_avg.items(), key=lambda x: x[1], reverse=True)[:5]
    top_stocks = sorted(set([s[0] for s in top_mv_stocks] + [s[0] for s in top_cvar_stocks]))
    
    fig, axes = plt.subplots(2, 1, figsize=(16, 10))
    fig.suptitle('Portfolio Weight Evolution Over Time', fontsize=16, fontweight='bold')
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(top_stocks)))
    stock_colors = {stock: colors[i] for i, stock in enumerate(top_stocks)}
    
    # Mean-Variance weights
    ax1 = axes[0]
    for stock in top_stocks:
        weights = [parse_weights(w).get(stock, 0) for w in mv_df['Weights']]
        ax1.plot(mv_df['Date'], weights, label=stock, linewidth=2, 
                color=stock_colors[stock], alpha=0.7)
    ax1.set_xlabel('Date', fontsize=11)
    ax1.set_ylabel('Portfolio Weight', fontsize=11)
    ax1.set_title('Mean-Variance: Weight Evolution', fontsize=12, fontweight='bold')
    ax1.legend(loc='best', ncol=3, fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([-0.05, 1.05])
    
    # CVaR weights
    ax2 = axes[1]
    for stock in top_stocks:
        weights = [parse_weights(w).get(stock, 0) for w in cvar_df['Weights']]
        ax2.plot(cvar_df['Date'], weights, label=stock, linewidth=2, 
                color=stock_colors[stock], alpha=0.7)
    ax2.set_xlabel('Date', fontsize=11)
    ax2.set_ylabel('Portfolio Weight', fontsize=11)
    ax2.set_title('CVaR: Weight Evolution', fontsize=12, fontweight='bold')
    ax2.legend(loc='best', ncol=3, fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([-0.05, 1.05])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved plot to {save_path}")
    
    return fig

def main():
    """Main function to generate all plots."""
    print("="*70)
    print("GENERATING PORTFOLIO PERFORMANCE PLOTS")
    print("="*70)
    
    # Load data
    print("\n[Step 1] Loading backtest results...")
    mv_df, cvar_df = load_backtest_results()
    print(f"✓ Loaded Mean-Variance: {len(mv_df)} days")
    print(f"✓ Loaded CVaR: {len(cvar_df)} days")
    
    # Create output directory
    results_dir = Path(__file__).parent.parent / "results"
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(exist_ok=True)
    
    # Generate plots
    print("\n[Step 2] Generating cumulative profit plots...")
    fig1 = plot_cumulative_profit(mv_df, cvar_df, 
                                   save_path=plots_dir / "cumulative_profit.png")
    print("✓ Generated cumulative profit plot")
    
    print("\n[Step 3] Generating weight evolution plots...")
    fig2 = plot_weight_evolution(mv_df, cvar_df,
                                  save_path=plots_dir / "weight_evolution.png")
    print("✓ Generated weight evolution plot")
    
    print(f"\n{'='*70}")
    print("PLOTS GENERATED SUCCESSFULLY!")
    print(f"{'='*70}")
    print(f"\nPlots saved to: {plots_dir}")
    print(f"  - cumulative_profit.png")
    print(f"  - weight_evolution.png")
    
    # Close figures to free memory
    plt.close('all')

if __name__ == "__main__":
    main()

