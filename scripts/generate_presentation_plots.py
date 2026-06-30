"""
Generate time series plots of stock prices and returns for presentation.
"""
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
from pathlib import Path

# Set style for professional plots
plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['xtick.labelsize'] = 11
plt.rcParams['ytick.labelsize'] = 11
plt.rcParams['legend.fontsize'] = 12

def load_stock_data(stocks, data_dir):
    """Load price and return data for specified stocks."""
    prices_df = pd.read_csv(data_dir / "prices_43_stocks_common_dates.csv", parse_dates=['Date'])
    returns_df = pd.read_csv(data_dir / "returns_43_stocks_common_dates.csv", parse_dates=['Date'])
    
    # Filter to selected stocks
    prices = prices_df[prices_df['Ticker'].isin(stocks)].copy()
    returns = returns_df[returns_df['Ticker'].isin(stocks)].copy()
    
    return prices, returns

def plot_closing_prices(prices_df, stocks, save_path):
    """Plot closing prices over time for selected stocks."""
    fig, ax = plt.subplots(figsize=(16, 8))
    
    # Color palette for 10 stocks - using a professional colormap
    colors = cm.tab10(np.linspace(0, 1, len(stocks)))
    
    for i, stock in enumerate(stocks):
        stock_data = prices_df[prices_df['Ticker'] == stock].sort_values('Date')
        ax.plot(stock_data['Date'], stock_data['Close'], 
               label=stock, linewidth=2, color=colors[i], alpha=0.8)
    
    ax.set_xlabel('Date', fontweight='bold')
    ax.set_ylabel('Closing Price ($)', fontweight='bold')
    ax.set_title('Stock Closing Prices Over Time (1977-2017)', fontweight='bold', pad=20)
    ax.legend(loc='upper left', frameon=True, fancybox=True, shadow=True, ncol=2, fontsize=10)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Format x-axis dates
    fig.autofmt_xdate()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved closing prices plot to {save_path}")
    plt.close()

def plot_returns_time_series(returns_df, stocks, save_path):
    """Plot returns over time for selected stocks."""
    fig, ax = plt.subplots(figsize=(14, 7))
    
    colors = ['#2E86AB', '#A23B72']
    
    for i, stock in enumerate(stocks):
        stock_data = returns_df[returns_df['Ticker'] == stock].sort_values('Date')
        ax.plot(stock_data['Date'], stock_data['Return'] * 100, 
               label=stock, linewidth=1.5, color=colors[i], alpha=0.7)
    
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)
    ax.set_xlabel('Date', fontweight='bold')
    ax.set_ylabel('Daily Return (%)', fontweight='bold')
    ax.set_title('Daily Returns Over Time (1977-2017)', fontweight='bold', pad=20)
    ax.legend(loc='upper right', frameon=True, fancybox=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    fig.autofmt_xdate()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved returns plot to {save_path}")
    plt.close()

def plot_recent_prices(prices_df, stocks, save_path, years=5):
    """Plot closing prices for recent years (zoom in)."""
    fig, ax = plt.subplots(figsize=(14, 7))
    
    colors = ['#2E86AB', '#A23B72']
    
    # Get recent data (last N years)
    cutoff_date = prices_df['Date'].max() - pd.DateOffset(years=years)
    
    for i, stock in enumerate(stocks):
        stock_data = prices_df[
            (prices_df['Ticker'] == stock) & 
            (prices_df['Date'] >= cutoff_date)
        ].sort_values('Date')
        
        ax.plot(stock_data['Date'], stock_data['Close'], 
               label=stock, linewidth=2.5, color=colors[i], alpha=0.8, marker='o', markersize=3)
    
    ax.set_xlabel('Date', fontweight='bold')
    ax.set_ylabel('Closing Price ($)', fontweight='bold')
    ax.set_title(f'Stock Closing Prices - Recent {years} Years (2012-2017)', fontweight='bold', pad=20)
    ax.legend(loc='upper left', frameon=True, fancybox=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    fig.autofmt_xdate()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved recent prices plot to {save_path}")
    plt.close()

def plot_cumulative_returns(returns_df, stocks, save_path):
    """Plot cumulative returns (normalized to start at 1)."""
    fig, ax = plt.subplots(figsize=(14, 7))
    
    colors = ['#2E86AB', '#A23B72']
    
    for i, stock in enumerate(stocks):
        stock_data = returns_df[returns_df['Ticker'] == stock].sort_values('Date')
        cumulative = (1 + stock_data['Return']).cumprod()
        
        ax.plot(stock_data['Date'], cumulative, 
               label=stock, linewidth=2.5, color=colors[i], alpha=0.8)
    
    ax.axhline(y=1, color='black', linestyle='--', linewidth=1, alpha=0.5, label='Initial Value')
    ax.set_xlabel('Date', fontweight='bold')
    ax.set_ylabel('Cumulative Return (Normalized)', fontweight='bold')
    ax.set_title('Cumulative Returns Over Time (1977-2017)', fontweight='bold', pad=20)
    ax.legend(loc='upper left', frameon=True, fancybox=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    fig.autofmt_xdate()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved cumulative returns plot to {save_path}")
    plt.close()

def main():
    # All 10 stocks in the portfolio
    stocks = ['AA', 'AEP', 'C', 'DIS', 'KO', 'MRK', 'PEP', 'UTX', 'WMT', 'WY']
    
    # Set up paths
    project_root = Path(__file__).parent.parent
    data_dir = project_root / "data" / "processed"
    output_dir = project_root / "results" / "plots"
    output_dir.mkdir(exist_ok=True, parents=True)
    
    print(f"Loading data for stocks: {', '.join(stocks)}")
    prices_df, returns_df = load_stock_data(stocks, data_dir)
    
    print(f"✓ Loaded {len(prices_df)} price records")
    print(f"✓ Loaded {len(returns_df)} return records")
    
    # Generate only the closing prices plot with all 10 stocks
    print("\nGenerating closing prices plot for all 10 stocks...")
    
    plot_closing_prices(
        prices_df, stocks, 
        output_dir / "closing_prices_full_period.png"
    )
    
    print(f"\n✓ Plot saved to {output_dir / 'closing_prices_full_period.png'}")

if __name__ == "__main__":
    main()

