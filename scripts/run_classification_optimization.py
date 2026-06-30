"""
Run portfolio optimization using classification model predictions.

This script:
1. Identifies best model per stock
2. Gets probability predictions from models
3. Converts probabilities to expected returns
4. Runs portfolio optimization (CVaR and Mean-Variance)
5. Compares results
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import argparse

# Add paths
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

from data.classification_prediction_loader import ClassificationPredictionLoader
from data.probability_to_return_converter import ProbabilityToReturnConverter
from optimization.mean_variance import MeanVarianceOptimizer
from optimization.cvar import CVaROptimizer
from utils.covariance import estimate_covariance_matrix
from evaluation.classification_backtest import ClassificationPortfolioBacktest


def load_best_models(results_dir: Path) -> pd.DataFrame:
    """Load best models per stock."""
    best_models_file = results_dir / "best_models_per_stock.csv"
    
    if not best_models_file.exists():
        raise FileNotFoundError(
            f"Best models file not found: {best_models_file}\n"
            "Please run identify_best_models.py first."
        )
    
    return pd.read_csv(best_models_file)


def load_historical_returns(data_dir: Path, test_split_date: str = '2016-11-01') -> pd.DataFrame:
    """
    Load historical returns for calculating E[r].
    
    IMPORTANT: Only loads returns BEFORE test_split_date to prevent data leakage.
    The backtest will use these historical returns to calculate E[r] and covariance,
    so we must exclude test dates.
    """
    returns_file = data_dir / "returns_43_stocks_common_dates.csv"
    
    if not returns_file.exists():
        raise FileNotFoundError(f"Returns file not found: {returns_file}")
    
    returns_df = pd.read_csv(returns_file, parse_dates=['Date'])
    
    # CRITICAL: Filter out test dates to prevent data leakage
    test_split = pd.to_datetime(test_split_date)
    returns_df = returns_df[returns_df['Date'] < test_split]
    
    # Convert to Date x Ticker matrix
    returns_matrix = returns_df.pivot(index='Date', columns='Ticker', values='Return')
    
    return returns_matrix


def load_actual_returns(data_dir: Path, stocks: list) -> pd.DataFrame:
    """Load actual returns for test period."""
    # Load from returns file (which has the actual returns)
    returns_file = data_dir / "returns_43_stocks_common_dates.csv"
    
    if not returns_file.exists():
        raise FileNotFoundError(f"Returns file not found: {returns_file}")
    
    returns_df = pd.read_csv(returns_file, parse_dates=['Date'])
    
    # Filter to stocks and test dates (after 2016-11-01)
    test_split = pd.to_datetime('2016-11-01')
    returns_df = returns_df[
        (returns_df['Ticker'].isin(stocks)) & 
        (returns_df['Date'] >= test_split)
    ]
    
    # Convert to Date x Ticker matrix
    returns_matrix = returns_df.pivot(index='Date', columns='Ticker', values='Return')
    
    return returns_matrix


def run_optimization_comparison(
    stocks: list,
    best_models: dict,
    actual_returns: pd.DataFrame,
    historical_returns: pd.DataFrame,
    method: str,
    risk_aversion: float = 1.0,
    cvar_risk_aversion: float = 1.0,
    cvar_confidence: float = 0.95
):
    """
    Run optimization for a specific method.
    
    Parameters
    ----------
    stocks : list
        List of stock tickers
    best_models : dict
        Dictionary mapping stock to best model name
    actual_returns : pd.DataFrame
        Actual returns (Date x Ticker)
    historical_returns : pd.DataFrame
        Historical returns for E[r] calculation
    method : str
        'cvar' or 'mean_variance'
    risk_aversion : float
        Risk aversion for Mean-Variance
    cvar_risk_aversion : float
        Risk aversion for CVaR
    cvar_confidence : float
        Confidence level for CVaR
        
    Returns
    -------
    dict
        Performance metrics
    """
    print(f"\n{'='*70}")
    print(f"RUNNING {method.upper()} OPTIMIZATION")
    print(f"{'='*70}")
    
    # Initialize optimizer
    if method == 'mean_variance':
        optimizer = MeanVarianceOptimizer(
            risk_aversion=risk_aversion,
            long_only=True,
            max_weight=None
        )
    elif method == 'cvar':
        optimizer = CVaROptimizer(
            confidence_level=cvar_confidence,
            long_only=True,
            max_weight=None,
            risk_aversion=cvar_risk_aversion,
            use_mean_cvar=True,
            min_return=0.0
        )
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Initialize backtest
    backtest = ClassificationPortfolioBacktest(
        stocks=stocks,
        best_models=best_models,
        actual_returns=actual_returns,
        historical_returns=historical_returns,
        rebalance_frequency='daily'
    )
    
    # Run backtest
    results = backtest.run_backtest(
        optimizer=optimizer,
        initial_capital=1.0,
        transaction_costs=0.0
    )
    
    # Calculate metrics
    metrics = backtest.calculate_metrics()
    
    print(f"\n{method.upper()} Results:")
    print(f"  Total Return: {metrics['Total_Return']:.4f}")
    print(f"  Annualized Return: {metrics['Annualized_Return']:.4f}")
    print(f"  Sharpe Ratio: {metrics['Sharpe_Ratio']:.4f}")
    print(f"  Max Drawdown: {metrics['Max_Drawdown']:.4f}")
    print(f"  Volatility: {metrics['Volatility']:.4f}")
    
    return results, metrics


def main():
    parser = argparse.ArgumentParser(
        description='Run portfolio optimization with classification predictions'
    )
    parser.add_argument('--num-stocks', type=int, default=10,
                       help='Number of stocks to use (default: 10)')
    parser.add_argument('--risk-aversion', type=float, default=1.0,
                       help='Risk aversion for Mean-Variance (default: 1.0)')
    parser.add_argument('--cvar-risk-aversion', type=float, default=1.0,
                       help='Risk aversion for CVaR (default: 1.0)')
    parser.add_argument('--cvar-confidence', type=float, default=0.95,
                       help='Confidence level for CVaR (default: 0.95)')
    
    args = parser.parse_args()
    
    print("="*70)
    print("CLASSIFICATION-BASED PORTFOLIO OPTIMIZATION")
    print("="*70)
    
    # Set up paths
    project_root = Path(__file__).parent.parent
    results_dir = project_root / "results"
    data_dir = project_root / "data" / "processed"
    
    # Step 1: Load best models per stock
    print("\n[Step 1] Loading best models per stock...")
    best_models_df = load_best_models(results_dir)
    
    # Select first N stocks
    stocks = best_models_df['Stock'].head(args.num_stocks).tolist()
    best_models = dict(zip(best_models_df['Stock'], best_models_df['Best_Model']))
    best_models = {s: best_models[s] for s in stocks}
    
    print(f"✓ Using {len(stocks)} stocks: {', '.join(stocks)}")
    print(f"  Best models:")
    for stock, model in best_models.items():
        print(f"    {stock}: {model}")
    
    # Step 2: Load historical and actual returns
    print("\n[Step 2] Loading returns data...")
    # CRITICAL: Historical returns must exclude test dates to prevent data leakage
    historical_returns = load_historical_returns(data_dir, test_split_date='2016-11-01')
    actual_returns = load_actual_returns(data_dir, stocks)
    
    print(f"✓ Historical returns: {len(historical_returns)} dates")
    print(f"✓ Actual returns (test): {len(actual_returns)} dates")
    
    # Step 3: Run Mean-Variance optimization
    mv_results, mv_metrics = run_optimization_comparison(
        stocks=stocks,
        best_models=best_models,
        actual_returns=actual_returns,
        historical_returns=historical_returns,
        method='mean_variance',
        risk_aversion=args.risk_aversion
    )
    
    # Step 4: Run CVaR optimization
    cvar_results, cvar_metrics = run_optimization_comparison(
        stocks=stocks,
        best_models=best_models,
        actual_returns=actual_returns,
        historical_returns=historical_returns,
        method='cvar',
        cvar_risk_aversion=args.cvar_risk_aversion,
        cvar_confidence=args.cvar_confidence
    )
    
    # Step 5: Save results
    print(f"\n{'='*70}")
    print("SAVING RESULTS")
    print(f"{'='*70}")
    
    # Save individual backtest results
    mv_results.to_csv(results_dir / "backtest_classification_mean_variance.csv", index=False)
    cvar_results.to_csv(results_dir / "backtest_classification_cvar.csv", index=False)
    
    # Save comparison
    comparison_df = pd.DataFrame({
        'Method': ['Mean-Variance', 'CVaR'],
        'Total_Return': [mv_metrics['Total_Return'], cvar_metrics['Total_Return']],
        'Annualized_Return': [mv_metrics['Annualized_Return'], cvar_metrics['Annualized_Return']],
        'Sharpe_Ratio': [mv_metrics['Sharpe_Ratio'], cvar_metrics['Sharpe_Ratio']],
        'Max_Drawdown': [mv_metrics['Max_Drawdown'], cvar_metrics['Max_Drawdown']],
        'Volatility': [mv_metrics['Volatility'], cvar_metrics['Volatility']],
        'Win_Rate': [mv_metrics['Win_Rate'], cvar_metrics['Win_Rate']],
        'Num_Periods': [mv_metrics['Num_Periods'], cvar_metrics['Num_Periods']]
    })
    
    comparison_df.to_csv(results_dir / "optimization_comparison_classification.csv", index=False)
    
    print(f"\n✓ Results saved to {results_dir}")
    print(f"\n{'='*70}")
    print("FINAL COMPARISON")
    print(f"{'='*70}")
    print(comparison_df.to_string(index=False))
    
    print(f"\n{'='*70}")
    print("OPTIMIZATION COMPLETE!")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()

