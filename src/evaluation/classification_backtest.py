"""
Backtesting framework for classification-based portfolio optimization.

This backtest:
1. Gets probability predictions from classification models
2. Converts probabilities to expected returns
3. Runs portfolio optimization
4. Applies actual returns
5. Tracks portfolio performance over time
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from pathlib import Path

import sys
from pathlib import Path

# Add src to path for imports
src_path = Path(__file__).parent.parent
sys.path.insert(0, str(src_path))

from data.classification_prediction_loader import ClassificationPredictionLoader
from data.probability_to_return_converter import ProbabilityToReturnConverter
from utils.covariance import estimate_covariance_matrix


class ClassificationPortfolioBacktest:
    """
    Backtest portfolio optimization using classification model predictions.
    """
    
    def __init__(
        self,
        stocks: List[str],
        best_models: Dict[str, str],
        actual_returns: pd.DataFrame,
        historical_returns: pd.DataFrame,
        rebalance_frequency: str = 'daily'
    ):
        """
        Initialize classification backtest.
        
        Parameters
        ----------
        stocks : List[str]
            List of stock tickers to include in portfolio
        best_models : Dict[str, str]
            Dictionary mapping stock to best model name
        actual_returns : pd.DataFrame
            Actual returns with Date index and Ticker columns
        historical_returns : pd.DataFrame
            Historical returns for calculating E[r] (Date index, Ticker columns)
        rebalance_frequency : str
            Rebalancing frequency: 'daily'
        """
        self.stocks = stocks
        self.best_models = best_models
        self.actual_returns = actual_returns
        self.historical_returns = historical_returns
        self.rebalance_frequency = rebalance_frequency
        
        # Initialize prediction loader
        self.prediction_loader = ClassificationPredictionLoader()
        
        # Initialize probability to return converter
        # Using lookback_window=None to use all available historical data
        self.return_converter = ProbabilityToReturnConverter(
            historical_returns=historical_returns,
            lookback_window=None  # Use all available historical data
        )
        
        # Pre-compute all predictions for efficiency (avoid repeated Julia calls)
        print("Pre-computing predictions for all stocks and dates...")
        self.predictions_cache = {}
        for stock in self.stocks:
            # Get all predictions for this stock at once (one Julia call instead of 260)
            pred_df = self.prediction_loader.get_probabilities_for_stock(
                stock=stock,
                model_name=self.best_models[stock],
                dates=None  # Get all dates
            )
            # Store as dictionary for fast lookup: {date: probability}
            self.predictions_cache[stock] = dict(zip(pred_df['Date'], pred_df['Probability']))
        print(f"✓ Pre-computed predictions for {len(self.stocks)} stocks")
        
        # Storage for results
        self.portfolio_weights = {}
        self.portfolio_returns = []
        self.portfolio_values = []
        self.dates = []
    
    def run_backtest(
        self,
        optimizer,
        initial_capital: float = 1.0,
        transaction_costs: float = 0.0,
        start_date: Optional[pd.Timestamp] = None,
        end_date: Optional[pd.Timestamp] = None
    ) -> pd.DataFrame:
        """
        Run backtest with given optimizer.
        
        Parameters
        ----------
        optimizer : BaseOptimizer
            Portfolio optimizer (CVaR or Mean-Variance)
        initial_capital : float
            Initial portfolio value
        transaction_costs : float
            Transaction cost as fraction (e.g., 0.001 for 0.1%)
        start_date : pd.Timestamp, optional
            Start date for backtest. If None, uses first date in actual_returns.
        end_date : pd.Timestamp, optional
            End date for backtest. If None, uses last date in actual_returns.
            
        Returns
        -------
        pd.DataFrame
            Backtest results with columns: Date, Portfolio_Return, Portfolio_Value, Weights
        """
        # Get date range
        available_dates = sorted(self.actual_returns.index.unique())
        
        if start_date is None:
            start_date = available_dates[0]
        if end_date is None:
            end_date = available_dates[-1]
        
        # Filter to date range
        backtest_dates = [d for d in available_dates if start_date <= d <= end_date]
        
        print(f"Running backtest from {start_date} to {end_date}")
        print(f"Total trading days: {len(backtest_dates)}")
        
        # Initialize portfolio
        portfolio_value = initial_capital
        current_weights = None
        
        results = []
        
        for i, date in enumerate(backtest_dates):
            # Progress update every 50 dates
            if (i + 1) % 50 == 0 or (i + 1) == len(backtest_dates):
                print(f"  Processing date {i+1}/{len(backtest_dates)}: {date.date()}")
            
            # Step 1: Get probability predictions for this date (from cache)
            try:
                # Get probabilities from pre-computed cache (fast lookup)
                prob_dict = {}
                for stock in self.stocks:
                    # Look up from cache instead of calling Julia
                    prob_dict[stock] = self.predictions_cache.get(stock, {}).get(date, 0.5)
                
                # Step 2: Convert probabilities to expected returns
                expected_returns = pd.Series(index=self.stocks, dtype=float)
                for stock in self.stocks:
                    prob = prob_dict.get(stock, 0.5)
                    expected_return = self.return_converter.calculate_expected_return(
                        probability=prob,
                        stock=stock,
                        current_date=date
                    )
                    expected_returns[stock] = expected_return
                
                # Step 3: Get historical returns for covariance/scenarios
                # CRITICAL: Only use historical returns (train+val) that are BEFORE current date
                # Use boolean indexing for efficiency (much faster than list comprehension)
                hist_mask = self.historical_returns.index < date
                hist_returns_filtered = self.historical_returns[hist_mask]
                
                if len(hist_returns_filtered) > 0:
                    hist_window = min(252, len(hist_returns_filtered))
                    # Get last hist_window rows (most recent)
                    historical_returns_window = hist_returns_filtered.iloc[-hist_window:]
                else:
                    historical_returns_window = None
                
                # Step 4: Estimate covariance matrix (for Mean-Variance)
                if historical_returns_window is not None:
                    cov_matrix = estimate_covariance_matrix(
                        historical_returns_window,
                        method='sample',
                        window=len(historical_returns_window)
                    )
                    # Align to current stocks
                    cov_matrix = cov_matrix.loc[self.stocks, self.stocks]
                else:
                    # Fallback: identity matrix
                    cov_matrix = pd.DataFrame(
                        np.eye(len(self.stocks)),
                        index=self.stocks,
                        columns=self.stocks
                    )
                
                # Step 5: Optimize portfolio
                try:
                    if historical_returns_window is not None:
                        new_weights = optimizer.optimize(
                            expected_returns,
                            cov_matrix,
                            historical_returns=historical_returns_window
                        )
                    else:
                        new_weights = optimizer.optimize(
                            expected_returns,
                            cov_matrix
                        )
                except Exception as e:
                    print(f"Warning: Optimization failed on {date}: {e}")
                    # Fallback to equal weights
                    new_weights = pd.Series(1.0 / len(self.stocks), index=self.stocks)
                
                # Step 6: Apply transaction costs if rebalancing
                if current_weights is not None and transaction_costs > 0:
                    turnover = np.abs(new_weights - current_weights).sum()
                    cost = portfolio_value * turnover * transaction_costs
                    portfolio_value -= cost
                
                current_weights = new_weights
                
                # Step 7: Get actual returns and calculate portfolio return
                if date in self.actual_returns.index:
                    actual = self.actual_returns.loc[date]
                    # Align weights to actual returns
                    aligned_weights = current_weights.reindex(actual.index, fill_value=0.0)
                    aligned_weights = aligned_weights / aligned_weights.sum()  # Renormalize
                    
                    # Calculate portfolio return
                    portfolio_return = (aligned_weights * actual).sum()
                    portfolio_value *= (1 + portfolio_return)
                else:
                    portfolio_return = 0.0
                
                # Store results
                results.append({
                    'Date': date,
                    'Portfolio_Return': portfolio_return,
                    'Portfolio_Value': portfolio_value,
                    'Weights': current_weights.to_dict()
                })
                
                self.portfolio_weights[date] = current_weights
                self.portfolio_returns.append(portfolio_return)
                self.portfolio_values.append(portfolio_value)
                self.dates.append(date)
                
            except Exception as e:
                print(f"Error processing {date}: {e}")
                continue
        
        return pd.DataFrame(results)
    
    def calculate_metrics(self) -> Dict[str, float]:
        """
        Calculate performance metrics from backtest.
        
        Returns
        -------
        dict
            Dictionary of performance metrics
        """
        if len(self.portfolio_returns) == 0:
            return {}
        
        returns = np.array(self.portfolio_returns)
        values = np.array(self.portfolio_values)
        
        # Total return
        total_return = (values[-1] / values[0]) - 1 if len(values) > 0 else 0.0
        
        # Annualized return
        num_periods = len(returns)
        if num_periods > 0:
            annualized_return = (1 + total_return) ** (252 / num_periods) - 1
        else:
            annualized_return = 0.0
        
        # Volatility (annualized)
        if len(returns) > 1:
            volatility = np.std(returns) * np.sqrt(252)
        else:
            volatility = 0.0
        
        # Sharpe ratio
        if volatility > 0:
            sharpe_ratio = annualized_return / volatility
        else:
            sharpe_ratio = 0.0
        
        # Maximum drawdown
        if len(values) > 0:
            running_max = np.maximum.accumulate(values)
            drawdowns = (values - running_max) / running_max
            max_drawdown = np.min(drawdowns)
        else:
            max_drawdown = 0.0
        
        # Win rate
        win_rate = np.mean(returns > 0) if len(returns) > 0 else 0.0
        
        return {
            'Total_Return': total_return,
            'Annualized_Return': annualized_return,
            'Volatility': volatility,
            'Sharpe_Ratio': sharpe_ratio,
            'Max_Drawdown': max_drawdown,
            'Win_Rate': win_rate,
            'Num_Periods': num_periods
        }

