"""
Convert classification probabilities to expected returns.

Uses the formula:
μ̂ = p ⋅ r_up + (1 - p) ⋅ r_down

where:
- p = P(up) from classification model
- r_up = average return on days when stock went up (positive returns)
- r_down = average return on days when stock went down (negative/zero returns)
"""

import pandas as pd
import numpy as np
from typing import Optional
from pathlib import Path


class ProbabilityToReturnConverter:
    """
    Convert classification probabilities to expected returns.
    """
    
    def __init__(
        self,
        historical_returns: pd.DataFrame,
        lookback_window: Optional[int] = None
    ):
        """
        Initialize converter.
        
        Parameters
        ----------
        historical_returns : pd.DataFrame
            Historical returns with Date index and Ticker columns
        lookback_window : int, optional
            Number of days to use for calculating r_up and r_down.
            If None, uses all available historical data. Default is None.
        """
        self.historical_returns = historical_returns
        self.lookback_window = lookback_window
    
    def calculate_expected_return(
        self,
        probability: float,
        stock: str,
        current_date: pd.Timestamp,
        historical_returns_window: Optional[pd.DataFrame] = None
    ) -> float:
        """
        Convert probability to expected return.
        
        Parameters
        ----------
        probability : float
            P(up) from classification model
        stock : str
            Stock ticker
        current_date : pd.Timestamp
            Current date (to get historical returns up to this date)
        historical_returns_window : pd.DataFrame, optional
            Pre-filtered historical returns. If None, filters from self.historical_returns.
            
        Returns
        -------
        float
            Expected return μ̂
        """
        # Get historical returns up to current date (no future data)
        # CRITICAL: historical_returns_window should already be filtered to < current_date
        # by the caller, but we double-check here for safety
        if historical_returns_window is None:
            # Filter self.historical_returns to only dates before current_date
            hist_returns = self.historical_returns[
                self.historical_returns.index < current_date
            ]
        else:
            # historical_returns_window should already be filtered, but verify
            hist_returns = historical_returns_window[
                historical_returns_window.index < current_date
            ]
        
        if stock not in hist_returns.columns:
            # If stock not in historical data, use default
            return 0.0
        
        # Get all available historical returns for this stock
        stock_returns = hist_returns[stock].dropna()
        if len(stock_returns) == 0:
            return 0.0
        
        # Use historical data for r_up and r_down calculation
        if self.lookback_window is None:
            # Use all available historical data (entire past)
            stock_returns_window = stock_returns
        else:
            # Use last lookback_window days (if specified)
            stock_returns_window = stock_returns.tail(self.lookback_window)
        
        # Calculate r_up = average of positive returns (up days)
        positive_returns = stock_returns_window[stock_returns_window > 0]
        r_up = positive_returns.mean() if len(positive_returns) > 0 else 0.0
        
        # Calculate r_down = average of negative/zero returns (down days)
        non_positive_returns = stock_returns_window[stock_returns_window <= 0]
        r_down = non_positive_returns.mean() if len(non_positive_returns) > 0 else 0.0
        
        # Convert probability to expected return using the formula
        # μ̂ = p ⋅ r_up + (1 - p) ⋅ r_down
        expected_return = probability * r_up + (1 - probability) * r_down
        
        return expected_return
    
    def convert_probability_matrix_to_returns(
        self,
        probability_matrix: pd.DataFrame,
        historical_returns: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Convert probability matrix (Date x Ticker) to expected returns matrix.
        
        Parameters
        ----------
        probability_matrix : pd.DataFrame
            Probability matrix with Date index and Ticker columns
        historical_returns : pd.DataFrame, optional
            Historical returns. If None, uses self.historical_returns.
            
        Returns
        -------
        pd.DataFrame
            Expected returns matrix with same structure
        """
        if historical_returns is None:
            historical_returns = self.historical_returns
        
        expected_returns = pd.DataFrame(
            index=probability_matrix.index,
            columns=probability_matrix.columns
        )
        
        for date in probability_matrix.index:
            for stock in probability_matrix.columns:
                prob = probability_matrix.loc[date, stock]
                
                # Get historical returns up to this date
                hist_window = historical_returns[
                    historical_returns.index < date
                ]
                
                expected_return = self.calculate_expected_return(
                    probability=prob,
                    stock=stock,
                    current_date=date,
                    historical_returns_window=hist_window
                )
                
                expected_returns.loc[date, stock] = expected_return
        
        return expected_returns

