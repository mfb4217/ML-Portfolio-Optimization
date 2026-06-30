"""
Covariance matrix estimation utilities.
"""

import pandas as pd
import numpy as np
from typing import Optional


def estimate_covariance_matrix(
    returns: pd.DataFrame,
    method: str = 'sample',
    window: Optional[int] = None,
    shrinkage: Optional[float] = None
) -> pd.DataFrame:
    """
    Estimate covariance matrix from historical returns.
    
    Parameters
    ----------
    returns : pd.DataFrame
        Historical returns (Date x Ticker)
    method : str
        Estimation method: 'sample', 'exponential', 'ledoit_wolf'
    window : int, optional
        Rolling window size. If None, uses all data.
    shrinkage : float, optional
        Shrinkage parameter for Ledoit-Wolf (0-1)
        
    Returns
    -------
    pd.DataFrame
        Covariance matrix (Ticker x Ticker)
    """
    if window is not None:
        # Use rolling window - take the last window of data
        if method == 'sample':
            # Use the last window of data for covariance calculation
            recent_returns = returns.iloc[-window:]
            cov_matrix = recent_returns.cov()
        else:
            # For other methods, use the last window of data
            recent_returns = returns.iloc[-window:]
            return estimate_covariance_matrix(recent_returns, method=method)
    else:
        # Use all data
        if method == 'sample':
            cov_matrix = returns.cov()
        elif method == 'exponential':
            # Exponentially weighted covariance
            # ewm().cov() returns a MultiIndex DataFrame, extract the last covariance matrix
            span = window or 60
            ewm_cov = returns.ewm(span=span).cov()
            # Get the last date's covariance matrix
            last_date = ewm_cov.index.get_level_values(0).max()
            last_cov = ewm_cov.xs(last_date, level=0)
            cov_matrix = last_cov
        elif method == 'ledoit_wolf':
            from sklearn.covariance import LedoitWolf
            lw = LedoitWolf()
            lw.fit(returns.values)
            cov_matrix = pd.DataFrame(
                lw.covariance_,
                index=returns.columns,
                columns=returns.columns
            )
        else:
            raise ValueError(f"Unknown method: {method}")
    
    return cov_matrix


def estimate_correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """
    Estimate correlation matrix from historical returns.
    
    Parameters
    ----------
    returns : pd.DataFrame
        Historical returns (Date x Ticker)
        
    Returns
    -------
    pd.DataFrame
        Correlation matrix (Ticker x Ticker)
    """
    return returns.corr()

