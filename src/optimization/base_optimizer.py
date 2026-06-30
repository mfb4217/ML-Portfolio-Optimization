"""
Base class for portfolio optimizers.
"""

from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
from typing import Optional, Dict


class BaseOptimizer(ABC):
    """
    Base class for portfolio optimization methods.
    """
    
    def __init__(self, name: str):
        """
        Initialize optimizer.
        
        Parameters
        ----------
        name : str
            Name of the optimization method
        """
        self.name = name
        self.weights = None
        self.expected_return = None
        self.portfolio_variance = None
    
    @abstractmethod
    def optimize(
        self,
        expected_returns: pd.Series,
        covariance_matrix: pd.DataFrame,
        **kwargs
    ) -> pd.Series:
        """
        Optimize portfolio weights.
        
        Parameters
        ----------
        expected_returns : pd.Series
            Expected returns for each asset (index = ticker)
        covariance_matrix : pd.DataFrame
            Covariance matrix of returns (index/columns = tickers)
        **kwargs
            Additional parameters specific to each optimizer
            
        Returns
        -------
        pd.Series
            Optimal portfolio weights (index = ticker)
        """
        pass
    
    def get_portfolio_return(self, weights: pd.Series, expected_returns: pd.Series) -> float:
        """
        Calculate expected portfolio return.
        
        Parameters
        ----------
        weights : pd.Series
            Portfolio weights
        expected_returns : pd.Series
            Expected returns
            
        Returns
        -------
        float
            Expected portfolio return
        """
        return (weights * expected_returns).sum()
    
    def get_portfolio_variance(
        self,
        weights: pd.Series,
        covariance_matrix: pd.DataFrame
    ) -> float:
        """
        Calculate portfolio variance.
        
        Parameters
        ----------
        weights : pd.Series
            Portfolio weights
        covariance_matrix : pd.DataFrame
            Covariance matrix
            
        Returns
        -------
        float
            Portfolio variance
        """
        return weights.T @ covariance_matrix @ weights
    
    def get_portfolio_std(
        self,
        weights: pd.Series,
        covariance_matrix: pd.DataFrame
    ) -> float:
        """
        Calculate portfolio standard deviation.
        
        Parameters
        ----------
        weights : pd.Series
            Portfolio weights
        covariance_matrix : pd.DataFrame
            Covariance matrix
            
        Returns
        -------
        float
            Portfolio standard deviation
        """
        return np.sqrt(self.get_portfolio_variance(weights, covariance_matrix))
    
    def get_sharpe_ratio(
        self,
        weights: pd.Series,
        expected_returns: pd.Series,
        covariance_matrix: pd.DataFrame,
        risk_free_rate: float = 0.0
    ) -> float:
        """
        Calculate Sharpe ratio.
        
        Parameters
        ----------
        weights : pd.Series
            Portfolio weights
        expected_returns : pd.Series
            Expected returns
        covariance_matrix : pd.DataFrame
            Covariance matrix
        risk_free_rate : float
            Risk-free rate (default: 0.0)
            
        Returns
        -------
        float
            Sharpe ratio
        """
        portfolio_return = self.get_portfolio_return(weights, expected_returns)
        portfolio_std = self.get_portfolio_std(weights, covariance_matrix)
        
        if portfolio_std == 0:
            return np.inf if portfolio_return > risk_free_rate else -np.inf
        
        return (portfolio_return - risk_free_rate) / portfolio_std

