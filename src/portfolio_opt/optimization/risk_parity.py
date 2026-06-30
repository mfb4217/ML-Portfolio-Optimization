"""
Risk Parity Portfolio Optimization.

Risk parity allocates capital so that each asset contributes equally to portfolio risk.
"""

import pandas as pd
import numpy as np
import cvxpy as cp
from typing import Optional
from .base_optimizer import BaseOptimizer


class RiskParityOptimizer(BaseOptimizer):
    """
    Risk Parity portfolio optimizer.
    
    Allocates weights so that each asset's contribution to portfolio risk is equal.
    """
    
    def __init__(
        self,
        long_only: bool = True,
        max_weight: Optional[float] = None
    ):
        """
        Initialize Risk Parity optimizer.
        
        Parameters
        ----------
        long_only : bool
            If True, enforce long-only constraint
        max_weight : float, optional
            Maximum weight per asset
        """
        super().__init__("Risk Parity")
        self.long_only = long_only
        self.max_weight = max_weight
    
    def optimize(
        self,
        expected_returns: pd.Series,
        covariance_matrix: pd.DataFrame,
        **kwargs
    ) -> pd.Series:
        """
        Optimize portfolio weights using Risk Parity.
        
        Parameters
        ----------
        expected_returns : pd.Series
            Expected returns (not used in risk parity, but kept for interface)
        covariance_matrix : pd.DataFrame
            Covariance matrix of returns
        **kwargs
            Additional parameters (ignored)
            
        Returns
        -------
        pd.Series
            Optimal portfolio weights
        """
        # Align assets
        assets = expected_returns.index.intersection(covariance_matrix.index)
        assets = assets.intersection(covariance_matrix.columns)
        
        if len(assets) == 0:
            raise ValueError("No common assets between expected returns and covariance matrix")
        
        Sigma = covariance_matrix.loc[assets, assets].values
        n = len(assets)
        
        # Decision variable: portfolio weights
        w = cp.Variable(n)
        
        # Portfolio volatility
        portfolio_vol = cp.quad_form(w, Sigma)
        
        # Risk contribution of each asset: w_i * (Sigmaw)_i / sigma_p
        # For risk parity, we want all risk contributions to be equal
        # This is equivalent to minimizing the variance of risk contributions
        
        # Alternative formulation: minimize sum of squared differences from equal risk
        # We use an iterative approach or approximate with a convex formulation
        
        # Simple approximation: minimize variance of risk contributions
        # Risk contribution of asset i: w_i * (Sigmaw)_i
        risk_contributions = cp.multiply(w, Sigma @ w)
        
        # Objective: minimize variance of risk contributions
        # This encourages equal risk contributions
        mean_rc = cp.sum(risk_contributions) / n
        objective = cp.Minimize(cp.sum_squares(risk_contributions - mean_rc))
        
        # Constraints
        constraints = [
            cp.sum(w) == 1,  # Fully invested
            portfolio_vol >= 1e-6,  # Avoid division by zero
        ]
        
        if self.long_only:
            constraints.append(w >= 0)
        
        if self.max_weight is not None:
            constraints.append(w <= self.max_weight)
        
        # Solve - try multiple solvers
        problem = cp.Problem(objective, constraints)
        
        # Try solvers in order of preference
        solvers = [cp.ECOS, cp.OSQP, cp.SCS, cp.CLARABEL]
        solved = False
        
        for solver in solvers:
            try:
                problem.solve(solver=solver, verbose=False)
                if problem.status in ['optimal', 'optimal_inaccurate']:
                    solved = True
                    break
            except:
                continue
        
        if not solved:
            # Fallback to inverse volatility weighting
            return self._inverse_volatility_weights(covariance_matrix.loc[assets, assets])
        
        # Store results
        self.weights = pd.Series(w.value, index=assets)
        self.expected_return = self.get_portfolio_return(self.weights, expected_returns.loc[assets])
        self.portfolio_variance = self.get_portfolio_variance(self.weights, covariance_matrix.loc[assets, assets])
        
        return self.weights
    
    def _inverse_volatility_weights(self, covariance_matrix: pd.DataFrame) -> pd.Series:
        """
        Fallback: inverse volatility weighting (simpler risk parity approximation).
        
        Parameters
        ----------
        covariance_matrix : pd.DataFrame
            Covariance matrix
            
        Returns
        -------
        pd.Series
            Portfolio weights
        """
        # Get volatilities (diagonal of covariance matrix)
        volatilities = np.sqrt(np.diag(covariance_matrix.values))
        
        # Inverse volatility weights
        inv_vol = 1.0 / (volatilities + 1e-8)
        weights = inv_vol / inv_vol.sum()
        
        return pd.Series(weights, index=covariance_matrix.index)

