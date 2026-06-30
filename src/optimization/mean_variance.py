"""
Mean-Variance Portfolio Optimization.

Implements Markowitz mean-variance optimization using CVXPY.
"""

import pandas as pd
import numpy as np
import cvxpy as cp
from typing import Optional
from .base_optimizer import BaseOptimizer

# Import covariance utility - use absolute import since src is in path
try:
    from utils.covariance import estimate_covariance_matrix
except ImportError:
    # Fallback for relative import if needed
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from utils.covariance import estimate_covariance_matrix


class MeanVarianceOptimizer(BaseOptimizer):
    """
    Mean-Variance portfolio optimizer.
    
    Solves:
        maximize: μ^T w - λ w^T Σ w
        subject to: 1^T w = 1
                    w >= 0 (long-only)
                    (optional) w <= w_max (position limits)
    """
    
    def __init__(
        self,
        risk_aversion: float = 1.0,
        long_only: bool = True,
        max_weight: Optional[float] = None
    ):
        """
        Initialize Mean-Variance optimizer.
        
        Parameters
        ----------
        risk_aversion : float
            Risk aversion parameter (lambda). Higher = more risk averse.
        long_only : bool
            If True, enforce long-only constraint (w >= 0)
        max_weight : float, optional
            Maximum weight per asset (e.g., 0.1 for 10% max)
        """
        super().__init__("Mean-Variance")
        self.risk_aversion = risk_aversion
        self.long_only = long_only
        self.max_weight = max_weight
    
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
            Expected returns for each asset
        covariance_matrix : pd.DataFrame
            Covariance matrix of returns (used if historical_returns not provided)
        **kwargs
            Additional parameters:
            - historical_returns: pd.DataFrame, optional
                Historical returns for dynamic covariance estimation (prevents data leakage)
                If provided, covariance is calculated from this instead of using covariance_matrix
            - risk_aversion: Override default risk aversion
            - target_return: Target return constraint (optional)
            - target_risk: Target risk constraint (optional)
            - covariance_window: int, optional
                Window size for covariance estimation from historical_returns (default: use all provided)
            
        Returns
        -------
        pd.Series
            Optimal portfolio weights
        """
        # Override risk aversion if provided
        risk_aversion = kwargs.get('risk_aversion', self.risk_aversion)
        
        # Check if historical returns are provided (for dynamic covariance calculation)
        historical_returns = kwargs.get('historical_returns', None)
        if historical_returns is not None:
            # Calculate covariance from historical returns (no data leakage)
            # Align assets between expected returns and historical returns
            hist_assets = historical_returns.columns.intersection(expected_returns.index)
            if len(hist_assets) == 0:
                raise ValueError("No common assets between expected returns and historical returns")
            
            # Use only assets that are in both
            hist_returns_aligned = historical_returns.loc[:, hist_assets]
            
            # Estimate covariance from historical returns
            covariance_window = kwargs.get('covariance_window', None)
            Sigma_df = estimate_covariance_matrix(
                hist_returns_aligned,
                method='sample',
                window=covariance_window
            )
            
            # Align with expected returns
            assets = expected_returns.index.intersection(Sigma_df.index)
            assets = assets.intersection(Sigma_df.columns)
            
            if len(assets) == 0:
                raise ValueError("No common assets after covariance estimation")
            
            mu = expected_returns.loc[assets].values
            Sigma = Sigma_df.loc[assets, assets].values
        else:
            # Use provided covariance matrix (backward compatibility)
            # Align expected returns and covariance matrix
            assets = expected_returns.index.intersection(covariance_matrix.index)
            assets = assets.intersection(covariance_matrix.columns)
            
            if len(assets) == 0:
                raise ValueError("No common assets between expected returns and covariance matrix")
            
            mu = expected_returns.loc[assets].values
            Sigma = covariance_matrix.loc[assets, assets].values
        
        n = len(assets)
        
        # Decision variable: portfolio weights
        w = cp.Variable(n)
        
        # Objective: maximize μ^T w - λ w^T Σ w
        objective = cp.Maximize(mu.T @ w - risk_aversion * cp.quad_form(w, Sigma))
        
        # Constraints
        constraints = [
            cp.sum(w) == 1,  # Fully invested
        ]
        
        if self.long_only:
            constraints.append(w >= 0)  # Long-only
        
        if self.max_weight is not None:
            constraints.append(w <= self.max_weight)  # Position limits
        
        # Optional: target return constraint
        if 'target_return' in kwargs:
            constraints.append(mu.T @ w >= kwargs['target_return'])
        
        # Optional: target risk constraint
        if 'target_risk' in kwargs:
            constraints.append(cp.quad_form(w, Sigma) <= kwargs['target_risk']**2)
        
        # Solve - try multiple solvers (Gurobi first if available, then open-source)
        problem = cp.Problem(objective, constraints)
        
        # Try solvers in order of preference
        # Gurobi is commercial but faster and more robust; open-source solvers as fallback
        solvers = []
        try:
            import gurobipy
            solvers.append(cp.GUROBI)
        except ImportError:
            pass  # Gurobi not available, use open-source solvers
        
        # Add open-source solvers as fallback
        solvers.extend([cp.ECOS, cp.OSQP, cp.SCS, cp.CLARABEL])
        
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
            raise RuntimeError(f"Optimization failed with status: {problem.status}")
        
        # Store results
        self.weights = pd.Series(w.value, index=assets)
        self.expected_return = self.get_portfolio_return(self.weights, expected_returns.loc[assets])
        self.portfolio_variance = self.get_portfolio_variance(self.weights, covariance_matrix.loc[assets, assets])
        
        return self.weights

