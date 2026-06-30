"""
Conditional Value at Risk (CVaR) Portfolio Optimization.

Implements CVaR optimization using CVXPY.
"""

import pandas as pd
import numpy as np
import cvxpy as cp
from typing import Optional
from .base_optimizer import BaseOptimizer


class CVaROptimizer(BaseOptimizer):
    """
    Conditional Value at Risk (CVaR) portfolio optimizer.
    
    CVaR (also called Expected Shortfall) is the expected loss given that
    the loss exceeds the VaR threshold.
    
    Solves:
        minimize: CVaR_α(w)
        subject to: 1^T w = 1
                    μ^T w >= target_return (optional)
                    w >= 0 (long-only)
    """
    
    def __init__(
        self,
        confidence_level: float = 0.95,
        long_only: bool = True,
        max_weight: Optional[float] = None,
        risk_aversion: float = 1.0,
        use_mean_cvar: bool = True,
        min_return: float = 0.0
    ):
        """
        Initialize CVaR optimizer.
        
        Parameters
        ----------
        confidence_level : float
            Confidence level for CVaR (e.g., 0.95 for 95% CVaR)
        long_only : bool
            If True, enforce long-only constraint
        max_weight : float, optional
            Maximum weight per asset
        risk_aversion : float
            Risk aversion parameter for mean-CVaR optimization.
            Higher values prioritize risk reduction over return.
            Only used if use_mean_cvar=True.
        use_mean_cvar : bool
            If True, uses mean-CVaR optimization (minimize CVaR - lambda * expected_return).
            If False, uses pure CVaR minimization (ignores expected returns).
        """
        super().__init__("CVaR")
        self.confidence_level = confidence_level
        self.alpha = 1 - confidence_level  # Tail probability
        self.long_only = long_only
        self.max_weight = max_weight
        self.risk_aversion = risk_aversion
        self.use_mean_cvar = use_mean_cvar
        self.min_return = min_return
    
    def optimize(
        self,
        expected_returns: pd.Series,
        covariance_matrix: pd.DataFrame,
        historical_returns: Optional[pd.DataFrame] = None,
        **kwargs
    ) -> pd.Series:
        """
        Optimize portfolio weights using CVaR.
        
        Parameters
        ----------
        expected_returns : pd.Series
            Expected returns for each asset
        covariance_matrix : pd.DataFrame
            Covariance matrix of returns
        historical_returns : pd.DataFrame, optional
            Historical returns (scenarios) for CVaR calculation.
            If None, uses covariance matrix to generate scenarios.
        **kwargs
            Additional parameters:
            - target_return: Minimum expected return
            - n_scenarios: Number of scenarios if generating from covariance
            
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
        
        mu = expected_returns.loc[assets].values
        n = len(assets)
        
        # Generate scenarios if not provided
        if historical_returns is None:
            n_scenarios = kwargs.get('n_scenarios', 1000)
            # Generate scenarios from multivariate normal
            Sigma = covariance_matrix.loc[assets, assets].values
            # Ensure positive semi-definite
            Sigma = (Sigma + Sigma.T) / 2
            # Add small regularization for numerical stability
            Sigma += np.eye(len(assets)) * 1e-6
            try:
                scenarios = np.random.multivariate_normal(mu, Sigma, n_scenarios)
            except np.linalg.LinAlgError:
                # If covariance is not positive definite, use diagonal approximation
                diag_var = np.diag(Sigma)
                scenarios = np.random.normal(mu, np.sqrt(np.maximum(diag_var, 1e-6)), (n_scenarios, len(assets)))
        else:
            # Use provided historical returns
            # Align assets
            hist_assets = historical_returns.columns.intersection(assets)
            if len(hist_assets) == 0:
                raise ValueError("No common assets between historical returns and expected returns")
            scenarios = historical_returns.loc[:, hist_assets].values
            # If some assets are missing, pad with zeros
            if len(hist_assets) < len(assets):
                missing = assets.difference(hist_assets)
                scenarios_padded = np.zeros((len(scenarios), len(assets)))
                asset_map = {asset: i for i, asset in enumerate(assets)}
                hist_map = {asset: i for i, asset in enumerate(hist_assets)}
                for asset in hist_assets:
                    scenarios_padded[:, asset_map[asset]] = scenarios[:, hist_map[asset]]
                scenarios = scenarios_padded
            n_scenarios = len(scenarios)
        
        # Decision variables
        w = cp.Variable(n)  # Portfolio weights
        VaR = cp.Variable()  # Value at Risk
        u = cp.Variable(n_scenarios)  # Auxiliary variables for CVaR
        
        # Portfolio returns under each scenario
        portfolio_returns = scenarios @ w
        
        # Expected portfolio return (using predicted returns, not scenarios)
        expected_portfolio_return = mu.T @ w
        
        # CVaR formulation: CVaR = VaR + (1/α) * E[max(0, VaR - portfolio_return)]
        # We use the equivalent formulation with auxiliary variables
        # Note: We minimize the negative of portfolio returns (losses)
        losses = -portfolio_returns  # Losses (negative returns)
        cvar = VaR + (1 / self.alpha) * cp.sum(u) / n_scenarios
        
        # Objective: Mean-CVaR optimization
        # Minimize: CVaR - lambda * expected_return
        # This balances risk (CVaR) and return
        if self.use_mean_cvar:
            # Mean-CVaR: minimize risk-adjusted CVaR
            # Higher risk_aversion = more weight on risk reduction
            objective = cp.Minimize(cvar - self.risk_aversion * expected_portfolio_return)
        else:
            # Pure CVaR minimization (ignores expected returns)
            objective = cp.Minimize(cvar)
        
        # Constraints
        constraints = [
            cp.sum(w) == 1,  # Fully invested
            u >= 0,  # Auxiliary variables non-negative
            u >= losses - VaR,  # CVaR constraint: u >= (loss - VaR)
        ]
        
        # Add constraint to ensure VaR is reasonable (not unbounded)
        # VaR should be at least the minimum loss and at most the maximum loss
        min_loss = np.min(-scenarios @ np.ones(n) / n)  # Equal weight portfolio minimum loss
        max_loss = np.max(-scenarios @ np.ones(n) / n)  # Equal weight portfolio maximum loss
        constraints.append(VaR >= min_loss - 1.0)  # Allow some flexibility
        constraints.append(VaR <= max_loss + 1.0)
        
        if self.long_only:
            constraints.append(w >= 0)
        
        if self.max_weight is not None:
            constraints.append(w <= self.max_weight)
        
        # Optional: target return constraint
        if 'target_return' in kwargs:
            constraints.append(expected_portfolio_return >= kwargs['target_return'])
        
        # Add minimum expected return constraint if using mean-CVaR
        # This ensures we don't just minimize risk without considering return
        # Note: We make this constraint soft - if infeasible, we'll relax it
        if self.use_mean_cvar:
            # Use min_return from kwargs if provided, otherwise use instance default
            min_return = kwargs.get('min_return', self.min_return)
            # Only add constraint if min_return is positive and reasonable
            # For monthly returns, even 0% might be too strict, so we use a small negative value
            if min_return is not None and min_return > -0.1:  # Allow small negative returns
                # Make constraint less strict - use a small buffer
                constraints.append(expected_portfolio_return >= min_return - 0.01)
        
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
        solvers.extend([cp.OSQP, cp.SCS, cp.CLARABEL])
        
        solved = False
        last_status = None
        
        for solver in solvers:
            try:
                problem.solve(solver=solver, verbose=False, max_iter=10000)
                last_status = problem.status
                if problem.status in ['optimal', 'optimal_inaccurate']:
                    solved = True
                    break
            except Exception as e:
                last_status = str(e)
                continue
        
        if not solved:
            # Try relaxing constraints if infeasible
            if 'infeasible' in str(last_status).lower():
                # Remove minimum return constraint and try again
                constraints_relaxed = [c for c in constraints if not (isinstance(c, cp.constraints.nonpos.NonPos) and 'expected_portfolio_return' in str(c))]
                problem_relaxed = cp.Problem(objective, constraints_relaxed)
                
                # Try Gurobi first if available, then open-source solvers
                relaxed_solvers = []
                try:
                    import gurobipy
                    relaxed_solvers.append(cp.GUROBI)
                except ImportError:
                    pass
                relaxed_solvers.extend([cp.OSQP, cp.SCS, cp.CLARABEL])
                
                for solver in relaxed_solvers:
                    try:
                        problem_relaxed.solve(solver=solver, verbose=False, max_iter=10000)
                        if problem_relaxed.status in ['optimal', 'optimal_inaccurate']:
                            solved = True
                            problem = problem_relaxed
                            break
                    except:
                        continue
            
            if not solved:
                # Fallback to equal weights if optimization fails
                print(f"Warning: CVaR optimization failed with status: {last_status}. Using equal weights.")
                equal_weights = pd.Series(1.0 / n, index=assets)
                self.weights = equal_weights
                self.expected_return = self.get_portfolio_return(equal_weights, expected_returns.loc[assets])
                # Calculate CVaR for equal weights
                portfolio_returns_eq = scenarios @ equal_weights.values
                losses_eq = -portfolio_returns_eq
                var_value_eq = np.percentile(losses_eq, self.confidence_level * 100)
                cvar_value_eq = np.mean(losses_eq[losses_eq >= var_value_eq])
                self.cvar = cvar_value_eq
                return equal_weights
        
        # Store results
        self.weights = pd.Series(w.value, index=assets)
        self.expected_return = self.get_portfolio_return(self.weights, expected_returns.loc[assets])
        
        # Calculate actual CVaR from optimized portfolio
        portfolio_returns_opt = scenarios @ w.value
        losses_opt = -portfolio_returns_opt
        var_value = np.percentile(losses_opt, self.confidence_level * 100)
        cvar_value = np.mean(losses_opt[losses_opt >= var_value])
        self.cvar = cvar_value
        
        return self.weights

