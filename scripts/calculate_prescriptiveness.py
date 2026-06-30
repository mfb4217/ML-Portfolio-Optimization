"""
Calculate coefficient of prescriptiveness for Mean-Variance and CVaR optimizers.

Formula: P = (perfect_info_objective - predicted_objective) / perfect_info_objective

Uses existing backtest results (weights) and calculates objective values.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import ast
import argparse

from portfolio_opt.optimization.mean_variance import MeanVarianceOptimizer
from portfolio_opt.optimization.cvar import CVaROptimizer
from portfolio_opt.utils.covariance import estimate_covariance_matrix
from portfolio_opt.data.classification_prediction_loader import ClassificationPredictionLoader
from portfolio_opt.data.probability_to_return_converter import ProbabilityToReturnConverter

project_root = Path(__file__).resolve().parent.parent


def load_backtest_results(results_dir: Path, method: str) -> pd.DataFrame:
    """Load backtest results for given method."""
    if method == 'mean_variance':
        file = results_dir / "backtest_classification_mean_variance.csv"
    elif method == 'cvar':
        file = results_dir / "backtest_classification_cvar.csv"
    else:
        raise ValueError(f"Unknown method: {method}")
    
    df = pd.read_csv(file, parse_dates=['Date'])
    
    # Parse weights from string to dict
    df['Weights'] = df['Weights'].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
    
    return df


def load_historical_returns(data_dir: Path, test_split_date: str = '2016-11-01') -> pd.DataFrame:
    """Load historical returns (before test period) for covariance estimation."""
    returns_file = data_dir / "returns_43_stocks_common_dates.csv"
    returns_df = pd.read_csv(returns_file, parse_dates=['Date'])
    
    # Only use data before test period
    test_split = pd.to_datetime(test_split_date)
    returns_df = returns_df[returns_df['Date'] < test_split]
    
    returns_matrix = returns_df.pivot(index='Date', columns='Ticker', values='Return')
    return returns_matrix


def load_actual_returns(data_dir: Path, stocks: list) -> pd.DataFrame:
    """Load actual returns for test period."""
    returns_file = data_dir / "returns_43_stocks_common_dates.csv"
    returns_df = pd.read_csv(returns_file, parse_dates=['Date'])
    
    test_split = pd.to_datetime('2016-11-01')
    returns_df = returns_df[
        (returns_df['Ticker'].isin(stocks)) & 
        (returns_df['Date'] >= test_split)
    ]
    
    returns_matrix = returns_df.pivot(index='Date', columns='Ticker', values='Return')
    return returns_matrix


def get_objective_value(optimizer, weights: pd.Series, expected_returns: pd.Series, 
                       covariance_matrix: pd.DataFrame, historical_returns: pd.DataFrame = None):
    """
    Calculate objective value for given weights.
    
    For Mean-Variance: mu'w - lambdaw'Sigmaw (maximization)
    For CVaR: CVaR - lambda*expected_return (minimization)
    """
    if isinstance(optimizer, MeanVarianceOptimizer):
        # Mean-Variance objective: mu'w - lambdaw'Sigmaw
        # Align indices
        common = weights.index.intersection(expected_returns.index)
        common = common.intersection(covariance_matrix.index)
        common = common.intersection(covariance_matrix.columns)
        
        if len(common) == 0:
            return np.nan
        
        mu = expected_returns.loc[common].values
        w = weights.loc[common].values
        Sigma = covariance_matrix.loc[common, common].values
        
        portfolio_return = mu.T @ w
        portfolio_variance = w.T @ Sigma @ w
        objective = portfolio_return - optimizer.risk_aversion * portfolio_variance
        
        return objective
    
    elif isinstance(optimizer, CVaROptimizer):
        # CVaR objective: CVaR - lambda*expected_return
        if historical_returns is None:
            return np.nan
        
        # Align indices
        common = weights.index.intersection(expected_returns.index)
        common = common.intersection(historical_returns.columns)
        
        if len(common) == 0:
            return np.nan
        
        # Get scenarios (historical returns for assets in portfolio)
        scenarios = historical_returns.loc[:, common].values
        
        # Calculate portfolio returns under scenarios
        w_aligned = weights.loc[common].values
        portfolio_returns = scenarios @ w_aligned
        
        # Calculate CVaR
        losses = -portfolio_returns  # Losses (negative returns)
        var_value = np.percentile(losses, optimizer.confidence_level * 100)
        cvar_value = np.mean(losses[losses >= var_value])
        
        # Expected portfolio return
        mu = expected_returns.loc[common].values
        expected_portfolio_return = mu.T @ w_aligned
        
        # CVaR objective: CVaR - lambda*expected_return
        objective = cvar_value - optimizer.risk_aversion * expected_portfolio_return
        
        return objective
    
    else:
        raise ValueError(f"Unknown optimizer type: {type(optimizer)}")


def calculate_prescriptiveness(
    backtest_df: pd.DataFrame,
    actual_returns: pd.DataFrame,
    historical_returns: pd.DataFrame,
    method: str,
    best_models: dict,
    results_dir: Path,
    data_dir: Path,
    risk_aversion: float = 1.0,
    cvar_risk_aversion: float = 1.0,
    cvar_confidence: float = 0.95,
    sample_every: int = 5
):
    """
    Calculate coefficient of prescriptiveness for given method.
    
    Uses existing backtest results (weights from predictions).
    """
    print(f"\n{'='*70}")
    print(f"CALCULATING PRESCRIPTIVENESS FOR {method.upper()}")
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
    
    # Get all stocks from backtest
    first_weights = backtest_df.iloc[0]['Weights']
    stocks = list(first_weights.keys())
    
    # Initialize prediction loader and return converter for predicted case
    prediction_loader = ClassificationPredictionLoader(
        models_dir=results_dir / "models" / "per_stock",
        data_dir=data_dir
    )
    
    return_converter = ProbabilityToReturnConverter(
        historical_returns=historical_returns
    )
    
    # Pre-load ALL predictions at once (much faster than loading per date)
    print("Pre-loading all predictions...")
    predictions_cache = {}
    for stock in stocks:
        try:
            pred_df = prediction_loader.get_probabilities_for_stock(
                stock=stock,
                model_name=best_models[stock],
                dates=None  # Get all dates
            )
            # Store as dictionary for fast lookup: {date: probability}
            predictions_cache[stock] = dict(zip(pred_df['Date'], pred_df['Probability']))
        except Exception as e:
            print(f"  Warning: Could not load predictions for {stock}: {e}")
            predictions_cache[stock] = {}
    
    print(f"Pre-loaded predictions for {len(predictions_cache)} stocks")
    
    # Sample dates to speed up calculation
    if sample_every > 1:
        sampled_df = backtest_df.iloc[::sample_every].copy()
        print(f"Sampling every {sample_every} dates: {len(sampled_df)} dates (from {len(backtest_df)} total)")
    else:
        sampled_df = backtest_df
    
    print(f"Processing {len(sampled_df)} dates with {len(stocks)} stocks...")
    
    # Storage for objective values
    predicted_objectives = []
    perfect_info_objectives = []
    dates_processed = []
    
    # Process each date
    for idx, row in sampled_df.iterrows():
        date = row['Date']
        
        if (idx + 1) % 50 == 0:
            print(f"  Processed {idx+1}/{len(backtest_df)} dates...")
        
        # Get weights from backtest (predicted case)
        weights_dict = row['Weights']
        if not isinstance(weights_dict, dict):
            continue
        
        weights_pred = pd.Series(weights_dict)
        weights_pred = weights_pred[weights_pred.abs() > 1e-10]  # Remove near-zero weights
        
        if len(weights_pred) < 2:
            continue
        
        # Get stocks available on this date
        available_stocks = actual_returns.loc[date].dropna().index.tolist()
        available_stocks = [s for s in available_stocks if s in weights_pred.index]
        
        if len(available_stocks) < 2:
            continue
        
        # Get historical returns up to this date (for covariance)
        hist_up_to_date = historical_returns[historical_returns.index < date]
        if len(hist_up_to_date) < 20:  # Need enough data for covariance
            continue
        
        # Filter to available stocks
        hist_up_to_date = hist_up_to_date.loc[:, available_stocks]
        
        # Estimate covariance matrix
        try:
            cov_matrix = estimate_covariance_matrix(hist_up_to_date, method='sample')
        except:
            continue
        
        # Align with weights
        common_stocks = weights_pred.index.intersection(cov_matrix.index)
        common_stocks = common_stocks.intersection(cov_matrix.columns)
        common_stocks = [s for s in common_stocks if s in available_stocks]
        
        if len(common_stocks) < 2:
            continue
        
        weights_pred_aligned = weights_pred.loc[common_stocks]
        weights_pred_aligned = weights_pred_aligned / weights_pred_aligned.sum()  # Renormalize
        cov_matrix_aligned = cov_matrix.loc[common_stocks, common_stocks]
        hist_aligned = hist_up_to_date.loc[:, common_stocks]
        
        # === PREDICTED CASE: Calculate objective with predicted weights ===
        # Reconstruct predicted expected returns from predictions (using cache)
        predicted_expected_returns = pd.Series(index=common_stocks, dtype=float)
        
        for stock in common_stocks:
            try:
                # Get probability from cache (much faster than Julia call)
                if stock not in predictions_cache or date not in predictions_cache[stock]:
                    continue
                
                probability = predictions_cache[stock][date]
                
                # Convert to expected return
                expected_return = return_converter.calculate_expected_return(
                    stock=stock,
                    probability=probability,
                    current_date=date
                )
                
                predicted_expected_returns[stock] = expected_return
                
            except Exception:
                continue
        
        if len(predicted_expected_returns.dropna()) < 2:
            continue
        
        predicted_expected_returns = predicted_expected_returns.dropna()
        common_stocks_pred = predicted_expected_returns.index.intersection(weights_pred_aligned.index)
        common_stocks_pred = common_stocks_pred.intersection(cov_matrix_aligned.index)
        
        if len(common_stocks_pred) < 2:
            continue
        
        weights_pred_final = weights_pred_aligned.loc[common_stocks_pred]
        weights_pred_final = weights_pred_final / weights_pred_final.sum()  # Renormalize
        predicted_expected_returns_final = predicted_expected_returns.loc[common_stocks_pred]
        cov_matrix_final = cov_matrix_aligned.loc[common_stocks_pred, common_stocks_pred]
        hist_final = hist_aligned.loc[:, common_stocks_pred]
        
        try:
            obj_pred = get_objective_value(
                optimizer, weights_pred_final, predicted_expected_returns_final,
                cov_matrix_final, hist_final
            )
            
            if np.isnan(obj_pred):
                continue
                
            predicted_objectives.append(obj_pred)
        except Exception:
            continue
        
        # Update common_stocks for perfect info case
        common_stocks = common_stocks_pred
        
        # === PERFECT INFO CASE: Optimize with actual returns ===
        perfect_info_returns = actual_returns.loc[date, common_stocks].dropna()
        
        if len(perfect_info_returns) < 2:
            continue
        
        # Re-optimize with perfect info
        try:
            if method == 'mean_variance':
                weights_perfect = optimizer.optimize(
                    expected_returns=perfect_info_returns,
                    covariance_matrix=cov_matrix_final,
                    historical_returns=hist_final
                )
            else:  # CVaR
                weights_perfect = optimizer.optimize(
                    expected_returns=perfect_info_returns,
                    covariance_matrix=cov_matrix_final,
                    historical_returns=hist_final
                )
            
            # Calculate objective value with perfect info
            obj_perfect = get_objective_value(
                optimizer, weights_perfect, perfect_info_returns,
                cov_matrix_final, hist_final
            )
            
            if np.isnan(obj_perfect):
                continue
                
            perfect_info_objectives.append(obj_perfect)
            dates_processed.append(date)
            
        except Exception:
            continue
    
    # Align arrays
    min_len = min(len(predicted_objectives), len(perfect_info_objectives))
    predicted_objectives = np.array(predicted_objectives[:min_len])
    perfect_info_objectives = np.array(perfect_info_objectives[:min_len])
    
    if len(predicted_objectives) == 0:
        print("ERROR: No valid objective values calculated!")
        return None
    
    # Calculate P = (perfect_info - predicted) / perfect_info
    prescriptiveness = (perfect_info_objectives - predicted_objectives) / perfect_info_objectives
    
    # Calculate statistics
    mean_p = np.mean(prescriptiveness)
    std_p = np.std(prescriptiveness)
    median_p = np.median(prescriptiveness)
    
    print(f"\nResults for {method.upper()}:")
    print(f"  Number of dates processed: {len(predicted_objectives)}")
    print(f"  Mean predicted objective: {np.mean(predicted_objectives):.6f}")
    print(f"  Mean perfect info objective: {np.mean(perfect_info_objectives):.6f}")
    print("\n  Coefficient of Prescriptiveness (P):")
    print(f"    Mean: {mean_p:.6f}")
    print(f"    Median: {median_p:.6f}")
    print(f"    Std: {std_p:.6f}")
    print(f"    Min: {np.min(prescriptiveness):.6f}")
    print(f"    Max: {np.max(prescriptiveness):.6f}")
    
    return {
        'method': method,
        'prescriptiveness': prescriptiveness,
        'mean_p': mean_p,
        'std_p': std_p,
        'median_p': median_p,
        'predicted_objectives': predicted_objectives,
        'perfect_info_objectives': perfect_info_objectives,
        'dates': dates_processed[:min_len]
    }


def main():
    parser = argparse.ArgumentParser(description='Calculate coefficient of prescriptiveness')
    parser.add_argument('--method', type=str, choices=['mean_variance', 'cvar', 'both'],
                       default='both', help='Optimization method(s) to evaluate')
    parser.add_argument('--risk-aversion', type=float, default=1.0,
                       help='Risk aversion for Mean-Variance')
    parser.add_argument('--cvar-risk-aversion', type=float, default=1.0,
                       help='Risk aversion for CVaR')
    parser.add_argument('--cvar-confidence', type=float, default=0.95,
                       help='Confidence level for CVaR')
    parser.add_argument('--sample-every', type=int, default=5,
                       help='Process every Nth date to speed up (default: 5, i.e., every 5th date)')
    
    args = parser.parse_args()
    
    # Set up paths
    project_root = Path(__file__).parent.parent
    data_dir = project_root / "data" / "processed"
    results_dir = project_root / "results"
    
    # Load data
    print("Loading data...")
    
    # Get stocks from backtest file
    if args.method in ['mean_variance', 'both']:
        mv_df = load_backtest_results(results_dir, 'mean_variance')
        first_weights = mv_df.iloc[0]['Weights']
        stocks = list(first_weights.keys())
    else:
        cvar_df = load_backtest_results(results_dir, 'cvar')
        first_weights = cvar_df.iloc[0]['Weights']
        stocks = list(first_weights.keys())
    
    actual_returns = load_actual_returns(data_dir, stocks)
    historical_returns = load_historical_returns(data_dir)
    
    print(f"Loaded {len(stocks)} stocks")
    print(f"Loaded {len(actual_returns)} test dates")
    print(f"Loaded {len(historical_returns)} historical dates")
    
    # Calculate prescriptiveness
    results = {}
    
    # Load best models
    best_models_df = pd.read_csv(results_dir / "best_models_per_stock.csv")
    best_models = dict(zip(best_models_df['Stock'], best_models_df['Best_Model']))
    
    if args.method in ['mean_variance', 'both']:
        mv_df = load_backtest_results(results_dir, 'mean_variance')
        results['mean_variance'] = calculate_prescriptiveness(
            mv_df, actual_returns, historical_returns,
            'mean_variance', best_models, results_dir, data_dir,
            args.risk_aversion, args.cvar_risk_aversion, args.cvar_confidence,
            args.sample_every
        )
    
    if args.method in ['cvar', 'both']:
        cvar_df = load_backtest_results(results_dir, 'cvar')
        results['cvar'] = calculate_prescriptiveness(
            cvar_df, actual_returns, historical_returns,
            'cvar', best_models, results_dir, data_dir,
            args.risk_aversion, args.cvar_risk_aversion, args.cvar_confidence,
            args.sample_every
        )
    
    # Save results
    output_file = results_dir / "prescriptiveness_results.csv"
    output_data = []
    
    for method, result in results.items():
        if result is None:
            continue
        output_data.append({
            'Method': method,
            'Mean_P': result['mean_p'],
            'Median_P': result['median_p'],
            'Std_P': result['std_p'],
            'Min_P': np.min(result['prescriptiveness']),
            'Max_P': np.max(result['prescriptiveness']),
            'N_Dates': len(result['prescriptiveness'])
        })
    
    if output_data:
        output_df = pd.DataFrame(output_data)
        output_df.to_csv(output_file, index=False)
        print(f"\nSaved results to {output_file}")


if __name__ == "__main__":
    main()
