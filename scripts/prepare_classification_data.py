"""
Prepare data for next-day direction prediction (binary classification).

This script:
1. Loads stock data
2. Creates features (using existing feature engineering)
3. Creates binary direction target (1 if next-day return > 0, else 0)
4. Converts panel data to flat DataFrame for Julia/IAI
5. Saves train/val/test splits to CSV files
"""

from pathlib import Path
import pandas as pd
import numpy as np
import argparse
import pickle
from sklearn.preprocessing import StandardScaler

from portfolio_opt.config import load_config
from portfolio_opt.data.kaggle_loader import KaggleDataLoader
from portfolio_opt.features.enhanced_features import EnhancedFeatureEngineer

project_root = Path(__file__).resolve().parent.parent


def create_direction_target(returns_panel: pd.DataFrame, horizon: int = 1) -> pd.Series:
    """
    Create binary direction target: 1 if return[t+horizon] > 0, else 0.
    
    Parameters
    ----------
    returns_panel : pd.DataFrame
        Returns panel with MultiIndex (Date, Ticker)
    horizon : int
        Prediction horizon (1 for next-day)
        
    Returns
    -------
    pd.Series
        Binary direction target with same MultiIndex
    """
    # Get next-day return
    next_return = returns_panel['Return'].shift(-horizon)
    
    # Convert to binary: 1 if positive, 0 otherwise
    direction = (next_return > 0).astype(int)
    direction.name = 'Direction'
    
    return direction


def prepare_data_for_classification(
    num_stocks: int,
    test_split_date: str,
    min_days: int,
    top_features: int,
    feature_params: dict,
    selection_weights: dict,
    start_date: str,
    end_date: str,
    val_fraction: float = 0.2,
    seed: int = 15095,
):
    """
    Prepare data for binary classification (next-day direction prediction).

    Parameters
    ----------
    num_stocks : int
        Number of stocks to use.
    test_split_date : str
        Date to split test set (format: 'YYYY-MM-DD').
    min_days : int
        Minimum days of data required per stock.
    top_features : int
        Number of top features to select.
    feature_params : dict
        Keyword arguments passed to EnhancedFeatureEngineer.
    selection_weights : dict
        Weights for the combined feature-selection score, with keys
        'f_test_weight', 'mutual_info_weight', and 'correlation_weight'.
    start_date, end_date : str
        Date range used when loading from raw files.
    val_fraction : float
        Fraction of the pre-test period reserved for validation.
    seed : int
        Random seed for reproducible feature selection.
    """
    print("="*70)
    print("PREPARING DATA FOR NEXT-DAY DIRECTION PREDICTION")
    print("="*70)
    
    # Step 1: Load selected stocks (use 43 stocks with longest date ranges)
    print("\n[Step 1] Loading selected stocks...")
    # Try to load the 43 stocks we saved
    selected_path_43 = project_root / "data" / "processed" / "selected_stocks_43.csv"
    selected_path_default = project_root / "data" / "processed" / "selected_stocks.csv"
    
    if selected_path_43.exists():
        selected_df = pd.read_csv(selected_path_43)
        tickers = selected_df['Ticker'].tolist()
        print(f"Loaded {len(tickers)} stocks from {selected_path_43} (43 stocks with longest date ranges)")
    elif selected_path_default.exists():
        selected_df = pd.read_csv(selected_path_default)
        tickers = selected_df['Ticker'].head(num_stocks).tolist()
        print(f"Loaded {len(tickers)} stocks from {selected_path_default}")
    else:
        print(f"Selected stocks file not found. Loading {num_stocks} stocks directly...")
        # Explicitly point to Project/data/raw where Kaggle data is stored
        data_dir = project_root / "data" / "raw"
        loader = KaggleDataLoader(data_dir=data_dir)
        all_tickers = loader.list_available_tickers()
        tickers = all_tickers[:num_stocks]
    
    # Step 2: Load price and return data
    print("\n[Step 2] Loading price and return data...")
    # Try to load from saved files first (for 43 stocks)
    prices_path = project_root / "data" / "processed" / "prices_43_stocks_common_dates.csv"
    returns_path = project_root / "data" / "processed" / "returns_43_stocks_common_dates.csv"
    
    if prices_path.exists() and returns_path.exists() and len(tickers) == 43:
        print("Loading from saved files (43 stocks, common dates only)...")
        prices_df = pd.read_csv(prices_path)
        returns_df = pd.read_csv(returns_path)
        
        # Convert to panel format (MultiIndex: Date, Ticker)
        prices_df['Date'] = pd.to_datetime(prices_df['Date'])
        returns_df['Date'] = pd.to_datetime(returns_df['Date'])
        
        prices = prices_df.set_index(['Date', 'Ticker'])
        returns = returns_df.set_index(['Date', 'Ticker'])
        
        print(f"Loaded: {len(prices)} price records, {len(returns)} return records")
        print(f"  Date range: {prices.index.get_level_values('Date').min()} to {prices.index.get_level_values('Date').max()}")
    else:
        # Load from raw files
        print("Loading from raw data files...")
        # Explicitly point to Project/data/raw where Kaggle data is stored
        data_dir = project_root / "data" / "raw"
        loader = KaggleDataLoader(data_dir=data_dir)
        
        prices = loader.load_multiple_tickers(
            tickers,
            min_days=min_days,
            start_date=start_date,
            end_date=end_date,
            verbose=True
        )
        
        returns = loader.create_returns_panel(prices, method='log')
    
    print(f"Loaded data: {len(prices)} rows, {len(prices.index.get_level_values('Ticker').unique())} stocks")
    
    # Step 3: Create features
    print("\n[Step 3] Creating features...")
    fe = EnhancedFeatureEngineer(**feature_params)
    
    # Create features (but don't create target yet - we'll do direction separately)
    X = fe.create_enhanced_features_for_panel(prices, returns)
    print(f"Created {X.shape[1]} features")
    
    # Step 4: Create binary direction target
    print("\n[Step 4] Creating binary direction target (next-day)...")
    y = create_direction_target(returns, horizon=1)
    
    # Align X and y
    aligned = pd.concat([X, y], axis=1)
    aligned.columns = list(X.columns) + ['Direction']
    aligned = aligned.dropna()
    
    X_clean = aligned[X.columns]
    y_clean = aligned['Direction']
    
    print(f"Created direction target: {y_clean.sum()} positive ({y_clean.mean()*100:.2f}%), {len(y_clean) - y_clean.sum()} negative")
    
    # Step 5: Time-based splitting
    print("\n[Step 5] Splitting data by date...")
    dates = X_clean.index.get_level_values('Date').unique().sort_values()
    test_split = pd.to_datetime(test_split_date)
    
    train_dates = dates[dates < test_split]
    val_split_idx = int(len(train_dates) * (1 - val_fraction))
    val_dates = train_dates[val_split_idx:]
    train_dates = train_dates[:val_split_idx]
    test_dates = dates[dates >= test_split]
    
    print(f"  Train: {train_dates.min()} to {train_dates.max()} ({len(train_dates)} dates)")
    print(f"  Val:   {val_dates.min()} to {val_dates.max()} ({len(val_dates)} dates)")
    print(f"  Test:  {test_dates.min()} to {test_dates.max()} ({len(test_dates)} dates)")
    
    # Filter by dates
    X_train = X_clean[X_clean.index.get_level_values('Date').isin(train_dates)]
    y_train = y_clean[y_clean.index.get_level_values('Date').isin(train_dates)]
    
    X_val = X_clean[X_clean.index.get_level_values('Date').isin(val_dates)]
    y_val = y_clean[y_clean.index.get_level_values('Date').isin(val_dates)]
    
    X_test = X_clean[X_clean.index.get_level_values('Date').isin(test_dates)]
    y_test = y_clean[y_clean.index.get_level_values('Date').isin(test_dates)]
    
    print(f"Split complete: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
    
    # Step 6: Feature selection (using training data only)
    print(f"\n[Step 6] Selecting top {top_features} features...")
    # For binary classification, use multiple methods and combine scores
    from sklearn.feature_selection import f_classif, mutual_info_classif
    
    # Prepare data (fill NaN)
    X_train_clean = X_train.fillna(0)
    y_train_clean = y_train.fillna(0).astype(int)
    
    # Method 1: F-test (ANOVA F-statistic) - designed for classification
    f_scores, f_pvalues = f_classif(X_train_clean, y_train_clean)
    f_scores = pd.Series(f_scores, index=X_train.columns)
    
    # Method 2: Mutual Information - captures non-linear relationships
    mi_scores = mutual_info_classif(X_train_clean, y_train_clean, random_state=seed)
    mi_scores = pd.Series(mi_scores, index=X_train.columns)
    
    # Method 3: Correlation (absolute) - simple linear relationship
    correlations = X_train.apply(lambda col: abs(col.corr(y_train)) if col.notna().sum() > 0 else 0)
    correlations = correlations.fillna(0)
    
    # Normalize all scores to [0, 1] and combine
    f_norm = (f_scores - f_scores.min()) / (f_scores.max() - f_scores.min() + 1e-8)
    mi_norm = (mi_scores - mi_scores.min()) / (mi_scores.max() - mi_scores.min() + 1e-8)
    corr_norm = (correlations - correlations.min()) / (correlations.max() - correlations.min() + 1e-8)
    
    # Combined score (weighted average: F-test and MI are more important for classification)
    combined_score = (
        selection_weights['f_test_weight'] * f_norm
        + selection_weights['mutual_info_weight'] * mi_norm
        + selection_weights['correlation_weight'] * corr_norm
    )
    
    # Select top features
    top_features_list = combined_score.nlargest(top_features).index.tolist()
    
    print("  Top 5 features by combined score:")
    for i, feat in enumerate(top_features_list[:5], 1):
        print(f"    {i}. {feat} (score: {combined_score[feat]:.4f})")
    
    X_train = X_train[top_features_list]
    X_val = X_val[top_features_list]
    X_test = X_test[top_features_list]
    
    print(f"Selected {len(top_features_list)} features")
    
    # Step 7: Scale features sequentially (time-series aware)
    # CRITICAL: Fit scaler ONLY on training data (past), then transform all sets
    # This prevents data leakage from future data
    print("\n[Step 7] Scaling features sequentially (fit on training data only)...")
    
    # Fill NaN with 0 for scaling (preserve structure)
    X_train_clean = X_train.fillna(0)
    X_val_clean = X_val.fillna(0)
    X_test_clean = X_test.fillna(0)
    
    # Fit scaler on training data only (all historical data up to validation start)
    scaler = StandardScaler()
    scaler.fit(X_train_clean)
    
    # Transform all sets using the scaler fitted on training data
    X_train_scaled = pd.DataFrame(
        scaler.transform(X_train_clean),
        index=X_train.index,
        columns=X_train.columns
    )
    X_val_scaled = pd.DataFrame(
        scaler.transform(X_val_clean),
        index=X_val.index,
        columns=X_val.columns
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test_clean),
        index=X_test.index,
        columns=X_test.columns
    )
    
    # Restore NaN values (where they were originally)
    X_train_scaled = X_train_scaled.where(X_train.notna(), np.nan)
    X_val_scaled = X_val_scaled.where(X_val.notna(), np.nan)
    X_test_scaled = X_test_scaled.where(X_test.notna(), np.nan)
    
    print(f"Scaled features (mean: {scaler.mean_[:5]}, std: {scaler.scale_[:5]})")
    
    # Use scaled features
    X_train = X_train_scaled
    X_val = X_val_scaled
    X_test = X_test_scaled
    
    # Step 8: Convert panel to flat DataFrame for Julia
    print("\n[Step 8] Converting to flat DataFrame format for Julia...")
    
    def flatten_panel(X_panel, y_panel):
        """Convert panel data to flat DataFrame."""
        # Reset index to get Date and Ticker as columns
        X_flat = X_panel.reset_index()
        y_flat = y_panel.reset_index()
        
        # Merge
        df = pd.merge(X_flat, y_flat[['Date', 'Ticker', 'Direction']], on=['Date', 'Ticker'])
        
        # Drop Date and Ticker (Julia doesn't need them for training)
        # But keep them for reference if needed
        return df
    
    train_df = flatten_panel(X_train, y_train)
    val_df = flatten_panel(X_val, y_val)
    test_df = flatten_panel(X_test, y_test)
    
    print(f"Flattened: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
    
    # Step 9: Save to CSV and scaler
    print("\n[Step 9] Saving to CSV files and scaler...")
    output_dir = project_root / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save features and target separately (easier for Julia to load)
    train_df.to_csv(output_dir / "train_data.csv", index=False)
    val_df.to_csv(output_dir / "val_data.csv", index=False)
    test_df.to_csv(output_dir / "test_data.csv", index=False)
    
    # Also save feature names
    feature_names_df = pd.DataFrame({'feature': top_features_list})
    feature_names_df.to_csv(output_dir / "feature_names.csv", index=False)
    
    # Save scaler for future use (e.g., during prediction)
    scaler_path = output_dir / "feature_scaler.pkl"
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"Saved scaler to {scaler_path}")
    
    print(f"Saved data to {output_dir}")
    print("\nData preparation complete!")
    print(f"  - Train: {len(train_df)} samples, {train_df['Direction'].mean()*100:.2f}% positive")
    print(f"  - Val:   {len(val_df)} samples, {val_df['Direction'].mean()*100:.2f}% positive")
    print(f"  - Test:  {len(test_df)} samples, {test_df['Direction'].mean()*100:.2f}% positive")
    
    return train_df, val_df, test_df, top_features_list


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Prepare data for next-day direction prediction')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to config YAML (default: configs/config.yaml)')
    parser.add_argument('--num-stocks', type=int, default=None,
                       help='Override number of stocks from config')
    parser.add_argument('--test-split-date', type=str, default=None,
                       help='Override test split date from config')
    parser.add_argument('--min-days', type=int, default=None,
                       help='Override minimum days per stock from config')
    parser.add_argument('--top-features', type=int, default=None,
                       help='Override number of top features from config')

    args = parser.parse_args()
    config = load_config(args.config)
    data_cfg = config['data']

    prepare_data_for_classification(
        num_stocks=args.num_stocks or data_cfg['num_stocks'],
        test_split_date=args.test_split_date or data_cfg['test_split_date'],
        min_days=args.min_days or data_cfg['min_days'],
        top_features=args.top_features or data_cfg['top_features'],
        feature_params=config['features'],
        selection_weights=config['feature_selection'],
        start_date=data_cfg['start_date'],
        end_date=data_cfg['end_date'],
        val_fraction=data_cfg['val_fraction'],
        seed=config['seed'],
    )

