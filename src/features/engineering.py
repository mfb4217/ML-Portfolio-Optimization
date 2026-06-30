"""
Feature engineering module.

Creates features for ML models:
- Lagged returns
- Rolling volatility
- Momentum indicators
- Macro variables (VIX, Treasury yields)
"""

import pandas as pd
import numpy as np
from typing import List, Optional, Tuple
import yfinance as yf
from datetime import datetime


class FeatureEngineer:
    """
    Create features for return prediction.
    """
    
    def __init__(
        self,
        lag_periods: List[int] = [1, 5, 10, 20, 60],
        vol_windows: List[int] = [5, 10, 20, 60],
        momentum_windows: List[int] = [5, 10, 20, 60]
    ):
        """
        Initialize FeatureEngineer.
        
        Parameters
        ----------
        lag_periods : List[int]
            Periods for lagged returns (e.g., [1, 5, 20] for 1-day, 5-day, 20-day lags)
        vol_windows : List[int]
            Rolling windows for volatility calculation
        momentum_windows : List[int]
            Windows for momentum indicators
        """
        self.lag_periods = lag_periods
        self.vol_windows = vol_windows
        self.momentum_windows = momentum_windows
    
    def create_lagged_returns(
        self, 
        returns: pd.Series, 
        periods: Optional[List[int]] = None
    ) -> pd.DataFrame:
        """
        Create lagged return features.
        
        Parameters
        ----------
        returns : pd.Series
            Return series
        periods : List[int], optional
            Lag periods. If None, uses self.lag_periods
            
        Returns
        -------
        pd.DataFrame
            Lagged return features
        """
        if periods is None:
            periods = self.lag_periods
        
        features = pd.DataFrame(index=returns.index)
        
        for lag in periods:
            features[f'return_lag_{lag}'] = returns.shift(lag)
        
        return features
    
    def create_volatility_features(
        self, 
        returns: pd.Series,
        windows: Optional[List[int]] = None
    ) -> pd.DataFrame:
        """
        Create rolling volatility features.
        
        Parameters
        ----------
        returns : pd.Series
            Return series
        windows : List[int], optional
            Rolling windows. If None, uses self.vol_windows
            
        Returns
        -------
        pd.DataFrame
            Volatility features
        """
        if windows is None:
            windows = self.vol_windows
        
        features = pd.DataFrame(index=returns.index)
        
        for window in windows:
            # Realized volatility (annualized)
            features[f'volatility_{window}d'] = returns.rolling(window).std() * np.sqrt(252)
            
            # Realized variance
            features[f'variance_{window}d'] = returns.rolling(window).var() * 252
        
        return features
    
    def create_momentum_features(
        self, 
        returns: pd.Series,
        windows: Optional[List[int]] = None
    ) -> pd.DataFrame:
        """
        Create momentum indicator features.
        
        Parameters
        ----------
        returns : pd.Series
            Return series
        windows : List[int], optional
            Momentum windows. If None, uses self.momentum_windows
            
        Returns
        -------
        pd.DataFrame
            Momentum features
        """
        if windows is None:
            windows = self.momentum_windows
        
        features = pd.DataFrame(index=returns.index)
        
        for window in windows:
            # Cumulative return over window
            features[f'momentum_{window}d'] = returns.rolling(window).sum()
            
            # Average return over window
            features[f'mean_return_{window}d'] = returns.rolling(window).mean()
            
            # Maximum return in window
            features[f'max_return_{window}d'] = returns.rolling(window).max()
            
            # Minimum return in window
            features[f'min_return_{window}d'] = returns.rolling(window).min()
        
        return features
    
    def load_macro_variables(
        self,
        start_date: str,
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Load macroeconomic variables.
        
        Currently loads:
        - VIX (volatility index)
        - 10-Year Treasury yield (^TNX)
        
        Parameters
        ----------
        start_date : str
            Start date in 'YYYY-MM-DD' format
        end_date : str, optional
            End date. If None, uses today.
            
        Returns
        -------
        pd.DataFrame
            Macro variables with datetime index
        """
        if end_date is None:
            end_date = datetime.now().strftime("%Y-%m-%d")
        
        macro_data = {}
        
        # VIX
        try:
            vix = yf.download('^VIX', start=start_date, end=end_date, progress=False)
            if 'Adj Close' in vix.columns:
                macro_data['VIX'] = vix['Adj Close']
            else:
                macro_data['VIX'] = vix['Close']
        except Exception as e:
            print(f"Warning: Could not load VIX data: {e}")
        
        # 10-Year Treasury yield
        try:
            tnx = yf.download('^TNX', start=start_date, end=end_date, progress=False)
            if 'Adj Close' in tnx.columns:
                macro_data['Treasury_10Y'] = tnx['Adj Close']
            else:
                macro_data['Treasury_10Y'] = tnx['Close']
        except Exception as e:
            print(f"Warning: Could not load Treasury yield data: {e}")
        
        if macro_data:
            # Ensure all values are Series/arrays, not scalars
            for key, value in macro_data.items():
                if not isinstance(value, pd.Series):
                    # If it's a scalar or array, convert to Series
                    if isinstance(value, (list, np.ndarray)):
                        macro_data[key] = pd.Series(value)
                    else:
                        # Skip scalar values
                        continue
            
            if macro_data:
                macro_df = pd.DataFrame(macro_data)
                if 'Date' not in macro_df.index.names:
                    macro_df.index.name = 'Date'
                return macro_df
        
        return pd.DataFrame()
    
    def create_features(
        self,
        returns: pd.Series,
        include_macro: bool = True,
        start_date: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Create all features for a return series.
        
        Parameters
        ----------
        returns : pd.Series
            Return series with datetime index
        include_macro : bool
            Whether to include macroeconomic variables
        start_date : str, optional
            Start date for macro variables. If None, uses returns.index[0]
            
        Returns
        -------
        pd.DataFrame
            Feature matrix
        """
        # Ensure returns is a Series with datetime index
        if isinstance(returns, pd.DataFrame):
            if len(returns.columns) == 1:
                returns = returns.iloc[:, 0]
            else:
                raise ValueError("returns must be a Series or single-column DataFrame")
        
        features_list = []
        
        # Lagged returns
        lagged = self.create_lagged_returns(returns)
        features_list.append(lagged)
        
        # Volatility features
        vol_features = self.create_volatility_features(returns)
        features_list.append(vol_features)
        
        # Momentum features
        momentum_features = self.create_momentum_features(returns)
        features_list.append(momentum_features)
        
        # Macro variables (if requested)
        if include_macro:
            if start_date is None:
                start_date = returns.index[0].strftime("%Y-%m-%d")
            
            try:
                macro = self.load_macro_variables(start_date)
                if not macro.empty and len(macro) > 0:
                    # Align macro data with returns index
                    macro_aligned = macro.reindex(returns.index, method='ffill')
                    features_list.append(macro_aligned)
            except Exception as e:
                print(f"Warning: Could not load macro variables: {e}")
                print("  Continuing without macro variables...")
        
        # Combine all features
        features = pd.concat(features_list, axis=1)
        
        return features
    
    def prepare_data(
        self,
        returns: pd.Series,
        target_horizon: int = 1,
        include_macro: bool = True
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare features (X) and target (y) for ML models.
        
        Parameters
        ----------
        returns : pd.Series
            Return series
        target_horizon : int
            Prediction horizon (e.g., 1 for next-day return)
        include_macro : bool
            Whether to include macro variables
            
        Returns
        -------
        Tuple[pd.DataFrame, pd.Series]
            (X, y) where X is features and y is target returns
        """
        # Create features
        X = self.create_features(returns, include_macro=include_macro)
        
        # Create target (forward-looking return)
        y = returns.shift(-target_horizon)
        
        # Align X and y, drop NaN rows
        aligned = pd.concat([X, y], axis=1)
        aligned.columns = list(X.columns) + ['target']
        aligned = aligned.dropna()
        
        X_clean = aligned[X.columns]
        y_clean = aligned['target']
        
        return X_clean, y_clean

