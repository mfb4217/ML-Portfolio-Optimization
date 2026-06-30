"""
Enhanced feature engineering with market-level and cross-stock features.

Adds:
- Market return and volatility
- Relative features (stock vs market)
- Cross-stock correlations
- Regime indicators
- Feature interactions
"""

import pandas as pd
import numpy as np
from typing import Optional, List

from .engineering import FeatureEngineer
from .technical_indicators import calculate_all_technical_indicators


class EnhancedFeatureEngineer:
    """
    Enhanced feature engineering with market and cross-stock features.
    """
    
    def __init__(
        self,
        lag_periods: List[int] = [1, 5, 10, 20],
        vol_windows: List[int] = [5, 10, 20],
        momentum_windows: List[int] = [5, 10, 20],
        ma_periods: List[int] = [5, 10, 20, 50],
        include_technical: bool = True,
        include_market_features: bool = True,
        include_relative_features: bool = True,
        include_cross_stock: bool = True
    ):
        """
        Initialize enhanced feature engineer.
        
        Parameters
        ----------
        lag_periods : List[int]
            Periods for lagged returns
        vol_windows : List[int]
            Rolling windows for volatility
        momentum_windows : List[int]
            Windows for momentum indicators
        ma_periods : List[int]
            Moving average periods
        include_technical : bool
            Whether to include technical indicators
        include_market_features : bool
            Whether to include market-level features
        include_relative_features : bool
            Whether to include stock vs market relative features
        include_cross_stock : bool
            Whether to include cross-stock features
        """
        self.lag_periods = lag_periods
        self.vol_windows = vol_windows
        self.momentum_windows = momentum_windows
        self.ma_periods = ma_periods
        self.include_technical = include_technical
        self.include_market_features = include_market_features
        self.include_relative_features = include_relative_features
        self.include_cross_stock = include_cross_stock
        
        # Base feature engineer
        self.base_fe = FeatureEngineer(
            lag_periods=lag_periods,
            vol_windows=vol_windows,
            momentum_windows=momentum_windows
        )
    
    def calculate_market_features(
        self,
        returns_panel: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Calculate market-level features (equal-weighted market return).
        
        Parameters
        ----------
        returns_panel : pd.DataFrame
            Returns panel with MultiIndex (Date, Ticker)
            
        Returns
        -------
        pd.DataFrame
            Market features with Date index
        """
        # Calculate equal-weighted market return (average across all stocks)
        market_returns = returns_panel.groupby(level='Date')['Return'].mean()
        market_returns.name = 'Market_Return'
        
        features = pd.DataFrame(index=market_returns.index)
        features['Market_Return'] = market_returns
        
        # Market volatility
        for window in self.vol_windows:
            features[f'Market_Volatility_{window}d'] = market_returns.rolling(window).std() * np.sqrt(252)
        
        # Market momentum
        for window in self.momentum_windows:
            features[f'Market_Momentum_{window}d'] = market_returns.rolling(window).sum()
        
        # Market lagged returns
        for lag in self.lag_periods:
            features[f'Market_Return_Lag_{lag}'] = market_returns.shift(lag)
        
        return features
    
    def calculate_relative_features(
        self,
        stock_returns: pd.Series,
        market_returns: pd.Series
    ) -> pd.DataFrame:
        """
        Calculate relative features (stock vs market).
        
        Parameters
        ----------
        stock_returns : pd.Series
            Stock return series
        market_returns : pd.Series
            Market return series (aligned by date)
            
        Returns
        -------
        pd.DataFrame
            Relative features
        """
        features = pd.DataFrame(index=stock_returns.index)
        
        # Excess return (stock - market)
        features['Excess_Return'] = stock_returns - market_returns
        
        # Lagged excess returns
        for lag in self.lag_periods:
            features[f'Excess_Return_Lag_{lag}'] = features['Excess_Return'].shift(lag)
        
        # Relative volatility (stock vol / market vol)
        stock_vol = stock_returns.rolling(20).std()
        market_vol = market_returns.rolling(20).std()
        features['Relative_Volatility'] = stock_vol / (market_vol + 1e-8)
        
        # Beta (rolling correlation * relative volatility)
        rolling_corr = stock_returns.rolling(60).corr(market_returns)
        features['Beta'] = rolling_corr * features['Relative_Volatility']
        
        # Relative momentum
        stock_momentum = stock_returns.rolling(20).sum()
        market_momentum = market_returns.rolling(20).sum()
        features['Relative_Momentum'] = stock_momentum - market_momentum
        
        return features
    
    def calculate_cross_stock_features(
        self,
        returns_panel: pd.DataFrame,
        current_ticker: str,
        window: int = 60
    ) -> pd.DataFrame:
        """
        Calculate cross-stock features (peer comparison).
        
        Parameters
        ----------
        returns_panel : pd.DataFrame
            Returns panel with MultiIndex (Date, Ticker)
        current_ticker : str
            Current stock ticker
        window : int
            Rolling window for calculations
            
        Returns
        -------
        pd.DataFrame
            Cross-stock features with Date index
        """
        # Get current stock returns
        current_returns = returns_panel.xs(current_ticker, level='Ticker')['Return']
        
        # Get all other stocks
        other_tickers = [t for t in returns_panel.index.get_level_values('Ticker').unique() if t != current_ticker]
        
        features = pd.DataFrame(index=current_returns.index)
        
        if len(other_tickers) > 0:
            # Average return of other stocks (peer average)
            other_returns = returns_panel[returns_panel.index.get_level_values('Ticker').isin(other_tickers)]
            peer_avg_return = other_returns.groupby(level='Date')['Return'].mean()
            
            # Align indices
            peer_avg_return = peer_avg_return.reindex(current_returns.index)
            
            # Relative to peers
            features['Peer_Avg_Return'] = peer_avg_return
            features['Return_vs_Peers'] = current_returns - peer_avg_return
            
            # Rolling correlation with peers
            features['Correlation_with_Peers'] = current_returns.rolling(window).corr(peer_avg_return)
            
            # Percentile rank (how stock performs relative to peers)
            # For each date, calculate percentile rank
            percentile_ranks = []
            for date in current_returns.index:
                date_returns = returns_panel.xs(date, level='Date')['Return']
                if len(date_returns) > 1:
                    current_val = current_returns.loc[date]
                    percentile_rank = (date_returns < current_val).sum() / len(date_returns)
                    percentile_ranks.append(percentile_rank)
                else:
                    percentile_ranks.append(0.5)  # Neutral if only one stock
            
            features['Percentile_Rank'] = percentile_ranks
        
        return features
    
    def calculate_regime_features(
        self,
        returns: pd.Series,
        market_returns: Optional[pd.Series] = None
    ) -> pd.DataFrame:
        """
        Calculate regime indicators (volatility regime, trend regime).
        
        Parameters
        ----------
        returns : pd.Series
            Return series
        market_returns : pd.Series, optional
            Market returns for market regime
            
        Returns
        -------
        pd.DataFrame
            Regime features
        """
        features = pd.DataFrame(index=returns.index)
        
        # Volatility regime
        vol_20d = returns.rolling(20).std()
        vol_60d = returns.rolling(60).std()
        features['Volatility_Regime'] = (vol_20d > vol_60d).astype(int)  # 1 = high vol, 0 = low vol
        features['Volatility_Ratio'] = vol_20d / (vol_60d + 1e-8)
        
        # Trend regime (using moving averages)
        ma_short = returns.rolling(20).mean()
        ma_long = returns.rolling(60).mean()
        features['Trend_Regime'] = (ma_short > ma_long).astype(int)  # 1 = uptrend, 0 = downtrend
        features['Trend_Strength'] = (ma_short - ma_long) / (ma_long.abs() + 1e-8)
        
        # Market regime (if market returns provided)
        if market_returns is not None:
            market_vol_20d = market_returns.rolling(20).std()
            market_vol_60d = market_returns.rolling(60).std()
            features['Market_Volatility_Regime'] = (market_vol_20d > market_vol_60d).astype(int)
            features['Market_Trend_Regime'] = (market_returns.rolling(20).mean() > market_returns.rolling(60).mean()).astype(int)
        
        return features
    
    def create_enhanced_features_for_panel(
        self,
        prices_panel: pd.DataFrame,
        returns_panel: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Create enhanced features for panel data.
        
        Parameters
        ----------
        prices_panel : pd.DataFrame
            Price panel with MultiIndex (Date, Ticker)
        returns_panel : pd.DataFrame
            Returns panel with MultiIndex (Date, Ticker)
            
        Returns
        -------
        pd.DataFrame
            Enhanced feature matrix with MultiIndex (Date, Ticker)
        """
        # Calculate market features first
        if self.include_market_features:
            market_features = self.calculate_market_features(returns_panel)
            market_returns = market_features['Market_Return']
        else:
            market_features = pd.DataFrame()
            market_returns = None
        
        # Process each stock
        all_stocks_features = []
        
        for ticker in prices_panel.index.get_level_values('Ticker').unique():
            # Get data for this stock
            ticker_prices = prices_panel.xs(ticker, level='Ticker')
            ticker_returns = returns_panel.xs(ticker, level='Ticker')['Return']
            
            # Basic features
            basic_features = self.base_fe.create_features(
                ticker_returns,
                include_macro=False
            )
            
            # Technical indicators
            if self.include_technical:
                tech_features = calculate_all_technical_indicators(
                    ticker_prices,
                    ma_periods=self.ma_periods,
                    volume_periods=[5, 20]
                )
                tech_features = tech_features.reindex(basic_features.index)
                basic_features = pd.concat([basic_features, tech_features], axis=1)
            
            # Market features (aligned to stock dates)
            if self.include_market_features and not market_features.empty:
                market_aligned = market_features.reindex(basic_features.index)
                basic_features = pd.concat([basic_features, market_aligned], axis=1)
            
            # Relative features (stock vs market)
            if self.include_relative_features and market_returns is not None:
                market_aligned = market_returns.reindex(basic_features.index)
                relative_features = self.calculate_relative_features(ticker_returns, market_aligned)
                basic_features = pd.concat([basic_features, relative_features], axis=1)
            
            # Cross-stock features
            if self.include_cross_stock:
                cross_features = self.calculate_cross_stock_features(returns_panel, ticker)
                cross_features = cross_features.reindex(basic_features.index)
                basic_features = pd.concat([basic_features, cross_features], axis=1)
            
            # Regime features
            if market_returns is not None:
                market_aligned = market_returns.reindex(basic_features.index)
                regime_features = self.calculate_regime_features(ticker_returns, market_aligned)
            else:
                regime_features = self.calculate_regime_features(ticker_returns)
            basic_features = pd.concat([basic_features, regime_features], axis=1)
            
            # Add ticker identifier
            basic_features['Ticker'] = ticker
            
            # Reset index to include Date
            basic_features = basic_features.reset_index()
            basic_features.set_index(['Date', 'Ticker'], inplace=True)
            
            all_stocks_features.append(basic_features)
        
        # Combine all stocks
        X = pd.concat(all_stocks_features, axis=0)
        
        # Create stock identifier features (one-hot encoding)
        tickers = X.index.get_level_values('Ticker')
        stock_dummies = pd.get_dummies(tickers, prefix='Stock')
        stock_dummies.index = X.index
        
        # Combine with other features
        X = pd.concat([X, stock_dummies], axis=1)
        
        # Remove the 'Ticker' column
        if 'Ticker' in X.columns:
            X = X.drop(columns=['Ticker'])
        
        # Add time-based features
        time_features = self.calculate_time_features(X.index.get_level_values('Date'))
        time_features.index = X.index
        X = pd.concat([X, time_features], axis=1)
        
        # Add volatility clustering features
        vol_cluster_features = self.calculate_volatility_clustering_features(returns_panel)
        vol_cluster_features = vol_cluster_features.reindex(X.index)
        X = pd.concat([X, vol_cluster_features], axis=1)
        
        # Add feature interactions (selected important ones)
        # Return * Volatility
        if 'return_lag_1' in X.columns and 'volatility_20d' in X.columns:
            X['Return_Vol_Interaction'] = X['return_lag_1'] * X['volatility_20d']
        
        # Excess Return * Market Volatility
        if 'Excess_Return' in X.columns and 'Market_Volatility_20d' in X.columns:
            X['Excess_Return_MarketVol'] = X['Excess_Return'] * X['Market_Volatility_20d']
        
        # RSI * Volume Ratio
        if 'RSI_14' in X.columns and 'Volume_Ratio_20d' in X.columns:
            X['RSI_Volume_Interaction'] = X['RSI_14'] * X['Volume_Ratio_20d']
        
        # Momentum * Volatility Regime
        if 'momentum_20d' in X.columns and 'Volatility_Regime' in X.columns:
            X['Momentum_VolRegime'] = X['momentum_20d'] * X['Volatility_Regime']
        
        # Beta * Market Return
        if 'Beta' in X.columns and 'Market_Return' in X.columns:
            X['Beta_MarketReturn'] = X['Beta'] * X['Market_Return']
        
        return X
    
    def calculate_time_features(self, dates: pd.DatetimeIndex) -> pd.DataFrame:
        """
        Calculate time-based features (day of week, month, etc.).
        
        Parameters
        ----------
        dates : pd.DatetimeIndex
            Date index
            
        Returns
        -------
        pd.DataFrame
            Time-based features
        """
        features = pd.DataFrame(index=dates)
        
        # Day of week (0=Monday, 6=Sunday)
        features['DayOfWeek'] = dates.dayofweek
        features['IsMonday'] = (dates.dayofweek == 0).astype(int)
        features['IsFriday'] = (dates.dayofweek == 4).astype(int)
        
        # Month
        features['Month'] = dates.month
        features['IsJanuary'] = (dates.month == 1).astype(int)
        features['IsDecember'] = (dates.month == 12).astype(int)
        
        # Quarter
        features['Quarter'] = dates.quarter
        
        # Days since start of year
        features['DayOfYear'] = dates.dayofyear
        
        # Cyclical encoding (sine/cosine for periodic patterns)
        features['DayOfWeek_Sin'] = np.sin(2 * np.pi * dates.dayofweek / 7)
        features['DayOfWeek_Cos'] = np.cos(2 * np.pi * dates.dayofweek / 7)
        features['Month_Sin'] = np.sin(2 * np.pi * dates.month / 12)
        features['Month_Cos'] = np.cos(2 * np.pi * dates.month / 12)
        
        return features
    
    def calculate_volatility_clustering_features(
        self,
        returns_panel: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Calculate volatility clustering features (GARCH-like).
        
        Parameters
        ----------
        returns_panel : pd.DataFrame
            Returns panel
            
        Returns
        -------
        pd.DataFrame
            Volatility clustering features with MultiIndex (Date, Ticker)
        """
        all_features = []
        
        for ticker in returns_panel.index.get_level_values('Ticker').unique():
            ticker_returns = returns_panel.xs(ticker, level='Ticker')['Return']
            
            features = pd.DataFrame(index=ticker_returns.index)
            
            # Realized volatility (squared returns)
            features['Realized_Vol'] = ticker_returns ** 2
            
            # Volatility of volatility
            vol_20d = ticker_returns.rolling(20).std()
            features['Volatility_of_Volatility'] = vol_20d.rolling(20).std()
            
            # Volatility persistence (simplified - autocorrelation of squared returns)
            # Use a simpler approach to avoid apply() which is slow
            squared_returns = ticker_returns ** 2
            features['Vol_Persistence_1d'] = squared_returns.rolling(20).corr(squared_returns.shift(1))
            
            # Asymmetric volatility (negative returns have higher impact)
            # Create separate series for negative and positive returns
            neg_mask = ticker_returns < 0
            pos_mask = ticker_returns >= 0
            
            # Rolling std for negative returns (fill forward)
            neg_vol = ticker_returns[neg_mask].rolling(20).std()
            pos_vol = ticker_returns[pos_mask].rolling(20).std()
            
            # Reindex to full index and fill forward
            neg_vol_full = neg_vol.reindex(ticker_returns.index, method='ffill').fillna(0)
            pos_vol_full = pos_vol.reindex(ticker_returns.index, method='ffill').fillna(0)
            
            features['Neg_Return_Vol'] = neg_vol_full
            features['Pos_Return_Vol'] = pos_vol_full
            features['Vol_Asymmetry'] = neg_vol_full / (pos_vol_full + 1e-8)
            
            # Volatility regime (high/low volatility periods)
            vol_median = vol_20d.rolling(252).median()  # 1-year median
            features['High_Vol_Regime'] = (vol_20d > vol_median).astype(int).fillna(0)
            
            # Volatility momentum (change in volatility)
            features['Vol_Momentum'] = vol_20d.diff().fillna(0)
            features['Vol_Acceleration'] = features['Vol_Momentum'].diff().fillna(0)
            
            # Fill remaining NaNs with 0
            features = features.fillna(0)
            
            # Add ticker and reset index
            features['Ticker'] = ticker
            features = features.reset_index()
            features.set_index(['Date', 'Ticker'], inplace=True)
            
            all_features.append(features)
        
        # Combine
        if all_features:
            result = pd.concat(all_features, axis=0)
            
            # Remove Ticker column
            if 'Ticker' in result.columns:
                result = result.drop(columns=['Ticker'])
            
            # Fill any remaining NaNs
            result = result.fillna(0)
        else:
            # Return empty DataFrame with proper structure
            result = pd.DataFrame()
        
        return result
    
    def prepare_enhanced_data(
        self,
        prices_panel: pd.DataFrame,
        returns_panel: pd.DataFrame,
        target_horizon: int = 1,
        use_monthly: bool = True  # Default to monthly cumulative returns
    ) -> tuple:
        """
        Prepare enhanced features and target for unified model.
        
        Parameters
        ----------
        prices_panel : pd.DataFrame
            Price panel
        returns_panel : pd.DataFrame
            Returns panel
        target_horizon : int
            Prediction horizon (if use_monthly=True, this is ignored and monthly is used)
        use_monthly : bool
            If True, calculate cumulative monthly returns (21 trading days).
            If False, use the old shift method with target_horizon.
            
        Returns
        -------
        tuple
            (X, y) where X is enhanced features and y is target returns
        """
        # Create enhanced features
        X = self.create_enhanced_features_for_panel(prices_panel, returns_panel)
        
        # Create target
        if use_monthly:
            # Calculate cumulative monthly returns (20 trading days, from t+1 to t+20)
            y = self._calculate_monthly_returns(returns_panel, prices_panel)
        else:
            # Old method: single-day return at target_horizon
            y = returns_panel['Return'].shift(-target_horizon)
        
        # Align and clean
        aligned = pd.concat([X, y], axis=1)
        aligned.columns = list(X.columns) + ['target']
        aligned = aligned.dropna()
        
        X_clean = aligned[X.columns]
        y_clean = aligned['target']
        
        return X_clean, y_clean
    
    def _calculate_monthly_returns(
        self,
        returns_panel: pd.DataFrame,
        prices_panel: pd.DataFrame
    ) -> pd.Series:
        """
        Calculate cumulative monthly returns (20 trading days forward).
        
        For each date t, calculates the cumulative return from t+1 to t+20.
        Since we're using log returns, cumulative = sum of daily returns.
        
        Parameters
        ----------
        returns_panel : pd.DataFrame
            Returns panel with MultiIndex (Date, Ticker)
        prices_panel : pd.DataFrame
            Price panel with MultiIndex (Date, Ticker)
            
        Returns
        -------
        pd.Series
            Monthly cumulative returns with same MultiIndex
        """
        monthly_returns = []
        
        for ticker in returns_panel.index.get_level_values('Ticker').unique():
            ticker_returns = returns_panel.xs(ticker, level='Ticker')['Return']
            ticker_prices = prices_panel.xs(ticker, level='Ticker')['Close']
            
            # Calculate cumulative return over next 20 trading days
            # For date t, we predict the cumulative return from t+1 to t+20 (20 trading days)
            # Since we're using log returns, cumulative = sum of daily returns
            # This matches the old shift(-20) logic but sums 20 days instead of single day
            
            # Method: Sum of daily log returns from t+1 to t+20
            # This is more accurate than price ratio when there are missing trading days
            # For each date t, sum returns from t+1 to t+20
            monthly_ret = ticker_returns.rolling(window=20, min_periods=1).sum().shift(-20)
            
            # Alternative: Direct price ratio (for verification, but sum is more accurate)
            # price_ratio = (ticker_prices.shift(-20) / ticker_prices.shift(-1)).apply(np.log)
            monthly_ret.name = 'target'
            monthly_ret = monthly_ret.reset_index()
            monthly_ret['Ticker'] = ticker
            monthly_ret.set_index(['Date', 'Ticker'], inplace=True)
            
            monthly_returns.append(monthly_ret)
        
        if monthly_returns:
            result = pd.concat(monthly_returns, axis=0)
            return result['target']
        else:
            return pd.Series(dtype=float, index=returns_panel.index)

