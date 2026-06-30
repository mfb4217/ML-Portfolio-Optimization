"""
Technical indicators for stock return prediction.

Includes:
- Moving Averages (MA)
- RSI (Relative Strength Index)
- MACD
- Bollinger Bands
- Volume indicators
- Price-based features
"""

import pandas as pd
import numpy as np
from typing import Optional, List


def calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """
    Calculate Relative Strength Index (RSI).
    
    Parameters
    ----------
    prices : pd.Series
        Price series (typically Close prices)
    period : int
        RSI period (default 14)
        
    Returns
    -------
    pd.Series
        RSI values (0-100)
    """
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    
    return rsi


def calculate_macd(
    prices: pd.Series,
    fast_period: int = 12,
    slow_period: int = 26,
    signal_period: int = 9
) -> pd.DataFrame:
    """
    Calculate MACD (Moving Average Convergence Divergence).
    
    Parameters
    ----------
    prices : pd.Series
        Price series
    fast_period : int
        Fast EMA period
    slow_period : int
        Slow EMA period
    signal_period : int
        Signal line period
        
    Returns
    -------
    pd.DataFrame
        Columns: MACD, Signal, Histogram
    """
    ema_fast = prices.ewm(span=fast_period, adjust=False).mean()
    ema_slow = prices.ewm(span=slow_period, adjust=False).mean()
    
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal_period, adjust=False).mean()
    histogram = macd_line - signal_line
    
    return pd.DataFrame({
        'MACD': macd_line,
        'MACD_Signal': signal_line,
        'MACD_Histogram': histogram
    })


def calculate_bollinger_bands(
    prices: pd.Series,
    period: int = 20,
    num_std: float = 2.0
) -> pd.DataFrame:
    """
    Calculate Bollinger Bands.
    
    Parameters
    ----------
    prices : pd.Series
        Price series
    period : int
        Moving average period
    num_std : float
        Number of standard deviations
        
    Returns
    -------
    pd.DataFrame
        Columns: Upper_Band, Lower_Band, Middle_Band, Band_Width
    """
    middle_band = prices.rolling(window=period).mean()
    std = prices.rolling(window=period).std()
    
    upper_band = middle_band + (std * num_std)
    lower_band = middle_band - (std * num_std)
    band_width = (upper_band - lower_band) / middle_band
    
    return pd.DataFrame({
        'BB_Upper': upper_band,
        'BB_Lower': lower_band,
        'BB_Middle': middle_band,
        'BB_Width': band_width
    })


def calculate_moving_averages(
    prices: pd.Series,
    periods: List[int] = [5, 10, 20, 50, 200]
) -> pd.DataFrame:
    """
    Calculate multiple moving averages.
    
    Parameters
    ----------
    prices : pd.Series
        Price series
    periods : List[int]
        MA periods
        
    Returns
    -------
    pd.DataFrame
        Columns: MA_{period} for each period
    """
    features = pd.DataFrame(index=prices.index)
    
    for period in periods:
        features[f'MA_{period}d'] = prices.rolling(window=period).mean()
        # Price relative to MA
        features[f'Price_MA_{period}d_Ratio'] = prices / features[f'MA_{period}d']
    
    return features


def calculate_volume_features(
    prices: pd.Series,
    volume: pd.Series,
    periods: List[int] = [5, 20]
) -> pd.DataFrame:
    """
    Calculate volume-based features.
    
    Parameters
    ----------
    prices : pd.Series
        Price series (for price-volume relationships)
    volume : pd.Series
        Volume series
    periods : List[int]
        Rolling window periods
        
    Returns
    -------
    pd.DataFrame
        Volume features
    """
    features = pd.DataFrame(index=prices.index)
    
    for period in periods:
        # Volume moving averages
        features[f'Volume_MA_{period}d'] = volume.rolling(window=period).mean()
        
        # Volume ratio (current / average)
        features[f'Volume_Ratio_{period}d'] = volume / features[f'Volume_MA_{period}d']
    
    # On-Balance Volume (OBV)
    price_change = prices.diff()
    obv = (volume * np.sign(price_change)).cumsum()
    features['OBV'] = obv
    
    # Volume-Price Trend (VPT)
    vpt = (volume * price_change / prices.shift(1)).cumsum()
    features['VPT'] = vpt
    
    # Price change per unit volume (efficiency)
    features['Price_Volume_Efficiency'] = price_change / (volume + 1e-8)
    
    return features


def calculate_price_features(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Calculate price-based features from OHLC data.
    
    Parameters
    ----------
    df : pd.DataFrame
        Must have columns: Open, High, Low, Close
        
    Returns
    -------
    pd.DataFrame
        Price features
    """
    features = pd.DataFrame(index=df.index)
    
    # Daily range
    features['Daily_Range'] = df['High'] - df['Low']
    features['Daily_Range_Pct'] = features['Daily_Range'] / df['Close']
    
    # Body size (Close - Open)
    features['Body_Size'] = df['Close'] - df['Open']
    features['Body_Size_Pct'] = features['Body_Size'] / df['Close']
    
    # Upper shadow (High - max(Open, Close))
    features['Upper_Shadow'] = df['High'] - df[['Open', 'Close']].max(axis=1)
    
    # Lower shadow (min(Open, Close) - Low)
    features['Lower_Shadow'] = df[['Open', 'Close']].min(axis=1) - df['Low']
    
    # Gap (Open - previous Close)
    features['Gap'] = df['Open'] - df['Close'].shift(1)
    features['Gap_Pct'] = features['Gap'] / df['Close'].shift(1)
    
    # High-Low position
    features['High_Low_Position'] = (df['Close'] - df['Low']) / (df['High'] - df['Low'] + 1e-8)
    
    # Price relative to 52-week high/low (if enough data)
    if len(df) >= 252:
        rolling_high = df['High'].rolling(window=252).max()
        rolling_low = df['Low'].rolling(window=252).min()
        features['Price_52W_High_Ratio'] = df['Close'] / rolling_high
        features['Price_52W_Low_Ratio'] = df['Close'] / rolling_low
        features['Price_52W_Range_Position'] = (df['Close'] - rolling_low) / (rolling_high - rolling_low + 1e-8)
    
    return features


def calculate_all_technical_indicators(
    df: pd.DataFrame,
    ma_periods: List[int] = [5, 10, 20, 50],
    volume_periods: List[int] = [5, 20]
) -> pd.DataFrame:
    """
    Calculate all technical indicators.
    
    Parameters
    ----------
    df : pd.DataFrame
        Must have: Open, High, Low, Close, Volume
    ma_periods : List[int]
        Moving average periods
    volume_periods : List[int]
        Volume feature periods
        
    Returns
    -------
    pd.DataFrame
        All technical indicator features
    """
    features_list = []
    
    # Moving averages
    ma_features = calculate_moving_averages(df['Close'], periods=ma_periods)
    features_list.append(ma_features)
    
    # RSI
    rsi = calculate_rsi(df['Close'], period=14)
    features_list.append(pd.DataFrame({'RSI_14': rsi}))
    
    # MACD
    macd_features = calculate_macd(df['Close'])
    features_list.append(macd_features)
    
    # Bollinger Bands
    bb_features = calculate_bollinger_bands(df['Close'], period=20)
    features_list.append(bb_features)
    
    # Volume features
    volume_features = calculate_volume_features(df['Close'], df['Volume'], periods=volume_periods)
    features_list.append(volume_features)
    
    # Price features
    price_features = calculate_price_features(df)
    features_list.append(price_features)
    
    # Combine all
    all_features = pd.concat(features_list, axis=1)
    
    return all_features

