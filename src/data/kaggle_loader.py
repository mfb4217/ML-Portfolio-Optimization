"""
Kaggle dataset loader for price-volume data.

Handles loading multiple CSV files from the Kaggle dataset:
https://www.kaggle.com/datasets/borismarjanovic/price-volume-data-for-all-us-stocks-etfs

Each file is named after the ticker symbol and contains:
Date, Open, High, Low, Close, Volume, OpenInt
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Optional, Dict, Set
import re
from tqdm import tqdm


class KaggleDataLoader:
    """
    Load and process Kaggle stock/ETF data.
    """
    
    def __init__(self, data_dir: Optional[Path] = None):
        """
        Initialize Kaggle data loader.
        
        Parameters
        ----------
        data_dir : Path, optional
            Directory containing Kaggle CSV files. If None, uses project data/raw/kaggle/
        """
        if data_dir is None:
            # Go up from src/data to the repo root
            project_root = Path(__file__).parent.parent.parent
            # Try kaggle subdirectory first, then raw directory
            kaggle_dir = project_root / "data" / "raw" / "kaggle"
            raw_dir = project_root / "data" / "raw"
            if kaggle_dir.exists() and any(kaggle_dir.glob("*.txt")):
                self.data_dir = kaggle_dir
            elif raw_dir.exists() and any(raw_dir.glob("*.txt")):
                self.data_dir = raw_dir
            else:
                self.data_dir = raw_dir  # Default to raw directory
        else:
            self.data_dir = Path(data_dir)
        
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def list_available_tickers(self) -> List[str]:
        """
        List all available ticker files in the data directory.
        
        Returns
        -------
        List[str]
            List of ticker symbols (from filenames, with .us suffix removed)
        """
        csv_files = list(self.data_dir.glob("*.txt"))
        tickers = []
        for f in csv_files:
            # Handle .us.txt format: "aa.us.txt" -> "aa.us" -> "aa"
            stem = f.stem  # Gets "aa.us" from "aa.us.txt"
            if stem.endswith('.us'):
                ticker = stem[:-3]  # Remove ".us"
            else:
                ticker = stem
            tickers.append(ticker.upper())  # Convert to uppercase
        return sorted(tickers)
    
    def identify_stocks_vs_etfs(
        self,
        tickers: Optional[List[str]] = None,
        etf_keywords: Optional[List[str]] = None
    ) -> Dict[str, Set[str]]:
        """
        Identify which tickers are stocks vs ETFs.
        
        Common ETF patterns:
        - SPY, QQQ, IWM, etc. (common ETF tickers)
        - Names containing "ETF", "Fund", etc.
        - Usually shorter tickers (1-4 characters)
        
        Parameters
        ----------
        tickers : List[str], optional
            List of tickers to check. If None, uses all available.
        etf_keywords : List[str], optional
            Keywords that indicate ETFs. Default includes common ETF patterns.
            
        Returns
        -------
        dict
            {'stocks': set of stock tickers, 'etfs': set of ETF tickers}
        """
        if tickers is None:
            tickers = self.list_available_tickers()
        
        if etf_keywords is None:
            # Common ETF patterns
            etf_keywords = [
                'SPY', 'QQQ', 'IWM', 'DIA', 'VTI', 'VOO', 'VEA', 'VWO',
                'AGG', 'BND', 'TLT', 'GLD', 'SLV', 'USO', 'UNG',
                'EFA', 'EEM', 'IEFA', 'IEMG', 'ACWI', 'ACWX'
            ]
        
        etfs = set()
        stocks = set()
        
        # Known ETF tickers
        etf_set = set(etf_keywords)
        
        for ticker in tickers:
            ticker_upper = ticker.upper()
            
            # Check if it's a known ETF
            if ticker_upper in etf_set:
                etfs.add(ticker)
            # Heuristic: very short tickers (1-2 chars) might be ETFs
            # But this is not reliable, so we'll be conservative
            else:
                stocks.add(ticker)
        
        return {'stocks': stocks, 'etfs': etfs}
    
    def load_single_ticker(
        self,
        ticker: str,
        use_close: bool = True
    ) -> pd.DataFrame:
        """
        Load data for a single ticker.
        
        Parameters
        ----------
        ticker : str
            Ticker symbol (will try both "TICKER.us.txt" and "TICKER.txt")
        use_close : bool
            If True, uses Close price. If False, calculates from OHLC.
            
        Returns
        -------
        pd.DataFrame
            Price data with Date index and columns: Open, High, Low, Close, Volume
        """
        # Try .us.txt format first, then .txt
        ticker_lower = ticker.lower()
        filepath = self.data_dir / f"{ticker_lower}.us.txt"
        
        if not filepath.exists():
            filepath = self.data_dir / f"{ticker_lower}.txt"
        
        if not filepath.exists():
            raise FileNotFoundError(f"File not found for ticker {ticker}. Tried: {ticker_lower}.us.txt and {ticker_lower}.txt")
        
        # Read CSV - files have headers
        df = pd.read_csv(filepath)
        
        # Check if column names match expected format
        expected_cols = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume', 'OpenInt']
        if list(df.columns) != expected_cols:
            # Try reading with explicit column names (in case header is different)
            df = pd.read_csv(
                filepath,
                names=expected_cols,
                skiprows=1  # Skip header row
            )
        
        # Convert Date to datetime
        df['Date'] = pd.to_datetime(df['Date'])
        df.set_index('Date', inplace=True)
        
        # Drop OpenInt if not needed
        df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
        
        # Remove any rows with missing data
        df = df.dropna()
        
        # Sort by date
        df = df.sort_index()
        
        return df
    
    def load_multiple_tickers(
        self,
        tickers: List[str],
        min_days: int = 252,  # At least 1 year of data
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        verbose: bool = True
    ) -> pd.DataFrame:
        """
        Load data for multiple tickers and combine into a panel.
        
        Parameters
        ----------
        tickers : List[str]
            List of ticker symbols to load
        min_days : int
            Minimum number of trading days required
        start_date : str, optional
            Start date filter (YYYY-MM-DD)
        end_date : str, optional
            End date filter (YYYY-MM-DD)
        verbose : bool
            Whether to show progress
            
        Returns
        -------
        pd.DataFrame
            Panel data with MultiIndex (Date, Ticker) and columns: Open, High, Low, Close, Volume
        """
        data_list = []
        failed_tickers = []
        
        ticker_iter = tqdm(tickers) if verbose else tickers
        
        for ticker in ticker_iter:
            try:
                df = self.load_single_ticker(ticker)
                
                # Filter by date if specified
                if start_date:
                    df = df[df.index >= start_date]
                if end_date:
                    df = df[df.index <= end_date]
                
                # Check minimum days
                if len(df) < min_days:
                    if verbose:
                        print(f"Skipping {ticker}: only {len(df)} days (need {min_days})")
                    continue
                
                # Add ticker column
                df['Ticker'] = ticker
                df = df.reset_index().set_index(['Date', 'Ticker'])
                
                data_list.append(df)
                
            except Exception as e:
                failed_tickers.append((ticker, str(e)))
                if verbose:
                    print(f"Failed to load {ticker}: {e}")
        
        if failed_tickers and verbose:
            print(f"\nFailed to load {len(failed_tickers)} tickers")
        
        if not data_list:
            raise ValueError("No data loaded successfully")
        
        # Combine all data
        combined = pd.concat(data_list, axis=0)
        
        return combined
    
    def get_sp500_tickers(self) -> List[str]:
        """
        Get list of S&P 500 tickers (if available in dataset).
        
        This is a common subset for portfolio optimization.
        
        Returns
        -------
        List[str]
            List of S&P 500 ticker symbols
        """
        # Common S&P 500 tickers (top 100 by market cap)
        sp500_tickers = [
            'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA', 'BRK.B',
            'V', 'UNH', 'XOM', 'JNJ', 'JPM', 'WMT', 'MA', 'PG', 'CVX', 'HD',
            'ABBV', 'MRK', 'PEP', 'COST', 'AVGO', 'TMO', 'CSCO', 'ADBE', 'ACN',
            'NFLX', 'DHR', 'VZ', 'CMCSA', 'ABT', 'WFC', 'TXN', 'NKE', 'PM',
            'LIN', 'DIS', 'COP', 'NEE', 'T', 'HON', 'QCOM', 'AMGN', 'IBM',
            'AMAT', 'INTU', 'GE', 'CAT', 'PLD', 'SBUX', 'GILD', 'ADI', 'BKNG',
            'MDT', 'ISRG', 'VRTX', 'REGN', 'CI', 'PANW', 'AMT', 'FTNT', 'CDNS',
            'SNPS', 'KLAC', 'ADP', 'APH', 'ANSS', 'DXCM', 'CTSH', 'MCHP', 'CRWD',
            'IDXX', 'FAST', 'PAYX', 'BKR', 'CPRT', 'ODFL', 'CTAS', 'PCAR', 'EXPD',
            'NDAQ', 'TEAM', 'VRSN', 'WDAY', 'ZM', 'DOCN', 'FRSH', 'ESTC', 'NET'
        ]
        
        # Filter to only those available in dataset
        available = self.list_available_tickers()
        sp500_available = [t for t in sp500_tickers if t in available]
        
        return sp500_available
    
    def create_returns_panel(
        self,
        prices: pd.DataFrame,
        method: str = 'log'
    ) -> pd.DataFrame:
        """
        Calculate returns from price panel.
        
        Parameters
        ----------
        prices : pd.DataFrame
            Price panel with MultiIndex (Date, Ticker)
        method : str
            'log' for log returns, 'simple' for simple returns
            
        Returns
        -------
        pd.DataFrame
            Returns panel with same structure
        """
        returns_list = []
        
        for ticker in prices.index.get_level_values('Ticker').unique():
            ticker_prices = prices.xs(ticker, level='Ticker')['Close']
            
            if method == 'log':
                ticker_returns = np.log(ticker_prices / ticker_prices.shift(1))
            else:
                ticker_returns = (ticker_prices / ticker_prices.shift(1)) - 1
            
            ticker_returns = ticker_returns.dropna()
            ticker_returns.name = 'Return'
            ticker_returns = ticker_returns.reset_index()
            ticker_returns['Ticker'] = ticker
            ticker_returns.set_index(['Date', 'Ticker'], inplace=True)
            
            returns_list.append(ticker_returns)
        
        returns = pd.concat(returns_list, axis=0)
        return returns

