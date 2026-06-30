"""
Load classification model predictions (probabilities) from Julia IAI models.

This module loads trained Julia models and generates probability predictions
for next-day direction (P(up)).
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
import subprocess
import sys
import json


class ClassificationPredictionLoader:
    """
    Load classification model predictions from Julia IAI models.
    """
    
    def __init__(
        self,
        models_dir: Optional[Path] = None,
        data_dir: Optional[Path] = None
    ):
        """
        Initialize classification prediction loader.
        
        Parameters
        ----------
        models_dir : Path, optional
            Directory containing trained Julia models (.json files)
        data_dir : Path, optional
            Directory containing test data
        """
        if models_dir is None:
            project_root = Path(__file__).parent.parent.parent
            models_dir = project_root / "results" / "models" / "per_stock"
        
        if data_dir is None:
            project_root = Path(__file__).parent.parent.parent
            data_dir = project_root / "data" / "processed"
        
        self.models_dir = Path(models_dir)
        self.data_dir = Path(data_dir)
        
        if not self.models_dir.exists():
            raise FileNotFoundError(f"Models directory not found: {self.models_dir}")
    
    def load_model_for_stock(
        self,
        stock: str,
        model_name: str
    ) -> str:
        """
        Get path to model file for a stock.
        
        Parameters
        ----------
        stock : str
            Stock ticker
        model_name : str
            Model name: 'CART', 'OCT', 'XGBoost', 'SparseLogisticRegression'
            
        Returns
        -------
        str
            Path to model file
        """
        # Map model names to file names
        model_file_map = {
            'CART': 'cart',
            'OCT': 'oct',
            'XGBoost': 'xgb',
            'SparseLogisticRegression': 'sparse_lr'
        }
        
        file_suffix = model_file_map.get(model_name, model_name.lower())
        model_path = self.models_dir / f"{stock}_{file_suffix}.json"
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        return str(model_path)
    
    def get_probabilities_julia(
        self,
        model_path: str,
        X: pd.DataFrame,
        julia_script_dir: Optional[Path] = None
    ) -> np.ndarray:
        """
        Get probability predictions from Julia model using a Julia script.
        
        Parameters
        ----------
        model_path : str
            Path to Julia model JSON file
        X : pd.DataFrame
            Feature matrix
        julia_script_dir : Path, optional
            Directory containing Julia helper script
            
        Returns
        -------
        np.ndarray
            Probability of positive class (P(up)) for each sample
        """
        if julia_script_dir is None:
            project_root = Path(__file__).parent.parent.parent
            julia_script_dir = project_root / "scripts"
        
        # Save features to temporary CSV (ensure no index)
        temp_features_path = julia_script_dir / "temp_features_for_prediction.csv"
        # Reset index if it exists and save without index
        X_reset = X.reset_index(drop=True) if hasattr(X, 'index') else X
        X_reset.to_csv(temp_features_path, index=False)
        
        # Create temporary output path
        temp_output_path = julia_script_dir / "temp_probabilities.csv"
        
        # Use the helper Julia script
        helper_script = julia_script_dir / "predict_probabilities.jl"
        
        if not helper_script.exists():
            raise FileNotFoundError(f"Julia helper script not found: {helper_script}")
        
        # Run Julia script
        try:
            result = subprocess.run(
                ['julia', str(helper_script), model_path, str(temp_features_path), str(temp_output_path)],
                capture_output=True,
                text=True,
                check=True
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Julia prediction failed: {e.stderr}")
        finally:
            # Clean up temporary files
            if temp_features_path.exists():
                temp_features_path.unlink()
        
        # Load probabilities
        probs_df = pd.read_csv(temp_output_path)
        probs = probs_df['Probability'].values
        
        # Clean up
        if temp_output_path.exists():
            temp_output_path.unlink()
        
        return probs
    
    def get_probabilities_for_stock(
        self,
        stock: str,
        model_name: str,
        dates: Optional[List] = None
    ) -> pd.DataFrame:
        """
        Get probability predictions for a stock on specific dates.
        
        Parameters
        ----------
        stock : str
            Stock ticker
        model_name : str
            Model name to use
        dates : list, optional
            List of dates to get predictions for. If None, uses all test dates.
            
        Returns
        -------
        pd.DataFrame
            DataFrame with Date, Ticker, Probability columns
        """
        # Load test data
        test_df = pd.read_csv(self.data_dir / "test_data.csv", parse_dates=['Date'])
        
        # Filter to stock
        stock_data = test_df[test_df['Ticker'] == stock].copy()
        
        # Filter to dates if specified
        if dates is not None:
            stock_data = stock_data[stock_data['Date'].isin(dates)]
        
        if len(stock_data) == 0:
            return pd.DataFrame(columns=['Date', 'Ticker', 'Probability'])
        
        # Get features (exclude Date, Ticker, Direction)
        feature_cols = [col for col in stock_data.columns 
                       if col not in ['Date', 'Ticker', 'Direction']]
        X = stock_data[feature_cols]
        
        # Load model and get probabilities
        model_path = self.load_model_for_stock(stock, model_name)
        probabilities = self.get_probabilities_julia(model_path, X)
        
        # Create result DataFrame
        result = pd.DataFrame({
            'Date': stock_data['Date'].values,
            'Ticker': stock,
            'Probability': probabilities
        })
        
        return result
    
    def get_probability_matrix(
        self,
        stocks: List[str],
        best_models: Dict[str, str],
        dates: Optional[List] = None
    ) -> pd.DataFrame:
        """
        Get probability matrix for multiple stocks (Date x Ticker).
        
        Parameters
        ----------
        stocks : List[str]
            List of stock tickers
        best_models : Dict[str, str]
            Dictionary mapping stock to best model name
        dates : list, optional
            List of dates. If None, uses all test dates.
            
        Returns
        -------
        pd.DataFrame
            Probability matrix with Date index and Ticker columns
        """
        all_predictions = []
        
        for stock in stocks:
            model_name = best_models[stock]
            pred_df = self.get_probabilities_for_stock(stock, model_name, dates)
            all_predictions.append(pred_df)
        
        # Combine and pivot
        combined = pd.concat(all_predictions, ignore_index=True)
        prob_matrix = combined.pivot(index='Date', columns='Ticker', values='Probability')
        
        return prob_matrix

