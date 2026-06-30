"""
Identify the best performing model for each stock after training.

This script reads the model comparison results for each stock and identifies
which model (CART, OCT, XGBoost, SparseLogisticRegression) performed best
based on test AUC.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

def identify_best_models_per_stock(results_dir: Path, stocks: list) -> pd.DataFrame:
    """
    Identify best model for each stock based on test AUC.
    
    Parameters
    ----------
    results_dir : Path
        Directory containing model_comparison_{stock}.csv files
    stocks : list
        List of stock tickers
        
    Returns
    -------
    pd.DataFrame
        DataFrame with columns: Stock, Best_Model, Test_AUC, Test_Accuracy
    """
    best_models = []
    
    for stock in stocks:
        comparison_file = results_dir / f"model_comparison_{stock}.csv"
        
        if not comparison_file.exists():
            print(f"⚠ Warning: No results found for {stock}")
            continue
        
        df = pd.read_csv(comparison_file)
        
        # Find model with highest test AUC
        best_idx = df['Test_AUC'].idxmax()
        best_row = df.loc[best_idx]
        
        best_models.append({
            'Stock': stock,
            'Best_Model': best_row['Model'],
            'Test_AUC': best_row['Test_AUC'],
            'Test_Accuracy': best_row['Test_Accuracy'],
            'Best_Params': best_row['Best_Params']
        })
    
    return pd.DataFrame(best_models)


if __name__ == "__main__":
    # Get list of stocks from selected_stocks_10.csv
    selected_stocks_path = project_root / "data" / "processed" / "selected_stocks_10.csv"
    if not selected_stocks_path.exists():
        # Fallback to 43 stocks if 10 stocks file doesn't exist
        selected_stocks_path = project_root / "data" / "processed" / "selected_stocks_43.csv"
        stocks_df = pd.read_csv(selected_stocks_path)
        stocks = stocks_df['Ticker'].head(10).tolist()
    else:
        stocks_df = pd.read_csv(selected_stocks_path)
        stocks = stocks_df['Ticker'].tolist()
    
    print("="*70)
    print("IDENTIFYING BEST MODELS PER STOCK")
    print("="*70)
    print(f"\nAnalyzing {len(stocks)} stocks: {', '.join(stocks)}")
    
    # Results directory
    results_dir = project_root / "results"
    
    # Identify best models
    best_models_df = identify_best_models_per_stock(results_dir, stocks)
    
    # Save results
    output_path = results_dir / "best_models_per_stock.csv"
    best_models_df.to_csv(output_path, index=False)
    
    print(f"\n✓ Best models identified:")
    print(best_models_df.to_string(index=False))
    print(f"\n✓ Results saved to: {output_path}")

