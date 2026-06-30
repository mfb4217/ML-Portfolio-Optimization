"""
Select 10 random stocks from the 43 stocks.
"""

import pandas as pd
import random
from pathlib import Path

# Set random seed for reproducibility
random.seed(42)

# Read the 43 stocks
data_dir = Path(__file__).parent.parent / "data" / "processed"
df = pd.read_csv(data_dir / "selected_stocks_43.csv")

# Select 10 random stocks (ensuring AA is included)
# First, make sure AA is in the selection
if 'AA' not in df['Ticker'].values:
    raise ValueError("AA not found in the 43 stocks")

# Select 9 random stocks (excluding AA)
df_without_aa = df[df['Ticker'] != 'AA']
selected_9 = df_without_aa.sample(n=9, random_state=42)

# Add AA to make 10 total
aa_row = df[df['Ticker'] == 'AA']
selected = pd.concat([selected_9, aa_row], ignore_index=True)

# Shuffle to randomize position
selected = selected.sample(frac=1, random_state=42).reset_index(drop=True)

# Get the list
stock_list = selected['Ticker'].tolist()

print('Selected 10 stocks:')
for i, stock in enumerate(stock_list, 1):
    print(f'{i}. {stock}')

# Save to CSV
output_path = data_dir / "selected_stocks_10.csv"
selected[['Ticker']].to_csv(output_path, index=False)
print(f'\n✓ Saved to {output_path}')

