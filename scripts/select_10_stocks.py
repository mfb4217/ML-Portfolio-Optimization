"""Select the stock universe from the 43 long-history stocks.

Always includes AA and fills the rest at random. The seed is fixed so the
published universe is reproducible; the universe size comes from the config.
"""

from pathlib import Path
import argparse
import pandas as pd

from portfolio_opt.config import load_config

SELECTION_SEED = 42

project_root = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description="Select the stock universe")
    parser.add_argument('--config', type=str, default=None,
                        help='Path to config YAML (default: configs/config.yaml)')
    parser.add_argument('--num-stocks', type=int, default=None,
                        help='Override number of stocks from config')
    args = parser.parse_args()

    config = load_config(args.config)
    num_stocks = args.num_stocks or config['data']['num_stocks']

    data_dir = project_root / "data" / "processed"
    df = pd.read_csv(data_dir / "selected_stocks_43.csv")

    if 'AA' not in df['Ticker'].values:
        raise ValueError("AA not found in the 43 stocks")

    others = df[df['Ticker'] != 'AA'].sample(n=num_stocks - 1, random_state=SELECTION_SEED)
    aa_row = df[df['Ticker'] == 'AA']
    selected = pd.concat([others, aa_row], ignore_index=True)
    selected = selected.sample(frac=1, random_state=SELECTION_SEED).reset_index(drop=True)

    print(f"Selected {num_stocks} stocks:")
    for i, stock in enumerate(selected['Ticker'].tolist(), 1):
        print(f"{i}. {stock}")

    output_path = data_dir / "selected_stocks_10.csv"
    selected[['Ticker']].to_csv(output_path, index=False)
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()
