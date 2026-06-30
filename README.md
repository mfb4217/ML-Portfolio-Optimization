# ML-Driven Portfolio Optimization: A Classification-Based Approach

This repository contains the modeling and optimization pipeline for a project that
combines machine learning classification with classical portfolio theory.
Instead of directly forecasting stock returns (a noisy, low-signal regression
task), we predict the **direction** of next-day returns (up/down) using binary
classification models, convert the resulting probabilities into expected
returns, and feed those into **Mean-Variance** and **CVaR** portfolio
optimization.

Final results (10-stock universe, 2016–2017 out-of-sample test period):

| Strategy | Total Return | Annualized Return | Sharpe Ratio | Max Drawdown |
|---|---|---|---|---|
| Mean-Variance | 41.9% | 40.4% | 3.25 | -10.0% |
| CVaR (95%) | 17.5% | 16.9% | 2.07 | -3.5% |

> This repo contains **code only**. Raw/processed data, trained models, and
> generated results/figures are intentionally excluded (see `.gitignore`) —
> running the pipeline below will regenerate them locally.

## Pipeline Overview

1. **Prepare data** — load raw prices, engineer ~120 features (time-series,
   technical, market-level, cross-sectional), select top features, create the
   binary direction target, and split into train/val/test with no look-ahead
   leakage (`scripts/prepare_classification_data.py`).
2. **Train models per stock** — train CART, OCT, XGBoost, and Sparse Logistic
   Regression for each stock via grid search + cross-validation, using
   [Interpretable AI](https://www.interpretable.ai/) in Julia
   (`scripts/train_models_per_stock.jl`).
3. **Select best model per stock** — pick the model with the highest
   validation/test AUC for each stock (`scripts/identify_best_models.py`).
4. **Optimize and backtest** — convert predicted probabilities to expected
   returns, run daily-rebalanced Mean-Variance and CVaR optimization, and
   backtest over the test period (`scripts/run_classification_optimization.py`).

```
                 ┌──────────────────────┐
 raw prices  ──▶ │ prepare_classification│──▶ train/val/test CSVs
                 │      _data.py         │
                 └──────────────────────┘
                            │
                            ▼
                 ┌──────────────────────┐
                 │train_models_per_stock│──▶ per-stock model JSONs
                 │        .jl           │     + model_comparison CSVs
                 └──────────────────────┘
                            │
                            ▼
                 ┌──────────────────────┐
                 │ identify_best_models │──▶ best_models_per_stock.csv
                 │        .py           │
                 └──────────────────────┘
                            │
                            ▼
                 ┌──────────────────────┐
                 │run_classification_   │──▶ backtest results +
                 │ optimization.py      │     optimization comparison
                 └──────────────────────┘
```

## Repository Structure

```
.
├── pyproject.toml
├── requirements.txt
├── configs/
│   └── config.yaml                                 # dates, universe, feature & model hyperparameters
├── src/
│   └── portfolio_opt/
│       ├── config.py                               # loads configs/config.yaml
│       ├── data/
│       │   ├── kaggle_loader.py                     # loads raw OHLCV data
│       │   ├── classification_prediction_loader.py # loads trained IAI models, gets P(up)
│       │   └── probability_to_return_converter.py  # μ̂ = p·r_up + (1-p)·r_down
│       ├── features/
│       │   ├── engineering.py                       # base lagged-return/volatility/momentum features
│       │   ├── technical_indicators.py             # moving averages, oscillators, vol bands
│       │   └── enhanced_features.py                # + market-level & cross-sectional features
│       ├── optimization/
│       │   ├── base_optimizer.py
│       │   ├── mean_variance.py                    # Markowitz: max μᵀw - λwᵀΣw
│       │   ├── cvar.py                             # CVaR minimization (95% confidence, LP formulation)
│       │   └── risk_parity.py
│       ├── evaluation/
│       │   └── classification_backtest.py          # daily rebalancing backtest loop
│       └── utils/
│           └── covariance.py
├── scripts/
│   ├── prepare_classification_data.py   # Step 1: data prep + feature engineering
│   ├── select_10_stocks.py              # helper: pick 10-stock universe
│   ├── train_models_per_stock.jl        # Step 2: train CART/OCT/XGBoost/SparseLR (Julia/IAI)
│   ├── predict_probabilities.jl         # helper: P(up) inference for a trained IAI model
│   ├── identify_best_models.py          # Step 3: pick best model per stock by test AUC
│   ├── run_classification_optimization.py # Step 4: optimize + backtest
│   ├── calculate_prescriptiveness.py    # coefficient-of-prescriptiveness analysis
│   ├── plot_cumulative_profit.py        # backtest visualization
│   ├── generate_presentation_plots.py   # summary figures
│   └── generate_additional_presentation_plots.py
└── tests/                               # unit tests (covariance, conversion, optimizers)
```

## Setup

```bash
pip install -e .          # installs the portfolio_opt package and dependencies
pip install -e ".[dev]"   # also installs pytest and ruff
```

Model training additionally requires **Julia** with the
[Interpretable AI (IAI)](https://www.interpretable.ai/) package licensed and
installed (plus the `CSV`, `DataFrames`, and `YAML` Julia packages), since CART,
OCT, XGBoost, and Sparse Logistic Regression are all trained through IAI's
optimal tree / optimal feature selection framework.

### Data

This repo does not include any data. To run the pipeline, place raw daily
OHLCV files (one file per ticker, e.g. from the
[Kaggle "Price-Volume Data for All US Stocks & ETFs"](https://www.kaggle.com/datasets/borismarjanovic/price-volume-data-for-all-us-stocks-etfs)
dataset) under `data/raw/`. All other folders (`data/processed/`, `results/`)
are generated by the scripts below.

## Usage

```bash
# 1. Prepare features, target, and train/val/test splits
python scripts/prepare_classification_data.py --num-stocks 10 --test-split-date 2016-11-01 --top-features 120

# 2. Train all models per stock (CART, OCT, XGBoost, Sparse LR)
julia scripts/train_models_per_stock.jl

# 3. Identify the best model per stock (by test AUC)
python scripts/identify_best_models.py

# 4. Run portfolio optimization + backtest (Mean-Variance and CVaR)
python scripts/run_classification_optimization.py --num-stocks 10
```

Each script reads `configs/config.yaml` by default (dates, universe, feature and
model hyperparameters); pass `--config` or flags such as `--num-stocks` to
override individual values. Run the unit tests with `pytest`.

## Method Summary

- **Target**: binary next-day return direction (1 = up, 0 = down).
- **Features**: ~120 features across time-series (lagged returns, rolling
  volatility/momentum), technical indicators, market-level, and
  cross-sectional/relative categories, selected via combined ANOVA
  F-statistic + mutual information + correlation filtering.
- **Models**: CART, Optimal Classification Trees (OCT), XGBoost, and Sparse
  Logistic Regression, trained per stock with grid search and validation AUC.
- **Probability → return conversion**: μ̂ = p·r_up + (1−p)·r_down, where r_up
  and r_down are historical conditional average returns computed only from
  past data (no look-ahead).
- **Optimization**: Mean-Variance (`max μᵀw − λwᵀΣw`) and CVaR minimization
  at the 95% confidence level (LP formulation), both with full-investment,
  long-only constraints, rebalanced daily.
- **Leakage prevention**: strict time-based train/val/test splits (1977–2009 /
  2009–2016 / 2016–2017) and sequential feature scaling fit only on the
  training period.
