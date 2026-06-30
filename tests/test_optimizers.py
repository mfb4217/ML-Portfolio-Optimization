import numpy as np
import pandas as pd
import pytest

from portfolio_opt.optimization.mean_variance import MeanVarianceOptimizer
from portfolio_opt.optimization.cvar import CVaROptimizer

ASSETS = ["A", "B", "C"]


@pytest.fixture
def market():
    mu = pd.Series([0.020, 0.010, 0.015], index=ASSETS)
    cov = pd.DataFrame(
        [[0.040, 0.010, 0.000],
         [0.010, 0.030, 0.005],
         [0.000, 0.005, 0.050]],
        index=ASSETS,
        columns=ASSETS,
    )
    rng = np.random.default_rng(0)
    scenarios = pd.DataFrame(
        rng.multivariate_normal(mu.values, cov.values, size=500),
        columns=ASSETS,
    )
    return mu, cov, scenarios


def test_mean_variance_weights_are_a_valid_portfolio(market):
    mu, cov, _ = market
    weights = MeanVarianceOptimizer(risk_aversion=1.0, long_only=True).optimize(mu, cov)
    assert list(weights.index) == ASSETS
    assert weights.sum() == pytest.approx(1.0, abs=1e-4)
    assert (weights >= -1e-6).all()


def test_mean_variance_respects_max_weight(market):
    mu, cov, _ = market
    weights = MeanVarianceOptimizer(risk_aversion=1.0, max_weight=0.5).optimize(mu, cov)
    assert (weights <= 0.5 + 1e-4).all()


def test_higher_risk_aversion_reduces_variance(market):
    mu, cov, _ = market
    aggressive = MeanVarianceOptimizer(risk_aversion=0.1).optimize(mu, cov)
    conservative = MeanVarianceOptimizer(risk_aversion=50.0).optimize(mu, cov)
    var_aggressive = aggressive.values @ cov.values @ aggressive.values
    var_conservative = conservative.values @ cov.values @ conservative.values
    assert var_conservative <= var_aggressive + 1e-9


def test_cvar_weights_are_a_valid_portfolio(market):
    mu, cov, scenarios = market
    weights = CVaROptimizer(confidence_level=0.95, long_only=True).optimize(
        mu, cov, historical_returns=scenarios
    )
    assert list(weights.index) == ASSETS
    assert weights.sum() == pytest.approx(1.0, abs=1e-4)
    assert (weights >= -1e-6).all()
