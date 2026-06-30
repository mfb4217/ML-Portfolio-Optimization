import numpy as np
import pandas as pd

from portfolio_opt.utils.covariance import (
    estimate_covariance_matrix,
    estimate_correlation_matrix,
)


def _sample_returns(seed=0, n=200):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    data = rng.normal(0, 0.01, size=(n, 3))
    return pd.DataFrame(data, index=dates, columns=["A", "B", "C"])


def test_sample_covariance_matches_pandas():
    returns = _sample_returns()
    cov = estimate_covariance_matrix(returns, method="sample")
    pd.testing.assert_frame_equal(cov, returns.cov())


def test_covariance_is_square_and_symmetric():
    returns = _sample_returns()
    cov = estimate_covariance_matrix(returns, method="sample")
    assert cov.shape == (3, 3)
    assert list(cov.index) == list(cov.columns) == ["A", "B", "C"]
    np.testing.assert_allclose(cov.values, cov.values.T)


def test_window_uses_only_recent_rows():
    returns = _sample_returns()
    cov_window = estimate_covariance_matrix(returns, method="sample", window=50)
    pd.testing.assert_frame_equal(cov_window, returns.iloc[-50:].cov())


def test_correlation_has_unit_diagonal():
    returns = _sample_returns()
    corr = estimate_correlation_matrix(returns)
    np.testing.assert_allclose(np.diag(corr.values), np.ones(3), atol=1e-12)
