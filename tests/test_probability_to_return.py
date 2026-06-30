import pandas as pd
import pytest

from portfolio_opt.data.probability_to_return_converter import ProbabilityToReturnConverter


@pytest.fixture
def converter():
    dates = pd.date_range("2020-01-01", periods=6, freq="B")
    returns = pd.DataFrame(
        {"AAA": [0.01, -0.02, 0.03, -0.01, 0.02, -0.04]},
        index=dates,
    )
    return ProbabilityToReturnConverter(returns, lookback_window=None)


def _r_up_down(converter):
    r = converter.historical_returns["AAA"]
    r_up = r[r > 0].mean()
    r_down = r[r <= 0].mean()
    return r_up, r_down


def test_probability_one_returns_r_up(converter):
    r_up, _ = _r_up_down(converter)
    out = converter.calculate_expected_return(1.0, "AAA", pd.Timestamp("2020-02-01"))
    assert out == pytest.approx(r_up)


def test_probability_zero_returns_r_down(converter):
    _, r_down = _r_up_down(converter)
    out = converter.calculate_expected_return(0.0, "AAA", pd.Timestamp("2020-02-01"))
    assert out == pytest.approx(r_down)


def test_probability_half_is_midpoint(converter):
    r_up, r_down = _r_up_down(converter)
    out = converter.calculate_expected_return(0.5, "AAA", pd.Timestamp("2020-02-01"))
    assert out == pytest.approx(0.5 * r_up + 0.5 * r_down)


def test_unknown_stock_returns_zero(converter):
    out = converter.calculate_expected_return(0.7, "ZZZ", pd.Timestamp("2020-02-01"))
    assert out == 0.0


def test_no_future_leakage(converter):
    # With current_date before any positive day, only the first (positive) return
    # on 2020-01-01 is excluded, so the estimate must not see later data.
    early = converter.calculate_expected_return(1.0, "AAA", pd.Timestamp("2020-01-03"))
    full = converter.calculate_expected_return(1.0, "AAA", pd.Timestamp("2020-02-01"))
    # Only one positive return is available before 2020-01-03, so it differs from
    # the full-sample estimate.
    assert early != pytest.approx(full)
