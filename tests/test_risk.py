import numpy as np
import pandas as pd

from risk import backtest as bt
from risk import portfolio
from risk.covariance import ledoit_wolf

rng = np.random.default_rng(0)
COV = np.array([[0.04, 0.01, 0.00],
                [0.01, 0.09, 0.02],
                [0.00, 0.02, 0.01]]) / 252


def fake_returns(n_days=300):
    x = rng.multivariate_normal(np.zeros(3), COV, n_days)
    return pd.DataFrame(x, columns=["A", "B", "C"], index=pd.bdate_range("2020-01-01", periods=n_days))


def test_ledoit_wolf_is_between_sample_and_target():
    cov, delta = ledoit_wolf(fake_returns())
    assert 0 <= delta <= 1
    assert np.all(np.linalg.eigvalsh(cov) > 0)


def test_short_window_needs_more_shrinkage():
    r = fake_returns(2000)
    assert ledoit_wolf(r.iloc[:30])[1] > ledoit_wolf(r)[1]


def test_risk_parity_equal_contributions():
    w = portfolio.risk_parity(COV)
    assert abs(w.sum() - 1) < 1e-10 and np.all(w > 0)
    assert np.allclose(portfolio.risk_contributions(w, COV), 1 / 3, atol=1e-6)


def test_uncorrelated_risk_parity_is_inverse_vol():
    cov = np.diag([0.04, 0.01, 0.09])
    assert np.allclose(portfolio.risk_parity(cov), portfolio.inverse_vol(cov))


def test_vol_target_scales_the_book():
    r = fake_returns()
    w = bt.target_weights(r, 126)
    cov = ledoit_wolf(r.iloc[:126])[0]
    assert abs(portfolio.portfolio_vol(w.iloc[0].values, cov) - bt.VOL_TARGET) < 1e-10


def test_stop_out_goes_flat():
    r = fake_returns(100)
    r.iloc[10] = -0.10                      # crash day: -10% on every asset
    w = bt.fixed_weights(r, {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3})
    res = bt.run(r, pd.Series(0.0, index=r.index), w)
    assert res["scale"].iloc[11] == 0       # stopped out the next day
    assert res["scale"].iloc[11 + bt.STOP_DAYS + 1] == 1
