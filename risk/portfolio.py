"""Portfolio weights: equal weight, inverse vol and risk parity (ERC).

Risk contribution of asset i = w_i * (Sigma w)_i / portfolio variance.
Contributions add up to 100%. Risk parity (Maillard, Roncalli, Teiletche
2010) looks for weights where every asset brings the same share of risk.
"""
import numpy as np


def equal_weight(cov):
    n = len(cov)
    return np.ones(n) / n


def inverse_vol(cov):
    w = 1 / np.sqrt(np.diag(cov))
    return w / w.sum()


def risk_contributions(w, cov):
    marginal = cov @ w
    return w * marginal / (w @ marginal)


def risk_parity(cov, n_iter=100):
    """Equal risk contribution weights, long only, sum to 1.

    Cyclical coordinate descent (Griveau-Billion, Richard, Roncalli 2013):
    we update one weight at a time so that w_i * (Sigma w)_i is the same for
    every asset. Each update solves a small quadratic equation, so weights
    stay positive. Then we rescale them to sum to 1.
    """
    cov = np.asarray(cov)
    n = len(cov)
    w = inverse_vol(cov)
    for _ in range(n_iter):
        for i in range(n):
            others = cov[i] @ w - cov[i, i] * w[i]          # sum over j != i
            w[i] = (-others + np.sqrt(others ** 2 + 4 * cov[i, i] / n)) / (2 * cov[i, i])
    return w / w.sum()


def portfolio_vol(w, cov):
    """Annualised vol of the portfolio (cov is daily)."""
    return np.sqrt(w @ cov @ w * 252)
