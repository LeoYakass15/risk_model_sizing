"""Covariance estimation: sample vs Ledoit-Wolf shrinkage.

The sample covariance is noisy when we have many assets and few days.
Ledoit and Wolf (2004, "Honey, I Shrunk the Sample Covariance Matrix")
mix it with a simple, stable target:

    Sigma = delta * F + (1 - delta) * S

S = sample covariance, F = "constant correlation" matrix (each asset keeps
its own vol, but every pair gets the average correlation). delta (between 0
and 1) is given by a closed formula: more noise in S -> more shrinkage.
"""
import numpy as np
import pandas as pd


def sample_cov(returns):
    return returns.cov().values


def ledoit_wolf(returns):
    """Return (shrunk covariance, delta). Formula of Ledoit-Wolf (2004)."""
    x = returns.values - returns.values.mean(axis=0)
    t, n = x.shape
    s = x.T @ x / t                                   # sample covariance
    var = np.diag(s)
    sd = np.sqrt(var)
    corr = s / np.outer(sd, sd)
    r_bar = (corr.sum() - n) / (n * (n - 1))          # average correlation

    f = r_bar * np.outer(sd, sd)                      # target
    np.fill_diagonal(f, var)

    # pi: how noisy each entry of S is
    y = x ** 2
    pi_mat = y.T @ y / t - s ** 2
    pi = pi_mat.sum()

    # rho: covariance between the noise of S and the noise of F
    theta = ((x ** 3).T @ x) / t - var[:, None] * s    # theta[i, j]
    rho = np.trace(pi_mat)
    for i in range(n):
        for j in range(n):
            if i != j:
                rho += r_bar / 2 * (sd[j] / sd[i] * theta[i, j] + sd[i] / sd[j] * theta[j, i])

    gamma = ((f - s) ** 2).sum()                      # distance target / sample
    delta = max(0.0, min(1.0, (pi - rho) / gamma / t))
    return delta * f + (1 - delta) * s, delta


def min_variance_weights(cov):
    """Minimum variance portfolio (fully invested, shorts allowed)."""
    inv = np.linalg.inv(cov)
    w = inv @ np.ones(len(cov))
    return w / w.sum()


def min_variance_test(returns, window=63, step=21):
    """Out-of-sample test of the two estimators.

    Every month: estimate the covariance on the last `window` days, build the
    minimum variance portfolio, hold it for the next month. A better
    covariance gives a lower realised vol. Nothing from the future is used.
    """
    rows = []
    for start in range(window, len(returns) - step, step):
        past = returns.iloc[start - window:start]
        future = returns.iloc[start:start + step]
        lw_cov, delta = ledoit_wolf(past)
        rows.append({
            "date": returns.index[start],
            "sample": future.values @ min_variance_weights(sample_cov(past)),
            "ledoit_wolf": future.values @ min_variance_weights(lw_cov),
            "delta": delta,
        })
    out = pd.DataFrame(rows).set_index("date")
    daily = pd.DataFrame({k: np.concatenate(out[k].values) for k in ["sample", "ledoit_wolf"]})
    return out["delta"], daily
