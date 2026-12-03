"""The pod: risk parity book with a vol target and drawdown stops.

How a multi-manager fund (Millennium, Citadel, Balyasny) runs a PM:
1. Vol target: the PM gets a risk budget, here 10% annual vol. Every month
   the book is levered up or down so that its forecast vol = 10%
   (leverage capped at 3x).
2. Drawdown stops, measured from the high-water mark:
   - at -5%  the risk is cut by half,
   - at -7.5% the PM is "stopped out": the book goes flat for 3 months,
     then restarts with a fresh high-water mark.

Simplifications (student version): weights are kept constant between two
monthly rebalances, leverage is financed at the T-bill rate, trading costs
are 2bp of the traded notional. Stops are checked at each close and act
the next day.
"""
import numpy as np
import pandas as pd

from risk import portfolio
from risk.covariance import ledoit_wolf, sample_cov

VOL_TARGET = 0.10
MAX_LEVERAGE = 3.0
COST = 0.0002
REBAL_DAYS = 21
DD_CUT = -0.05          # halve the risk
DD_STOP = -0.075        # stopped out
STOP_DAYS = 63          # 3 months flat after a stop


def target_weights(returns, window, method="risk_parity", shrink=True, vol_target=VOL_TARGET):
    """Monthly weights, computed with the last `window` days only."""
    rows = {}
    for t in range(window, len(returns), REBAL_DAYS):
        past = returns.iloc[t - window:t]
        cov = ledoit_wolf(past)[0] if shrink else sample_cov(past)
        w = getattr(portfolio, method)(cov)
        if vol_target:
            w = w * min(vol_target / portfolio.portfolio_vol(w, cov), MAX_LEVERAGE)
        rows[returns.index[t]] = w
    return pd.DataFrame(rows, index=returns.columns).T


def run(returns, cash, weights, stops=True):
    """Daily P&L of the book, with the drawdown rules if stops=True."""
    w = weights.reindex(returns.index).ffill().dropna()
    r = returns.loc[w.index]
    cash = cash.loc[w.index]

    nav, peak, scale, flat_until = 1.0, 1.0, 1.0, -1
    out = []
    for i, day in enumerate(w.index):
        if i <= flat_until:
            scale = 0.0
        elif scale == 0.0:               # back after a stop: fresh start
            scale, peak = 1.0, nav

        pos = w.iloc[i].values * scale
        prev = w.iloc[i - 1].values * out[-1]["scale"] if i > 0 else np.zeros(len(pos))
        ret = pos @ r.iloc[i].values - (pos.sum() - 1) * cash.iloc[i] - COST * np.abs(pos - prev).sum()
        ret = ret if scale > 0 else cash.iloc[i]          # flat = cash
        nav *= 1 + ret
        peak = max(peak, nav)
        dd = nav / peak - 1
        out.append({"date": day, "ret": ret, "nav": nav, "drawdown": dd, "scale": scale,
                    "leverage": pos.sum()})

        if stops and scale > 0:          # decide tomorrow's risk
            if dd <= DD_STOP:
                flat_until = i + STOP_DAYS
                scale = 0.0
            elif dd <= DD_CUT:
                scale = 0.5
            elif dd > DD_CUT / 2:        # back above -2.5%: full risk again
                scale = 1.0
    return pd.DataFrame(out).set_index("date")


def stats(ret, cash):
    """Annual return, vol, Sharpe (over cash), max drawdown."""
    cash = cash.reindex(ret.index)
    nav = (1 + ret).cumprod()
    years = len(ret) / 252
    return pd.Series({
        "return_%": 100 * (nav.iloc[-1] ** (1 / years) - 1),
        "vol_%": 100 * ret.std() * np.sqrt(252),
        "sharpe": (ret - cash).mean() / ret.std() * np.sqrt(252),
        "max_drawdown_%": 100 * (nav / nav.cummax() - 1).min(),
        "worst_month_%": 100 * ((1 + ret).resample("ME").prod() - 1).min(),
    })


def exposures(ret, spy, yield_10y, window=252):
    """Rolling beta to the S&P 500 and to the 10Y yield (return per +1bp)."""
    dy = yield_10y.diff() * 100                       # bp
    df = pd.DataFrame({"book": ret, "spy": spy, "dy": dy}).dropna()
    beta = df["book"].rolling(window).cov(df["spy"]) / df["spy"].rolling(window).var()
    rate = df["book"].rolling(window).cov(df["dy"]) / df["dy"].rolling(window).var()
    return pd.DataFrame({"beta_spy": beta, "bp_per_bp_10y": rate * 1e4}).dropna()


def fixed_weights(returns, weights):
    """Constant weights (e.g. 60/40), rebalanced every month."""
    w = pd.Series(weights).reindex(returns.columns).fillna(0).values
    dates = returns.index[::REBAL_DAYS]
    return pd.DataFrame([w] * len(dates), index=dates, columns=returns.columns)
