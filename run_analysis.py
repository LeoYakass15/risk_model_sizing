"""Risk model and portfolio sizing, run like a pod. Run: python run_analysis.py

1. Covariance: is Ledoit-Wolf better than the sample covariance?
2. Process: choose the covariance window in-sample (2008-2016), test it
   out-of-sample (2017-2026).
3. The pod: risk parity + 10% vol target + drawdown stops (-5% / -7.5%).
4. Benchmarks: 60/40 and real risk parity funds (RPAR, ABRZX, ALLW).
5. Risk report: today's weights, risk contributions and hidden bets.
Charts and tables go to results/.
"""
import os

import numpy as np
import pandas as pd

from risk import backtest as bt
from risk import plots, portfolio
from risk.covariance import ledoit_wolf, min_variance_test
from risk.data import BENCHMARKS, load_prices, load_rates, load_returns

OUT = "results"
WINDOWS = [63, 126, 252]
pd.set_option("display.width", 160)
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")
os.makedirs(OUT, exist_ok=True)

r = load_returns()
cash, yield_10y = load_rates(r.index)
start = r.index[max(WINDOWS)]          # same start for every test (April 2008)
print(f"Data: {r.index[0]:%Y-%m-%d} to {r.index[-1]:%Y-%m-%d}, {r.shape[1]} ETFs")

# ---- 1. Covariance ---------------------------------------------------------
rows = {}
for window in [21, 42, 63, 126]:
    deltas, daily = min_variance_test(r, window)
    vol = 100 * daily.std() * np.sqrt(252)
    rows[window] = {"avg_delta": deltas.mean(), "vol_sample_%": vol["sample"],
                    "vol_ledoit_wolf_%": vol["ledoit_wolf"]}
    if window == 63:
        deltas_63 = deltas
cov_test = pd.DataFrame(rows).T
cov_test.index.name = "window_days"
print("\n== Min variance portfolio, realised vol out-of-sample ==")
print(cov_test)
cov_test.round(2).to_csv(f"{OUT}/covariance_test.csv")
plots.plot_covariance(cov_test, deltas_63, f"{OUT}/01_covariance_test.png")

# ---- 2. Choose the window in-sample, test it out-of-sample ----------------
rows, books = {}, {}
for window in WINDOWS:
    w = bt.target_weights(r, window).loc[start:]
    books[window] = bt.run(r, cash, w, stops=False)
    rows[window] = {
        "sharpe_in_sample": bt.stats(books[window]["ret"].loc[:"2016"], cash)["sharpe"],
        "sharpe_out_of_sample": bt.stats(books[window]["ret"].loc["2017":], cash)["sharpe"],
    }
choice = pd.DataFrame(rows).T
choice.index.name = "window_days"
WINDOW = int(choice["sharpe_in_sample"].idxmax())     # decided with 2008-2016 only
print("\n== Covariance window (risk parity + vol target, no stops) ==")
print(choice)
print(f"Chosen in-sample: {WINDOW} days")
choice.round(2).to_csv(f"{OUT}/window_choice.csv")
plots.plot_window_choice(choice, f"{OUT}/08_window_choice.png")

# ---- 3. The pod and the simpler books --------------------------------------
w_rp = bt.target_weights(r, WINDOW, vol_target=None).loc[start:]
w_ew = bt.target_weights(r, WINDOW, method="equal_weight", vol_target=None).loc[start:]
w_6040 = bt.fixed_weights(r, {"SPY": 0.6, "IEF": 0.4}).loc[start:]
w_pod = bt.target_weights(r, WINDOW).loc[start:]

results = {
    "60/40": bt.run(r, cash, w_6040, stops=False),
    "Equal weight": bt.run(r, cash, w_ew, stops=False),
    "Risk parity": bt.run(r, cash, w_rp, stops=False),
    "Risk parity + vol target": books[WINDOW],
    "Pod (vol target + stops)": bt.run(r, cash, w_pod, stops=True),
}
pod = results["Pod (vol target + stops)"]


def table(res, period):
    return pd.DataFrame({k: bt.stats(v["ret"].loc[period], cash) for k, v in res.items()}).T


perf = pd.concat({"full 2008-2026": table(results, slice(None)),
                  "in-sample 2008-2016": table(results, slice(None, "2016")),
                  "out-of-sample 2017-2026": table(results, slice("2017", None))})
print("\n== Performance ==")
print(perf)
perf.round(2).to_csv(f"{OUT}/performance.csv")

stops = pd.Series({
    "times_risk_halved": int(((pod["scale"] == 0.5) & (pod["scale"].shift() == 1)).sum()),
    "times_stopped_out": int(((pod["scale"] == 0) & (pod["scale"].shift() > 0)).sum()),
    "days_half_risk_%": 100 * (pod["scale"] == 0.5).mean(),
    "days_flat_%": 100 * (pod["scale"] == 0).mean(),
})
print("\n== Drawdown rules ==")
print(stops)
stops.round(2).to_csv(f"{OUT}/stops.csv", header=["value"])

plots.plot_performance({k: v["nav"] for k, v in results.items()}, f"{OUT}/03_performance.png",
                       "Growth of $1 since April 2008")
plots.plot_pod(pod, results["Risk parity + vol target"], f"{OUT}/04_pod_drawdown.png")
plots.plot_vol_target(results["Risk parity"], results["Risk parity + vol target"], f"{OUT}/05_vol_target.png")

# ---- 4. Real risk parity funds ---------------------------------------------
fund_ret = load_prices()[BENCHMARKS].pct_change()
bench_tables, navs = {}, {}
for fund, since in [("RPAR", "2020-01-01"), ("ABRZX", "2010-01-01"), ("ALLW", "2025-03-10")]:
    rows = {k: results[k]["ret"].loc[since:] for k in ["60/40", "Risk parity + vol target", "Pod (vol target + stops)"]}
    rows[fund] = fund_ret[fund].loc[since:].reindex(r.index).dropna()
    bench_tables[f"since {since[:7]} vs {fund}"] = pd.DataFrame({k: bt.stats(v, cash) for k, v in rows.items()}).T
    if fund == "RPAR":
        navs = {k: (1 + v).cumprod() for k, v in rows.items()}
bench = pd.concat(bench_tables)
print("\n== Benchmarks ==")
print(bench)
bench.round(2).to_csv(f"{OUT}/benchmarks.csv")
plots.plot_performance(navs, f"{OUT}/06_benchmarks.png", "Pod vs a real risk parity ETF (RPAR) since 2020",
                       log=False)

# ---- 5. Risk report (as of the last rebalance) -----------------------------
cov = ledoit_wolf(r.iloc[-WINDOW:])[0]
w = portfolio.risk_parity(cov)
lev = min(bt.VOL_TARGET / portfolio.portfolio_vol(w, cov), bt.MAX_LEVERAGE)
report = pd.DataFrame({
    "weight_%": 100 * w,
    "levered_weight_%": 100 * w * lev,
    "asset_vol_%": 100 * np.sqrt(np.diag(cov) * 252),
    "risk_contribution_%": 100 * portfolio.risk_contributions(w, cov),
}, index=r.columns)
print(f"\n== Risk report {r.index[-1]:%Y-%m-%d}: leverage {lev:.2f}x for 10% vol ==")
print(report)
report.round(2).to_csv(f"{OUT}/risk_report.csv")
plots.plot_weights(w_rp, report, f"{OUT}/02_weights.png")

expo = bt.exposures(pod["ret"], r["SPY"], yield_10y)
print("\n== Hidden bets of the pod (average of 1-year rolling) ==")
print(expo.mean())
expo.describe().round(2).to_csv(f"{OUT}/exposures.csv")
plots.plot_exposures(expo, f"{OUT}/07_exposures.png")
