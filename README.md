# Risk Model and Portfolio Sizing: Running a Risk Parity Book Like a Pod

Multi-manager hedge funds do not ask a PM "what is
your view?" first. They ask "how much risk are you running, and when do you cut it?".
Each PM gets a **risk budget** (a target volatility) and **hard drawdown limits**:
lose about 5% and your capital is cut, lose 7.5% and you are out.

In this project I build that risk machinery from scratch and test it honestly:

1. **Risk model**: estimate the covariance matrix with **Ledoit-Wolf shrinkage**
   and check whether it beats the plain sample covariance.
2. **Sizing**: build a **risk parity** book (each asset brings the same risk),
   then lever it to a **10% volatility target**.
3. **Pod rules**: halve the risk at **-5%** drawdown, go flat for 3 months at **-7.5%**.
4. **Research process**: choose parameters on 2008-2016 only, then test on
   2017-2026 (**out-of-sample**), and compare with real risk parity funds.

**Data** (free): daily prices of 12 ETFs from Yahoo Finance, April 2007 to October
2026, and the 3-month T-bill and 10-year Treasury yields from FRED.

| Equities | Bonds and credit | Real assets |
|---|---|---|
| SPY (S&P 500), IWM (small caps), EFA (developed ex-US), EEM (emerging) | TLT (20Y+ Treasuries), IEF (7-10Y), TIP (inflation-linked), LQD (IG credit), HYG (high yield) | VNQ (REITs), GLD (gold), DBC (commodities) |

## 1. The risk model: does Ledoit-Wolf shrinkage help?

The sample covariance is noisy: with 12 assets there are 78 correlations to
estimate, and a 3-month window only has 63 days. Ledoit and Wolf (2004) mix it with
a stable target where every pair of assets has the **average correlation**:

> Sigma = delta × target + (1 − delta) × sample

The shrinkage intensity delta comes from a closed formula: the noisier the sample,
the more we shrink. I coded the formula by hand (`risk/covariance.py`).

**Test**: every month, build the minimum variance portfolio with each estimator,
hold it for one month, and measure its realised vol. A better covariance gives a
lower vol. Only past data is used.

| Window | Average delta | Realised vol, sample | Realised vol, Ledoit-Wolf |
|---|---|---|---|
| 21 days | 0.35 | 5.73% | **5.34%** |
| 42 days | 0.22 | **4.46%** | 4.62% |
| 63 days | 0.16 | **4.30%** | 4.52% |
| 126 days | 0.10 | **4.28%** | 4.36% |

![Covariance test](results/01_covariance_test.png)

**Takeaway**: shrinkage helps when the window is short compared with the number of
assets (21 days for 12 assets). With 3 months or more of data and only 12 assets,
the sample covariance is good enough, and shrinkage slightly hurts. Ledoit-Wolf
matters most for a large equity book (hundreds of stocks). I keep it in the book
because it is cheap insurance: it never makes the matrix unstable.

## 2. Sizing: risk parity and a 10% vol target

**Risk parity (equal risk contribution)**. The risk contribution of asset *i* is
w_i × (Sigma w)_i / portfolio variance, and the contributions add up to 100%.
Risk parity finds the weights where each of the 12 ETFs brings 1/12 of the risk
(Maillard, Roncalli and Teiletche, 2010). I solve it with a simple coordinate
descent: one weight at a time, each update is a small quadratic equation.

Low vol assets (Treasuries, TIPS, IG credit) get large weights, and volatile assets
(emerging markets, gold) get small ones:

![Weights](results/02_weights.png)

**Vol target**. An unlevered risk parity book only has about 7% vol, because it is
mostly bonds. A pod scales the book to its risk budget: every month,
leverage = 10% / forecast vol, capped at 3x. Leverage is financed at the T-bill rate.

**Risk report on 27 October 2026**: leverage **2.1x** to reach 10% vol. The largest
levered positions are HYG, DBC and TIP (about 31-32% of capital each), and each
asset contributes 8.3% of the risk (`results/risk_report.csv`).

## 3. Pod rules: drawdown stops

The drawdown is measured from the high-water mark:
- below **-5%**, the risk is cut by half, and it goes back to full above -2.5%;
- below **-7.5%**, the PM is **stopped out**: the book goes to cash for 3 months, then
  restarts with a new high-water mark (as if the fund gave the capital to a new PM).

## Results

Monthly rebalancing, 2bp trading cost, April 2008 to October 2026:

| | Return | Vol | Sharpe | Max drawdown | Worst month |
|---|---|---|---|---|---|
| 60/40 (SPY/IEF) | 8.7% | 11.3% | 0.66 | -30.8% | -9.8% |
| Equal weight (12 ETFs) | 6.2% | 11.2% | 0.47 | -33.5% | -14.3% |
| Risk parity | 4.6% | 7.0% | 0.47 | -19.6% | -9.8% |
| Risk parity + vol target | 5.1% | 12.9% | 0.34 | **-38.7%** | **-26.9%** |
| **Pod (vol target + stops)** | **7.2%** | **8.6%** | **0.68** | **-17.0%** | **-7.4%** |

![Performance](results/03_performance.png)

**Leverage without stops is dangerous.** The levered book lost 26.9% in March 2020.
Treasuries and equities fell together for a few days, and a monthly vol target
reacts too late: the 3-month realised vol went to **50%**, five times the target.

![Vol target](results/05_vol_target.png)

**The stops fix most of it.** Over 18 years, the pod halved its risk 23 times and
was stopped out 11 times, so it ran at full risk only 60% of the time. It still
ended with the best Sharpe (0.68) and the smallest drawdown. The max drawdown is
-17%, not -7.5%, for two reasons. First, gap days: in March 2020 the book lost
almost 10% before the stop could act. Second, after each restart the high-water
mark resets, so losses from several "lives" add up.

![Pod drawdown](results/04_pod_drawdown.png)

## 4. Research process: in-sample vs out-of-sample

The only parameter I tuned is the covariance window. I picked the one with the
best Sharpe on **2008-2016**, then looked at **2017-2026** without changing anything:

| Window | Sharpe 2008-2016 | Sharpe 2017-2026 |
|---|---|---|
| **63 days (chosen)** | **0.58** | 0.14 |
| 126 days | 0.49 | 0.16 |
| 252 days | 0.36 | 0.27 |

![Window choice](results/08_window_choice.png)

The ranking **reversed out-of-sample**: the best window in-sample was the worst
afterwards. This is classic overfitting, and the reason funds want to see an
out-of-sample test. The pod's Sharpe also fell, from 1.02 (2008-2016) to 0.35
(2017-2026). Part of that is the market: 2022 was a terrible year for risk parity,
because bonds and equities fell together while rates rose.

## 5. Comparison with real risk parity funds

| Period | Pod | 60/40 | Real fund |
|---|---|---|---|
| 2010-2026 vs **ABRZX** (balanced-risk mutual fund) | 7.4%, Sharpe 0.68, DD -17% | 9.9%, Sharpe 0.84 | 6.1%, Sharpe 0.55, DD -27% |
| 2020-2026 vs **RPAR** (Risk Parity ETF) | 2.1%, Sharpe -0.06, DD -17% | 9.4%, Sharpe 0.55 | 3.6%, Sharpe 0.11, DD -30% |
| Mar 2025-2026 vs **ALLW** (All Weather ETF) | 9.5%, Sharpe 0.63 | 13.2%, Sharpe 0.85 | 13.2%, Sharpe 0.75 |

![Benchmarks](results/06_benchmarks.png)

The pod beats ABRZX over 16 years with a much smaller drawdown. Since 2020, every
risk parity product struggled (RPAR lost 30% peak to trough), and a plain 60/40 did
better. A 60/40 book had a great period for US equities, but it carries much more
equity risk.

## 6. Hidden bets

A pod should know what it is really exposed to. On a 1-year rolling basis:

- **Beta to the S&P 500**: 0.27 on average (between 0.03 and 0.70). The book is not
  market-neutral, but it is far from a long-only equity fund.
- **Rates**: the book loses on average **3.9bp per +1bp** on the 10Y yield, like
  holding a 4-year duration bond. This is the main hidden bet of risk parity, and
  why 2022 hurt so much.

![Exposures](results/07_exposures.png)

**Next steps**: rebalance daily when vol jumps (or use an EWMA vol forecast), trade
futures instead of ETFs, and run the same risk model on a 100-stock long/short book,
where Ledoit-Wolf should matter much more.

## Method and limits

- Weights are kept constant between monthly rebalances (no drift), and the costs are
  a flat 2bp of traded notional.
- Leverage is financed at the T-bill rate, with no spread, and ETFs are used instead
  of futures.
- The data starts in April 2007 (first day of HYG), so the backtest starts in
  April 2008 after one year of history.
- The stop levels (-5% / -7.5%) are typical figures reported in the press for
  multi-manager funds. They are not official rules.

## How to run

```bash
pip install -r requirements.txt
python scripts/download_data.py   # optional: data is already in data/
python run_analysis.py            # charts and tables go to results/
pytest
