"""Download the free data used by the project (run once).

- ETF prices (adjusted for dividends) from Yahoo Finance
- 3-month T-bill and 10-year Treasury yields from FRED
"""
import pandas as pd
import yfinance as yf

ASSETS = ["SPY", "IWM", "EFA", "EEM", "VNQ",       # equities and real estate
          "TLT", "IEF", "TIP", "LQD", "HYG",       # bonds and credit
          "GLD", "DBC"]                            # gold and commodities
BENCHMARKS = ["RPAR", "ALLW", "ABRZX"]             # real risk parity funds

prices = yf.download(ASSETS + BENCHMARKS, start="2007-01-01", auto_adjust=True, progress=False)["Close"]
prices.round(4).to_csv("data/prices.csv")

fred = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="
rates = pd.concat([pd.read_csv(fred + s, index_col=0, parse_dates=True, na_values=".") for s in ["DGS3MO", "DGS10"]], axis=1)
rates.loc["2007-01-01":].to_csv("data/rates.csv")
print(prices.tail(2), rates.tail(2))
