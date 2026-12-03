"""Load the data: daily ETF returns and the risk-free rate."""
import pandas as pd

ASSETS = ["SPY", "IWM", "EFA", "EEM", "VNQ", "TLT", "IEF", "TIP", "LQD", "HYG", "GLD", "DBC"]
BENCHMARKS = ["RPAR", "ALLW", "ABRZX"]


def load_prices():
    return pd.read_csv("data/prices.csv", index_col=0, parse_dates=True)


def load_returns():
    """Daily returns of the 12 ETFs, from the first day all of them trade."""
    prices = load_prices()[ASSETS].dropna()
    return prices.pct_change().dropna()


def load_rates(index):
    """3M T-bill (daily cash rate, decimal) and 10Y yield (%), on the given dates."""
    rates = pd.read_csv("data/rates.csv", index_col=0, parse_dates=True)
    rates = rates.ffill().reindex(index, method="ffill")
    cash = rates["DGS3MO"] / 100 / 252
    return cash, rates["DGS10"]
