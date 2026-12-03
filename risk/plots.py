"""All charts of the project."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"60/40": "#9e9e9e", "Equal weight": "#bcaaa4", "Risk parity": "#64b5f6",
          "Risk parity + vol target": "#1565c0", "Pod (vol target + stops)": "#d84315",
          "RPAR": "#7cb342", "ABRZX": "#8e24aa", "ALLW": "#fbc02d"}


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_covariance(test, deltas, path):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(test))
    ax[0].bar(x - 0.2, test["vol_sample_%"], 0.4, label="Sample covariance", color="#9e9e9e")
    ax[0].bar(x + 0.2, test["vol_ledoit_wolf_%"], 0.4, label="Ledoit-Wolf", color="#1565c0")
    ax[0].set_xticks(x, [f"{w} days" for w in test.index])
    ax[0].set_ylabel("realised vol of the min variance portfolio (%)")
    ax[0].set_title("Out-of-sample test: lower is better")
    ax[0].legend()
    ax[1].plot(deltas.index, deltas, color="#1565c0")
    ax[1].set_title("Shrinkage intensity delta (63-day window)")
    ax[1].set_ylim(0, 1)
    save(fig, path)


def plot_weights(weights, report, path):
    fig, ax = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [2, 1]})
    ax[0].stackplot(weights.index, (100 * weights).T.values, labels=weights.columns, colors=plt.cm.Paired.colors)
    ax[0].set_ylabel("weight (%)")
    ax[0].set_title("Risk parity weights (before leverage)")
    ax[0].legend(ncol=1, fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
    ax[0].set_ylim(0, 100)
    y = np.arange(len(report))
    ax[1].barh(y - 0.2, report["weight_%"], 0.4, label="weight", color="#9e9e9e")
    ax[1].barh(y + 0.2, report["risk_contribution_%"], 0.4, label="risk contribution", color="#1565c0")
    ax[1].set_yticks(y, report.index)
    ax[1].invert_yaxis()
    ax[1].set_title("Today: weights vs risk (%)")
    ax[1].legend()
    save(fig, path)


def plot_performance(navs, path, title, log=True):
    fig, ax = plt.subplots(figsize=(11, 5))
    for name, nav in navs.items():
        ax.plot(nav.index, nav, label=name, color=COLORS.get(name), lw=2 if "Pod" in name else 1.3)
    if log:
        ax.set_yscale("log")
    ax.set_title(title)
    ax.set_ylabel("value of $1")
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, path)


def plot_pod(pod, no_stops, path):
    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    dd_no = 100 * (no_stops["nav"] / no_stops["nav"].cummax() - 1)
    ax[0].fill_between(dd_no.index, dd_no, 0, color="#bdbdbd", label="without stops")
    ax[0].plot(pod.index, 100 * pod["drawdown"], color="#d84315", lw=1, label="pod (drawdown since last restart)")
    ax[0].axhline(-5, color="k", ls="--", lw=0.8)
    ax[0].axhline(-7.5, color="k", ls=":", lw=0.8)
    ax[0].text(pod.index[0], -4.6, "-5%: risk cut by half", fontsize=8)
    ax[0].text(pod.index[0], -8.8, "-7.5%: stopped out", fontsize=8)
    ax[0].set_ylabel("drawdown (%)")
    ax[0].legend(loc="lower right")
    ax[0].set_title("Drawdown rules of the pod")
    ax[1].fill_between(pod.index, pod["scale"], step="post", color="#d84315", alpha=0.6)
    ax[1].set_ylabel("risk used")
    ax[1].set_yticks([0, 0.5, 1], ["flat", "half", "full"])
    save(fig, path)


def plot_vol_target(unlevered, targeted, path):
    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for name, res in [("Risk parity", unlevered), ("Risk parity + vol target", targeted)]:
        vol = 100 * res["ret"].rolling(63).std() * np.sqrt(252)
        ax[0].plot(vol.index, vol, label=name, color=COLORS[name])
    ax[0].axhline(10, color="k", ls="--", lw=0.8, label="target 10%")
    ax[0].set_ylabel("3-month realised vol (%)")
    ax[0].legend()
    ax[0].set_title("Vol targeting: does the book stay at 10%?")
    ax[1].plot(targeted.index, targeted["leverage"], color=COLORS["Risk parity + vol target"])
    ax[1].set_ylabel("gross leverage (x)")
    save(fig, path)


def plot_exposures(expo, path):
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    ax[0].plot(expo.index, expo["beta_spy"], color="#1565c0")
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_ylabel("beta to S&P 500")
    ax[0].set_title("Hidden bets of the pod (1-year rolling)")
    ax[1].plot(expo.index, expo["bp_per_bp_10y"], color="#d84315")
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].set_ylabel("return (bp) for +1bp on 10Y")
    save(fig, path)


def plot_window_choice(table, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(table))
    ax.bar(x - 0.2, table["sharpe_in_sample"], 0.4, label="in-sample 2008-2016", color="#9e9e9e")
    ax.bar(x + 0.2, table["sharpe_out_of_sample"], 0.4, label="out-of-sample 2017-2026", color="#1565c0")
    ax.set_xticks(x, [f"{w} days" for w in table.index])
    ax.set_ylabel("Sharpe ratio (before stops)")
    ax.set_title("Choosing the covariance window")
    ax.legend()
    save(fig, path)
