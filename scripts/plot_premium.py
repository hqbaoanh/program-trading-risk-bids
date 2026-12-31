"""Backtest 2,000 baskets and chart whether the premium matches the risk, with error bars."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from riskbid.backtest import run_backtest
from riskbid.bootstrap import bootstrap_sd
from riskbid.data import fx_rate, load_prices, load_universe
from riskbid.features import build_features

LABELS = ["Lowest", "Low", "High", "Highest"]
OUT = Path("docs/premium_check.png")


def add_z(results: pd.DataFrame) -> pd.DataFrame:
    """Add z = unhedged move / premium, the trade month, and the premium quarter."""
    out = results.copy()
    out["z"] = (out["stock_bps"] + out["hedge_bps"]) / out["premium_bps"]
    out["month"] = out["trade_date"].dt.strftime("%Y-%m")
    out["group"] = pd.qcut(out["premium_bps"], 4, labels=LABELS)
    return out


def plot(sd: pd.Series, low: pd.Series, high: pd.Series, n_baskets: int, out: Path) -> None:
    ink, muted, blue = "#191919", "#666666", "#257de0"
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
    fig.patch.set_facecolor("white")

    x = range(len(sd))
    ax.bar(x, sd, width=0.36, color=blue)
    ax.errorbar(
        x, sd, yerr=[sd - low, high - sd], fmt="none", ecolor=ink, elinewidth=1.5, capsize=5
    )
    for i, value in enumerate(sd):
        ax.text(i, 0.06, f"{value:.2f}", ha="center", color="white", weight="bold")

    ax.axhline(1, color=muted, linewidth=1.5, linestyle=(0, (6, 4)))
    note = "1.0 = premium\nmatches the risk"
    ax.text(3.95, 1.02, note, color=ink, fontsize=9, va="bottom", ha="right")

    ax.set_xticks(list(x), sd.index)
    ax.set_xlim(-0.5, 4.0)
    ax.set_ylim(0, 1.35)
    ax.set_yticks([0, 0.5, 1.0])
    ax.tick_params(length=0, colors=muted)
    ax.set_xlabel("Trades grouped by the premium charged", color=muted)
    ax.set_ylabel("Risk seen ÷ premium charged", color=muted)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")

    title = "The highest premiums are larger than the risk they cover"
    fig.suptitle(title, x=0.02, ha="left", weight="bold")
    subtitle = f"{n_baskets:,} simulated baskets. Below 1 means the desk charged too much. Black lines are 95% ranges."
    fig.text(0.02, 0.89, subtitle, fontsize=9.5, color=muted)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)


if __name__ == "__main__":
    universe = load_universe()
    prices = load_prices(list(universe.index), "2022-01-01", "2026-12-25")
    features = build_features(prices, universe)

    results = add_z(
        run_backtest(features, universe, fx_rate(prices), n_baskets=2000, seed=1, min_history=250)
    )
    sd = results.groupby("group", observed=True)["z"].std()
    ranges = bootstrap_sd(results).quantile([0.025, 0.975])

    print(sd.round(2))
    print(ranges.round(2))
    plot(sd, ranges.loc[0.025], ranges.loc[0.975], len(results), OUT)
    print("saved", OUT)
