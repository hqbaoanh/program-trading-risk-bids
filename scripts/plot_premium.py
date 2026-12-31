from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from riskbid.backtest import run_backtest
from riskbid.data import fx_rate, load_prices, load_universe
from riskbid.features import build_features

LABELS = ["Lowest", "Low", "High", "Highest"]
OUT = Path("docs/premium_check.png")


def sd_by_group(results: pd.DataFrame) -> pd.Series:
    """Standard deviation of (unhedged move / premium), by premium quarter."""
    z = (results["stock_bps"] + results["hedge_bps"]) / results["premium_bps"]
    groups = pd.qcut(results["premium_bps"], 4, labels=LABELS)
    return z.groupby(groups, observed=True).std()


def plot(sd: pd.Series, n_baskets: int, out: Path) -> None:
    ink, muted, blue = "#191919", "#666666", "#257de0"
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
    fig.patch.set_facecolor("white")

    ax.bar(sd.index, sd, width=0.36, color=blue)
    for i, value in enumerate(sd):
        ax.text(
            i,
            min(value, 0.95) - 0.04,
            f"{value:.2f}",
            ha="center",
            va="top",
            color="white",
            weight="bold",
        )

    ax.axhline(1, color=muted, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.text(
        3.95,
        1.02,
        "1.0 = premium\nmatches the risk",
        color=ink,
        fontsize=9,
        va="bottom",
        ha="right",
    )

    ax.set_xlim(-0.5, 4.0)
    ax.set_ylim(0, 1.3)
    ax.set_yticks([0, 0.5, 1.0])
    ax.tick_params(length=0, colors=muted)
    ax.set_xlabel("Trades grouped by the premium charged", color=muted)
    ax.set_ylabel("Typical unhedged move ÷ premium", color=muted)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")

    fig.suptitle(
        "The highest premiums are larger than the risk they cover", x=0.02, ha="left", weight="bold"
    )
    subtitle = f"{n_baskets:,} simulated baskets. Below 1 means the desk charged too much."
    fig.text(0.02, 0.89, subtitle, fontsize=10, color=muted)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)


if __name__ == "__main__":
    universe = load_universe()
    prices = load_prices(list(universe.index), "2022-01-01", "2026-12-25")
    features = build_features(prices, universe)

    results = run_backtest(
        features, universe, fx_rate(prices), n_baskets=2000, seed=1, min_history=250
    )
    sd = sd_by_group(results)
    print(sd.round(2))
    print("share of trades that made money:", (results["pnl_bps"] > 0).mean().round(3))
    plot(sd, len(results), OUT)
    print("saved", OUT)
