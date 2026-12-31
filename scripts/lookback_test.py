import pandas as pd

from riskbid.backtest import run_backtest
from riskbid.data import fx_rate, load_prices, load_universe
from riskbid.features import build_features

labels = ["lowest", "low", "high", "highest"]

universe = load_universe()
prices = load_prices(list(universe.index), "2022-01-01", "2026-12-25")
features = build_features(prices, universe)
fx = fx_rate(prices)

for lookback in [60, 120, 250]:
    res = run_backtest(
        features, universe, fx, n_baskets=2000, seed=1, lookback=lookback, min_history=250
    )
    res["z"] = (res["stock_bps"] + res["hedge_bps"]) / res["premium_bps"]
    early = res["trade_date"] < "2025-01-01"

    for period, part in [("2023-24", res[early]), ("2025-26", res[~early])]:
        groups = pd.qcut(res["premium_bps"], 4, labels=labels)
        sd = part.groupby(groups, observed=True)["z"].std()
        print(
            lookback,
            period,
            "all:",
            round(part["z"].std(), 2),
            sd.round(2).to_dict(),
            "gap:",
            round(sd.max() - sd.min(), 2),
        )
