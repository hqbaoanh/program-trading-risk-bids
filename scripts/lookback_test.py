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
    res = run_backtest(features, universe, fx, n_baskets=500, lookback=lookback, min_history=250)
    res["z"] = (res["stock_bps"] + res["hedge_bps"]) / res["premium_bps"]
    groups = pd.qcut(res["premium_bps"], 4, labels=labels)
    by_group = res.groupby(groups, observed=True)["z"].std().round(2).to_dict()
    print(lookback, "all:", round(res["z"].std(), 2), by_group)
