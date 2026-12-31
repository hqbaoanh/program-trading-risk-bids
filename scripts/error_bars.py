import pandas as pd

from riskbid.backtest import run_backtest
from riskbid.bootstrap import bootstrap_sd
from riskbid.data import fx_rate, load_prices, load_universe
from riskbid.features import build_features

universe = load_universe()
prices = load_prices(list(universe.index), "2022-01-01", "2026-12-25")
features = build_features(prices, universe)
fx = fx_rate(prices)

results = run_backtest(features, universe, fx, n_baskets=2000, seed=1, min_history=250)
results["z"] = (results["stock_bps"] + results["hedge_bps"]) / results["premium_bps"]
results["month"] = results["trade_date"].dt.strftime("%Y-%m")
results["group"] = pd.qcut(results["premium_bps"], 4, labels=["lowest", "low", "high", "highest"])

draws = bootstrap_sd(results)
print(draws.quantile([0.025, 0.975]).round(2))

gap = draws["lowest"] - draws["highest"]
print("lowest minus highest:", gap.quantile([0.025, 0.975]).round(2).tolist())

worst = results["pnl_bps"].nsmallest(len(results) // 100)
print("average of the worst 1%:", round(worst.mean(), 1), "bps")
