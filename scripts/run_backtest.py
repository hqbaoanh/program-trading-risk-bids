from riskbid.backtest import run_backtest
from riskbid.data import fx_rate, load_prices, load_universe
from riskbid.features import build_features

universe = load_universe()
prices = load_prices(list(universe.index), "2022-01-01", "2026-12-25")
features = build_features(prices, universe)

results = run_backtest(features, universe, fx_rate(prices), n_baskets=500)
results.to_csv("data/backtest.csv", index=False)

print(results[["premium_bps", "stock_bps", "hedge_bps", "pnl_bps", "days"]].describe().round(1))
print("share of trades that made money:", (results["pnl_bps"] > 0).mean())
