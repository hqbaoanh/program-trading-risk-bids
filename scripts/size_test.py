from riskbid.backtest import run_backtest
from riskbid.data import fx_rate, load_prices, load_universe
from riskbid.features import build_features

universe = load_universe()
prices = load_prices(list(universe.index), "2022-01-01", "2026-12-25")
features = build_features(prices, universe)
fx = fx_rate(prices)

for name, max_pct_adv, max_days in [("small", 0.10, 1), ("medium", 0.30, 3), ("large", 1.00, 10)]:
    res = run_backtest(
        features, universe, fx, n_baskets=500, max_pct_adv=max_pct_adv, max_days=max_days
    )
    z = (res["stock_bps"] + res["hedge_bps"]) / res["premium_bps"]
    print(
        f"{name:8} premium {res['premium_bps'].mean():6.1f}  sd of z {z.std():.2f}  "
        f"win rate {(res['pnl_bps'] > 0).mean():.1%}"
    )
