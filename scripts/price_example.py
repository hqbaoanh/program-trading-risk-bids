from riskbid.backtest import basket_pnl
from riskbid.basket import load_basket
from riskbid.data import fx_rate, load_prices, load_universe
from riskbid.features import build_features
from riskbid.pricer import price_basket

universe = load_universe()
prices = load_prices(list(universe.index), "2022-01-01", "2026-12-25")
features = build_features(prices, universe)
basket = load_basket("baskets/example_tsx_sell.csv")

out = price_basket(basket, features, universe, fx_rate(prices), "2026-12-04")

print(out["summary"], "\n")
print(out["hedge"], "\n")
print({k: v for k, v in out["bid"].items() if k != "by_name"}, "\n")
print(out["bid"]["by_name"][["weight", "pct_adv", "half_spread_bps", "impact_bps", "contrib_bps"]])

print(basket_pnl(out, features, "2026-12-04"))
