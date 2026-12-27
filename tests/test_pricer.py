import numpy as np
import pandas as pd
import pytest

from riskbid.pricer import price_basket

TRADE_DATE = "2026-04-01"


def make_market():
    """80 business days: two CA banks that follow XIU.TO plus their own noise."""
    rng = np.random.default_rng(0)
    dates = pd.bdate_range(end="2026-04-10", periods=80, name="date")
    mkt = rng.normal(0, 0.01, len(dates))
    rets = {
        "XIU.TO": mkt,
        "AAA.TO": mkt + rng.normal(0, 0.005, len(dates)),
        "BBB.TO": mkt + rng.normal(0, 0.005, len(dates)),
    }
    frames = [
        pd.DataFrame(
            {
                "ret": r,
                "close": 50.0,
                "share_adv_20": 1_000_000.0,
                "vol_20": 0.011,
                "spread_20": 0.001,
                "ticker": t,
            },
            index=dates,
        )
        for t, r in rets.items()
    ]
    features = pd.concat(frames).set_index("ticker", append=True).sort_index()
    universe = pd.DataFrame(
        {
            "kind": ["etf", "stock", "stock"],
            "country": "CA",
            "currency": "CAD",
            "sector": ["Broad Market", "Financials", "Financials"],
        },
        index=pd.Index(["XIU.TO", "AAA.TO", "BBB.TO"], name="ticker"),
    )
    fx = pd.Series(1.4, index=dates)
    return features, universe, fx


def make_basket(shares=100_000, side="sell"):
    return pd.DataFrame({"ticker": ["AAA.TO", "BBB.TO"], "shares": shares, "side": side})


def test_prices_a_basket_end_to_end():
    out = price_basket(make_basket(), *make_market(), TRADE_DATE)
    assert set(out) == {"summary", "hedge", "bid"}
    assert out["summary"]["gross_cad"] == pytest.approx(10_000_000)
    assert out["bid"]["days"] == pytest.approx(1.0)  # 10% of ADV at 10% participation
    assert out["bid"]["spread_bps"] == pytest.approx(5.0)


def test_client_sell_is_hedged_by_shorting_the_etf():
    out = price_basket(make_basket(side="sell"), *make_market(), TRADE_DATE)
    assert out["hedge"]["ratios"]["XIU.TO"] == pytest.approx(1.0, abs=0.15)
    assert out["hedge"]["notionals"]["XIU.TO"] < 0


def test_client_buy_flips_the_hedge_but_not_the_bid():
    sell = price_basket(make_basket(side="sell"), *make_market(), TRADE_DATE)
    buy = price_basket(make_basket(side="buy"), *make_market(), TRADE_DATE)
    sell_hedge = sell["hedge"]["notionals"]["XIU.TO"]
    assert buy["hedge"]["notionals"]["XIU.TO"] == pytest.approx(-sell_hedge)
    assert buy["bid"]["bid_bps"] == pytest.approx(sell["bid"]["bid_bps"])


def test_premium_uses_vol_after_the_hedge():
    out = price_basket(make_basket(), *make_market(), TRADE_DATE)
    resid_vol = out["hedge"]["resid_vol"]
    assert resid_vol < out["hedge"]["basket_vol"]
    assert out["bid"]["premium_bps"] == pytest.approx(resid_vol * np.sqrt(1 + 1 / 3) * 1e4)


def test_future_data_does_not_change_the_price():
    features, universe, fx = make_market()
    before = price_basket(make_basket(), features, universe, fx, TRADE_DATE)
    changed = features.copy()
    future = changed.index.get_level_values("date") >= pd.Timestamp(TRADE_DATE)
    changed.loc[future, ["ret", "close", "vol_20", "spread_20"]] = 9.0
    after = price_basket(make_basket(), changed, universe, fx, TRADE_DATE)
    assert after["bid"]["bid_bps"] == pytest.approx(before["bid"]["bid_bps"])


def test_bigger_basket_wider_bid():
    small = price_basket(make_basket(100_000), *make_market(), TRADE_DATE)
    big = price_basket(make_basket(400_000), *make_market(), TRADE_DATE)
    assert big["bid"]["bid_bps"] > small["bid"]["bid_bps"]
