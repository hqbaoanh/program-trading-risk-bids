import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from riskbid.backtest import (
    basket_pnl,
    forward_returns,
    random_basket,
    run_backtest,
    unwind_schedule,
)


def make_days():
    return pd.Series({"A": 4.0, "B": 0.5, "C": 2.5})


def test_schedule_hand_checked():
    held = unwind_schedule(make_days())
    assert list(held.index) == [1, 2, 3, 4]
    assert list(held["A"]) == pytest.approx([1.0, 0.75, 0.50, 0.25])
    assert list(held["B"]) == pytest.approx([1.0, 0.0, 0.0, 0.0])
    assert list(held["C"]) == pytest.approx([1.0, 0.6, 0.2, 0.0])


def test_schedule_starts_full_and_never_grows():
    held = unwind_schedule(make_days())
    assert (held.loc[1] == 1.0).all()
    assert (held.diff().dropna() <= 0).all().all()
    assert (held >= 0).all().all()


def test_very_liquid_basket_still_has_one_day():
    held = unwind_schedule(pd.Series({"A": 0.1, "B": 0.02}))
    assert held.shape == (1, 2)


def test_float_noise_does_not_add_a_day():
    noisy = pd.Series({"A": 3.0000000000000004})
    assert len(unwind_schedule(noisy)) == 3


def make_features():
    rows = [
        ("2026-01-06", "A", 0.50),
        ("2026-01-06", "B", 0.50),
        ("2026-01-07", "A", 0.01),
        ("2026-01-07", "B", 0.02),
        ("2026-01-08", "A", 0.03),
        ("2026-01-09", "A", -0.01),
        ("2026-01-09", "B", 0.04),
    ]
    index = pd.MultiIndex.from_tuples(
        [(pd.Timestamp(d), t) for d, t, _ in rows], names=["date", "ticker"]
    )
    return pd.DataFrame({"ret": [r for _, _, r in rows]}, index=index).sort_index()


def test_forward_returns_start_on_trade_date():
    fwd = forward_returns(make_features(), ["B", "A"], "2026-01-07", n_days=2)
    assert list(fwd.columns) == ["B", "A"]
    assert list(fwd.index) == [1, 2]
    assert list(fwd["A"]) == pytest.approx([0.01, 0.03])


def test_forward_returns_fill_closed_market_with_zero():
    fwd = forward_returns(make_features(), ["A", "B"], "2026-01-07", n_days=3)
    assert list(fwd["B"]) == pytest.approx([0.02, 0.0, 0.04])


def test_forward_returns_raise_when_data_runs_out():
    with pytest.raises(ValueError):
        forward_returns(make_features(), ["A", "B"], "2026-01-08", n_days=3)


def make_pnl_features():
    rets = {"A": [0.50, 0.01, 0.03], "B": [0.50, 0.02, 0.00], "E": [0.50, 0.01, 0.02]}
    dates = pd.to_datetime(["2026-01-06", "2026-01-07", "2026-01-08"])
    wide = pd.DataFrame(rets, index=dates).rename_axis(index="date", columns="ticker")
    return wide.stack().to_frame("ret")


def make_priced(desk_sign=1):
    by_name = pd.DataFrame(
        {"weight": [0.6, 0.4], "desk_sign": desk_sign, "days_to_unwind": [2.0, 1.0]},
        index=pd.Index(["A", "B"], name="ticker"),
    )
    return {
        "summary": pd.Series({"gross_cad": 1000.0}),
        "hedge": {"ratios": pd.Series({"E": 1.0 * desk_sign})},
        "bid": {"bid_bps": 100.0, "spread_bps": 20.0, "impact_bps": 30.0, "by_name": by_name},
    }


def test_pnl_hand_checked():
    pnl = basket_pnl(make_priced(), make_pnl_features(), "2026-01-07")
    assert pnl["stock_bps"] == pytest.approx(230.0)
    assert pnl["hedge_bps"] == pytest.approx(-160.0)
    assert pnl["cost_bps"] == pytest.approx(50.0)
    assert pnl["pnl_bps"] == pytest.approx(120.0)
    assert pnl["pnl_cad"] == pytest.approx(12.0)
    assert pnl["days"] == 2


def test_pnl_flips_when_the_client_buys():
    pnl = basket_pnl(make_priced(desk_sign=-1), make_pnl_features(), "2026-01-07")
    assert pnl["stock_bps"] == pytest.approx(-230.0)
    assert pnl["hedge_bps"] == pytest.approx(160.0)
    assert pnl["pnl_bps"] == pytest.approx(-20.0)


def test_pnl_is_the_premium_when_prices_do_not_move():
    flat = make_pnl_features() * 0.0
    pnl = basket_pnl(make_priced(), flat, "2026-01-07")
    assert pnl["pnl_bps"] == pytest.approx(50.0)


def make_adv_market():
    tickers = [f"S{i}" for i in range(10)] + ["ETF"]
    dates = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07"])
    index = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    features = pd.DataFrame({"share_adv_20": 1_000_000.0}, index=index)
    features.loc[pd.Timestamp("2026-01-07"), "share_adv_20"] = 9e9
    universe = pd.DataFrame(
        {"kind": ["stock"] * 10 + ["etf"]}, index=pd.Index(tickers, name="ticker")
    )
    return features, universe


def draw(seed=0):
    rng = np.random.default_rng(seed)
    return random_basket(*make_adv_market(), "2026-01-07", rng, n_names=5, max_pct_adv=0.30)


def test_random_basket_has_unique_stocks_and_one_side():
    basket = draw()
    assert list(basket.columns) == ["ticker", "shares", "side"]
    assert basket["ticker"].nunique() == 5
    assert "ETF" not in set(basket["ticker"])
    assert basket["side"].nunique() == 1
    assert basket["side"].iloc[0] in ("buy", "sell")


def test_random_basket_sizes_use_only_past_volume():
    shares = draw()["shares"]
    assert shares.between(10_000, 300_000).all()


def test_random_basket_is_reproducible():
    pdt.assert_frame_equal(draw(seed=1), draw(seed=1))
    assert not draw(seed=1).equals(draw(seed=2))


def make_backtest_market(n_days=70):
    """Six stocks that follow XIU.TO plus their own noise."""
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2026-01-05", periods=n_days, name="date")
    tickers = ["XIU.TO"] + [f"S{i}" for i in range(6)]
    mkt = rng.normal(0, 0.01, n_days)
    rets = {t: mkt + (0 if t == "XIU.TO" else rng.normal(0, 0.005, n_days)) for t in tickers}
    features = pd.DataFrame(rets, index=dates).rename_axis(columns="ticker").stack().to_frame("ret")
    features = features.assign(close=50.0, share_adv_20=1e6, vol_20=0.011, spread_20=0.001)
    universe = pd.DataFrame(
        {
            "kind": ["etf"] + ["stock"] * 6,
            "country": "CA",
            "currency": "CAD",
            "sector": "Broad Market",
        },
        index=pd.Index(tickers, name="ticker"),
    )
    return features, universe, pd.Series(1.4, index=dates)


def test_backtest_has_one_row_per_basket():
    out = run_backtest(*make_backtest_market(), n_baskets=20, n_names=4)
    expected = {"trade_date", "premium_bps", "stock_bps", "hedge_bps", "pnl_bps", "days"}
    assert len(out) == 20
    assert expected <= set(out.columns)


def test_backtest_only_uses_allowed_dates():
    features, universe, fx = make_backtest_market()
    out = run_backtest(features, universe, fx, n_baskets=200, n_names=4)
    dates = features.index.get_level_values("date").unique()
    assert out["trade_date"].min() == dates[60]
    assert out["trade_date"].max() == dates[-3]


def test_backtest_pnl_is_premium_plus_unhedged_moves():
    out = run_backtest(*make_backtest_market(), n_baskets=20, n_names=4)
    expected = out["premium_bps"] + out["stock_bps"] + out["hedge_bps"]
    assert list(out["pnl_bps"]) == pytest.approx(list(expected))


def test_backtest_is_reproducible():
    market = make_backtest_market()
    first = run_backtest(*market, n_baskets=5, seed=1, n_names=4)
    pdt.assert_frame_equal(first, run_backtest(*market, n_baskets=5, seed=1, n_names=4))
    assert not first.equals(run_backtest(*market, n_baskets=5, seed=2, n_names=4))
