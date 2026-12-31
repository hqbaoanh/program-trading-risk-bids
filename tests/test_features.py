import numpy as np
import pandas as pd
import pytest

from riskbid.features import (
    add_dollar_adv,
    add_returns,
    add_share_adv,
    add_spread,
    add_tier_spread,
    add_volatility,
)


def make_panel():
    dates = pd.date_range("2026-01-05", periods=5, freq="B", name="date")
    frames = {
        "AAA": pd.DataFrame({"adj_close": [100.0, 110.0, 99.0, 108.9, 108.9]}, index=dates),
        "BBB": pd.DataFrame({"adj_close": [50.0] * 5}, index=dates),
    }
    return pd.concat(frames, names=["ticker", "date"]).swaplevel().sort_index()


def test_returns_are_log_returns():
    out = add_returns(make_panel())
    aaa = out.xs("AAA", level="ticker")["ret"]
    assert np.isclose(aaa.iloc[1], np.log(110 / 100))
    assert np.isclose(aaa.iloc[2], np.log(99 / 110))


def test_first_day_of_each_ticker_has_no_return():
    out = add_returns(make_panel())
    first_day = out.loc["2026-01-05"]["ret"]
    assert first_day.isna().all()


def test_returns_do_not_leak_between_tickers():
    out = add_returns(make_panel())
    bbb = out.xs("BBB", level="ticker")["ret"]
    assert (bbb.iloc[1:] == 0.0).all()


def test_input_is_not_modified():
    panel = make_panel()
    add_returns(panel)
    assert "ret" not in panel.columns


def test_volatility_matches_numpy():
    out = add_volatility(add_returns(make_panel()), window=3)
    aaa = out.xs("AAA", level="ticker")
    rets = aaa["ret"].iloc[1:4].to_numpy()
    assert np.isclose(aaa["vol_3"].iloc[3], np.std(rets, ddof=1))


def test_volatility_needs_full_window():
    out = add_volatility(add_returns(make_panel()), window=3)
    aaa = out.xs("AAA", level="ticker")["vol_3"]
    assert aaa.iloc[:3].isna().all()
    assert aaa.iloc[3:].notna().all()


def test_constant_price_has_zero_volatility():
    out = add_volatility(add_returns(make_panel()), window=3)
    bbb = out.xs("BBB", level="ticker")["vol_3"].dropna()
    assert np.allclose(bbb, 0.0)


def make_volume_panel():
    dates = pd.date_range("2026-01-05", periods=4, freq="B", name="date")
    frames = {
        "AAA": pd.DataFrame(
            {"close": [10.0, 10.0, 20.0, 20.0], "volume": [100.0, 200.0, 300.0, 400.0]},
            index=dates,
        ),
        "BBB": pd.DataFrame(
            {"close": [5.0] * 4, "volume": [1000.0] * 4},
            index=dates,
        ),
    }
    return pd.concat(frames, names=["ticker", "date"]).swaplevel().sort_index()


def test_adv_is_rolling_mean_per_ticker():
    out = add_share_adv(make_volume_panel(), window=2)
    aaa = out.xs("AAA", level="ticker")["share_adv_2"]
    assert np.isnan(aaa.iloc[0])
    assert aaa.iloc[1] == 150.0
    assert aaa.iloc[3] == 350.0


def test_dollar_adv_uses_price_times_volume():
    out = add_dollar_adv(make_volume_panel(), window=2)
    aaa = out.xs("AAA", level="ticker")["dollar_adv_2"]
    assert aaa.iloc[2] == (10.0 * 200 + 20.0 * 300) / 2


def test_adv_does_not_mix_tickers():
    out = add_share_adv(make_volume_panel(), window=2)
    bbb = out.xs("BBB", level="ticker")["share_adv_2"].dropna()
    assert (bbb == 1000.0).all()


def make_spread_panel(n=6):
    dates = pd.date_range("2026-01-05", periods=n, freq="B", name="date")
    closes = [100.5 if i % 2 == 0 else 99.5 for i in range(n)]
    frames = {
        "AAA": pd.DataFrame(
            {"high": [100.5] * n, "low": [99.5] * n, "close": closes, "adj_close": closes},
            index=dates,
        ),
        "BBB": pd.DataFrame(
            {"high": [50.0] * n, "low": [50.0] * n, "close": [50.0] * n, "adj_close": [50.0] * n},
            index=dates,
        ),
    }
    return pd.concat(frames, names=["ticker", "date"]).swaplevel().sort_index()


def test_spread_recovers_known_bid_ask_bounce():
    out = add_spread(make_spread_panel(), window=3)
    aaa = out.xs("AAA", level="ticker")["spread_3"].dropna()
    assert np.allclose(aaa, np.log(100.5 / 99.5))


def test_no_range_means_zero_spread():
    out = add_spread(make_spread_panel(), window=3)
    bbb = out.xs("BBB", level="ticker")["spread_3"].dropna()
    assert np.allclose(bbb, 0.0)


def test_spread_needs_previous_day_plus_full_window():
    out = add_spread(make_spread_panel(), window=3)
    aaa = out.xs("AAA", level="ticker")["spread_3"]
    assert aaa.iloc[:3].isna().all()
    assert aaa.iloc[3:].notna().all()


def test_spread_is_never_negative():
    out = add_spread(make_spread_panel(), window=3)
    assert (out["spread_3"].dropna() >= 0).all()


def test_tier_spread_by_dollar_adv():
    panel = pd.DataFrame({"dollar_adv_20": [500e6, 50e6, 10e6, 1e6], "close": 100.0})
    out = add_tier_spread(panel)
    assert list(out["spread_20"] * 1e4) == pytest.approx([3.0, 8.0, 20.0, 60.0])


def test_tier_spread_is_at_least_one_tick():
    panel = pd.DataFrame({"dollar_adv_20": [500e6], "close": [2.0]})
    assert add_tier_spread(panel)["spread_20"].iloc[0] == pytest.approx(0.005)


def test_tier_spread_is_missing_without_adv():
    panel = pd.DataFrame({"dollar_adv_20": [np.nan], "close": [100.0]})
    assert add_tier_spread(panel)["spread_20"].isna().all()
