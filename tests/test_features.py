import numpy as np
import pandas as pd

from riskbid.features import add_returns, add_volatility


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