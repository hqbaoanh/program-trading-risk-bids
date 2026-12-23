import pandas as pd

from riskbid.data import COLUMNS, fx_rate
from riskbid.features import build_features


def make_mixed_panel(n=25):
    dates = pd.date_range("2026-01-05", periods=n, freq="B", name="date")
    stock = pd.DataFrame({c: [10.0 + i * 0.1 for i in range(n)] for c in COLUMNS}, index=dates)
    stock["high"] = stock["close"] + 0.2
    stock["low"] = stock["close"] - 0.2
    stock["volume"] = 1000.0
    fx = pd.DataFrame({c: [1.37] * n for c in COLUMNS}, index=dates)
    fx["volume"] = 0.0
    frames = {"AAA": stock, "CAD=X": fx}
    return pd.concat(frames, names=["ticker", "date"]).swaplevel().sort_index()


def make_universe():
    return pd.DataFrame({"kind": ["stock", "fx"]}, index=pd.Index(["AAA", "CAD=X"], name="ticker"))


def test_fx_is_excluded():
    out = build_features(make_mixed_panel(), make_universe(), window=20)
    assert list(out.index.get_level_values("ticker").unique()) == ["AAA"]


def test_all_feature_columns_added():
    out = build_features(make_mixed_panel(), make_universe(), window=20)
    for col in ["ret", "vol_20", "share_adv_20", "dollar_adv_20", "spread_20"]:
        assert col in out.columns


def test_features_filled_after_warmup():
    out = build_features(make_mixed_panel(), make_universe(), window=20)
    last = out.xs("AAA", level="ticker").iloc[-1]
    assert last[["ret", "vol_20", "share_adv_20", "dollar_adv_20", "spread_20"]].notna().all()


def test_fx_rate_returns_close_by_date():
    rate = fx_rate(make_mixed_panel())
    assert len(rate) == 25
    assert (rate == 1.37).all()
