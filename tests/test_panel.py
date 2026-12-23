from pathlib import Path

import pandas as pd

from riskbid.data import COLUMNS, load_prices, load_universe

UNIVERSE_CSV = Path(__file__).parents[1] / "config" / "universe.csv"


def fake_fetch(ticker, start, end):
    if ticker == "BAD":
        return pd.DataFrame(columns=COLUMNS, index=pd.DatetimeIndex([], name="date"))
    idx = pd.DatetimeIndex(["2026-12-01", "2026-12-02"], name="date")
    base = 10.0 if ticker == "AAA" else 20.0
    return pd.DataFrame({c: [base, base + 1] for c in COLUMNS}, index=idx)


def test_panel_index_and_columns(tmp_path):
    panel = load_prices(
        ["AAA", "BBB"], "2026-12-01", "2026-12-03", cache_dir=tmp_path, fetch=fake_fetch
    )
    assert list(panel.index.names) == ["date", "ticker"]
    assert list(panel.columns) == COLUMNS
    assert len(panel) == 4
    assert panel.index.is_monotonic_increasing


def test_values_stay_with_their_ticker(tmp_path):
    panel = load_prices(
        ["AAA", "BBB"], "2026-12-01", "2026-12-03", cache_dir=tmp_path, fetch=fake_fetch
    )
    assert panel.loc[(pd.Timestamp("2026-12-02"), "BBB"), "close"] == 21.0
    assert panel.loc[(pd.Timestamp("2026-12-01"), "AAA"), "close"] == 10.0


def test_empty_ticker_is_skipped(tmp_path):
    panel = load_prices(
        ["AAA", "BAD"], "2026-12-01", "2026-12-03", cache_dir=tmp_path, fetch=fake_fetch
    )
    assert list(panel.index.get_level_values("ticker").unique()) == ["AAA"]


def test_load_universe_reads_config():
    uni = load_universe(UNIVERSE_CSV)
    assert uni.index.name == "ticker"
    assert {"kind", "country", "currency", "sector"} <= set(uni.columns)
    assert uni.loc["RY.TO", "kind"] == "stock"
    assert uni.loc["XIU.TO", "kind"] == "etf"
