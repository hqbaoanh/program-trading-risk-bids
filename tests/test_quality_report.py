import pandas as pd

from riskbid.data import quality_report


def make_dirty_panel():
    dates = pd.date_range("2026-01-05", periods=4, freq="B", name="date")
    frames = {
        "AAA": pd.DataFrame(
            {
                "high": [11.0] * 4,
                "low": [9.0] * 4,
                "close": [10.0] * 4,
                "adj_close": [10.0] * 4,
                "volume": [100.0] * 4,
            },
            index=dates,
        ),
        "BBB": pd.DataFrame(
            {
                "high": [11.0, 11.0, 9.0, 21.0],
                "low": [9.0, 9.0, 11.0, 19.0],
                "close": [10.0, 10.0, 10.0, 20.0],
                "adj_close": [10.0, 10.0, 10.0, 20.0],
                "volume": [100.0, 0.0, 100.0, 100.0],
            },
            index=dates,
        ),
    }
    return pd.concat(frames, names=["ticker", "date"]).swaplevel().sort_index()


def test_clean_ticker_has_no_flags():
    report = quality_report(make_dirty_panel())
    aaa = report.loc["AAA"]
    assert aaa["zero_volume"] == 0
    assert aaa["bad_ohlc"] == 0
    assert aaa["big_move"] == 0
    assert aaa["n_days"] == 4


def test_dirty_ticker_flags_each_problem_once():
    report = quality_report(make_dirty_panel())
    bbb = report.loc["BBB"]
    assert bbb["zero_volume"] == 1
    assert bbb["bad_ohlc"] == 1
    assert bbb["big_move"] == 1


def test_report_has_date_range():
    report = quality_report(make_dirty_panel())
    assert report.loc["AAA", "first_date"] == pd.Timestamp("2026-01-05")
    assert report.loc["AAA", "last_date"] == pd.Timestamp("2026-01-08")
