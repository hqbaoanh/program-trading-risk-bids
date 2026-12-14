import numpy as np
import pandas as pd

from riskbid.hedge import basket_returns, return_matrix


def make_features():
    rows = [
        ("2026-01-06", "A", 0.01), ("2026-01-06", "B", 0.02), ("2026-01-06", "E", 0.005),
        ("2026-01-07", "A", 0.02),                            ("2026-01-07", "E", 0.010),
        ("2026-01-08", "A", -0.01), ("2026-01-08", "B", 0.04), ("2026-01-08", "E", 0.000),
        ("2026-01-09", "A", 0.50), ("2026-01-09", "B", 0.50), ("2026-01-09", "E", 0.500),
    ]
    return pd.DataFrame(
        {"ret": [r[2] for r in rows]},
        index=pd.MultiIndex.from_tuples(
            [(pd.Timestamp(r[0]), r[1]) for r in rows], names=["date", "ticker"]
        ),
    ).sort_index()


def make_liq():
    return pd.DataFrame(
        {"desk_sign": [1, -1], "weight": [0.75, 0.25]},
        index=pd.Index(["A", "B"], name="ticker"),
    )


def test_matrix_shape_order_and_no_trade_date():
    m = return_matrix(make_features(), ["E", "A"], trade_date="2026-01-09", lookback=60)
    assert list(m.columns) == ["E", "A"]
    assert len(m) == 3
    assert m.index.max() == pd.Timestamp("2026-01-08")


def test_matrix_lookback_keeps_most_recent_days():
    m = return_matrix(make_features(), ["A"], trade_date="2026-01-09", lookback=2)
    assert list(m.index) == [pd.Timestamp("2026-01-07"), pd.Timestamp("2026-01-08")]


def test_missing_return_filled_with_zero():
    m = return_matrix(make_features(), ["B"], trade_date="2026-01-09")
    assert m.loc["2026-01-07", "B"] == 0.0


def test_basket_returns_weighted_with_desk_sign():
    r = basket_returns(make_liq(), make_features(), trade_date="2026-01-09")
    expected = [0.75 * 0.01 - 0.25 * 0.02, 0.75 * 0.02 - 0.0, 0.75 * -0.01 - 0.25 * 0.04]
    assert np.allclose(r.to_numpy(), expected)
    assert r.name == "basket"


def test_basket_ignores_trade_date_returns():
    r = basket_returns(make_liq(), make_features(), trade_date="2026-01-09")
    assert r.abs().max() < 0.1