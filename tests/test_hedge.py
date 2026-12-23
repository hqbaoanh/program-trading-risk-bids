import numpy as np
import pandas as pd
import pytest

from riskbid.hedge import (
    basket_returns,
    fit_hedge,
    hedge_notionals,
    return_matrix,
    select_hedge_etfs,
)


def make_features():
    rows = [
        ("2026-01-06", "A", 0.01),
        ("2026-01-06", "B", 0.02),
        ("2026-01-06", "E", 0.005),
        ("2026-01-07", "A", 0.02),
        ("2026-01-07", "E", 0.010),
        ("2026-01-08", "A", -0.01),
        ("2026-01-08", "B", 0.04),
        ("2026-01-08", "E", 0.000),
        ("2026-01-09", "A", 0.50),
        ("2026-01-09", "B", 0.50),
        ("2026-01-09", "E", 0.500),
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


def make_etf_data(noise=0.0, n=250, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=n, freq="B")
    etfs = pd.DataFrame({"E1": rng.normal(0, 0.01, n), "E2": rng.normal(0, 0.01, n)}, index=dates)
    basket = 0.8 * etfs["E1"] + 0.3 * etfs["E2"] + rng.normal(0, noise, n)
    return basket.rename("basket"), etfs


def test_recovers_known_hedge_ratios():
    basket, etfs = make_etf_data(noise=0.002)
    fit = fit_hedge(basket, etfs)
    assert fit["ratios"]["E1"] == pytest.approx(0.8, abs=0.05)
    assert fit["ratios"]["E2"] == pytest.approx(0.3, abs=0.05)


def test_perfect_hedge_leaves_no_risk():
    basket, etfs = make_etf_data(noise=0.0)
    fit = fit_hedge(basket, etfs)
    assert fit["resid_vol"] == pytest.approx(0.0, abs=1e-10)
    assert fit["r_squared"] == pytest.approx(1.0)


def test_hedge_reduces_risk():
    basket, etfs = make_etf_data(noise=0.002)
    fit = fit_hedge(basket, etfs)
    assert fit["resid_vol"] < fit["basket_vol"]
    assert 0.0 < fit["r_squared"] < 1.0


def test_unrelated_basket_has_low_r_squared():
    rng = np.random.default_rng(1)
    _, etfs = make_etf_data()
    basket = pd.Series(rng.normal(0, 0.01, len(etfs)), index=etfs.index)
    fit = fit_hedge(basket, etfs)
    assert fit["r_squared"] < 0.1


def test_hedge_notionals_are_shorts_for_long_basket():
    ratios = pd.Series({"E1": 0.8, "E2": 0.3})
    notionals = hedge_notionals(ratios, gross_cad=1_000_000)
    assert notionals["E1"] == pytest.approx(-800_000)
    assert notionals["E2"] == pytest.approx(-300_000)


def make_selection_inputs():
    liq = pd.DataFrame(
        {
            "weight": [0.45, 0.10, 0.25, 0.20],
            "country": ["CA", "CA", "US", "CA"],
            "sector": ["Financials", "Energy", "Information Technology", "Utilities"],
        },
        index=pd.Index(["A", "B", "C", "D"], name="ticker"),
    )
    universe = pd.DataFrame(
        {
            "kind": ["etf"] * 7,
            "country": ["CA", "CA", "CA", "CA", "US", "US", "US"],
            "sector": [
                "Broad Market",
                "Broad Market",
                "Financials",
                "Energy",
                "Broad Market",
                "Broad Market",
                "Information Technology",
            ],
        },
        index=pd.Index(
            ["XIU.TO", "XIC.TO", "XFN.TO", "XEG.TO", "SPY", "QQQ", "XLK"], name="ticker"
        ),
    )
    return liq, universe


def test_broad_then_sector_etfs_in_weight_order():
    liq, universe = make_selection_inputs()
    assert select_hedge_etfs(liq, universe) == ["XIU.TO", "SPY", "XFN.TO", "XLK"]


def test_only_one_broad_etf_per_country():
    liq, universe = make_selection_inputs()
    etfs = select_hedge_etfs(liq, universe)
    assert "XIC.TO" not in etfs
    assert "QQQ" not in etfs


def test_small_chunks_are_skipped():
    liq, universe = make_selection_inputs()
    assert "XEG.TO" not in select_hedge_etfs(liq, universe)


def test_big_chunk_without_an_etf_is_skipped_quietly():
    liq, universe = make_selection_inputs()
    etfs = select_hedge_etfs(liq, universe)
    assert len(etfs) == 4
