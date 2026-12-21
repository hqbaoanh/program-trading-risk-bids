import pandas as pd
import pytest

from riskbid.basket import add_liquidity, basket_summary, enrich_basket, exposure, load_basket


def make_inputs():
    rows = [
        ("2026-01-05", "AAA", 10.0, 1000.0),
        ("2026-01-06", "AAA", 12.0, 2000.0),
        ("2026-01-07", "AAA", 999.0, 9999.0),  # trade date: must NOT be used
        ("2026-01-05", "BBB", 50.0, 500.0),    # BBB's market closed on 01-06
    ]
    features = pd.DataFrame(
        {
            "close": [r[2] for r in rows],
            "share_adv_20": [r[3] for r in rows],
            "vol_20": [0.01] * 4,
            "spread_20": [0.001] * 4,
        },
        index=pd.MultiIndex.from_tuples(
            [(pd.Timestamp(r[0]), r[1]) for r in rows], names=["date", "ticker"]
        ),
    ).sort_index()
    universe = pd.DataFrame(
        {"sector": ["Financials", "Energy"], "country": ["CA", "US"], "currency": ["CAD", "USD"]},
        index=pd.Index(["AAA", "BBB"], name="ticker"),
    )
    fx = pd.Series(
        [1.30, 1.40, 9.99],
        index=pd.DatetimeIndex(["2026-01-05", "2026-01-06", "2026-01-07"]),
    )
    basket = pd.DataFrame({"ticker": ["AAA", "BBB"], "shares": [100, 50], "side": ["sell", "sell"]})
    return basket, features, universe, fx


def test_uses_only_data_before_trade_date():
    out = enrich_basket(*make_inputs(), trade_date="2026-01-07")
    assert out.loc["AAA", "close"] == 12.0
    assert out.loc["AAA", "price_date"] == pd.Timestamp("2026-01-06")


def test_each_ticker_uses_its_own_last_trading_day():
    out = enrich_basket(*make_inputs(), trade_date="2026-01-07")
    assert out.loc["BBB", "close"] == 50.0
    assert out.loc["BBB", "price_date"] == pd.Timestamp("2026-01-05")


def test_notional_converted_to_cad():
    out = enrich_basket(*make_inputs(), trade_date="2026-01-07")
    assert out.loc["AAA", "notional_cad"] == 100 * 12.0
    assert out.loc["BBB", "notional_cad"] == pytest.approx(50 * 50.0 * 1.40)


def test_pct_adv():
    out = enrich_basket(*make_inputs(), trade_date="2026-01-07")
    assert out.loc["AAA", "pct_adv"] == pytest.approx(100 / 2000)
    assert out.loc["BBB", "pct_adv"] == pytest.approx(50 / 500)


def test_unknown_ticker_raises():
    basket, features, universe, fx = make_inputs()
    basket = pd.concat([basket, pd.DataFrame({"ticker": ["ZZZ"], "shares": [1], "side": ["sell"]})])
    with pytest.raises(ValueError):
        enrich_basket(basket, features, universe, fx, trade_date="2026-01-07")


def test_load_basket_rejects_bad_side(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("ticker,shares,side\nAAA,100,hold\n")
    with pytest.raises(ValueError):
        load_basket(path)


def test_load_basket_lowercases_side(tmp_path):
    path = tmp_path / "ok.csv"
    path.write_text("ticker,shares,side\nAAA,100,SELL\n")
    assert load_basket(path)["side"].iloc[0] == "sell"


def make_enriched():
    return pd.DataFrame(
        {
            "side": ["sell", "sell", "buy"],
            "notional_cad": [600.0, 300.0, 100.0],
            "pct_adv": [0.05, 0.30, 0.02],
            "spread_20": [0.001, 0.004, 0.002],
            "sector": ["Financials", "Energy", "Financials"],
            "country": ["CA", "CA", "US"],
        },
        index=pd.Index(["A", "B", "C"], name="ticker"),
    )


def test_weights_sum_to_one():
    liq = add_liquidity(make_enriched())
    assert liq["weight"].sum() == pytest.approx(1.0)
    assert liq.loc["A", "weight"] == pytest.approx(0.6)


def test_days_to_unwind_and_hard_flag():
    liq = add_liquidity(make_enriched(), participation=0.10, hard_days=1.0)
    assert liq.loc["B", "days_to_unwind"] == pytest.approx(3.0)
    assert list(liq.index[liq["hard_to_trade"]]) == ["B"]


def test_summary_gross_net_and_spread():
    summary = basket_summary(add_liquidity(make_enriched()))
    assert summary["gross_cad"] == pytest.approx(1000.0)
    assert summary["net_cad"] == pytest.approx(800.0)
    assert summary["max_days"] == pytest.approx(3.0)
    assert summary["n_hard"] == 1
    assert summary["spread_bps"] == pytest.approx(20.0)


def test_exposure_by_sector():
    exp = exposure(add_liquidity(make_enriched()), by="sector")
    assert exp["Financials"] == pytest.approx(0.7)
    assert exp["Energy"] == pytest.approx(0.3)
    assert exp.index[0] == "Financials"

def test_exposure_by_column(): 
    exp = exposure(add_liquidity(make_enriched()), by="country") 
    assert exp["CA"] == pytest.approx(0.9)
    assert exp["US"] == pytest.approx(0.1)  
    assert exp.index[0] =="CA"