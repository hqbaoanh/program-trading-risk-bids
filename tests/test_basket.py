import pandas as pd
import pytest

from riskbid.basket import enrich_basket, load_basket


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