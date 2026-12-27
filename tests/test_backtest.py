import pandas as pd
import pytest

from riskbid.backtest import forward_returns, unwind_schedule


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
