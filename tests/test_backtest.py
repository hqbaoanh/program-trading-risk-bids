import pandas as pd
import pytest

from riskbid.backtest import unwind_schedule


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
