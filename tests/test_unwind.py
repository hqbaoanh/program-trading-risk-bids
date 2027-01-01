import pandas as pd
import pytest

from riskbid.unwind import effective_days


def test_effective_days_hand_checked():
    weights = pd.Series({"A": 0.6, "B": 0.4})
    days = pd.Series({"A": 2.0, "B": 1.0})
    assert effective_days(weights, days) == pytest.approx(0.61 / 0.52)


def test_one_day_basket_is_exactly_one_day():
    weights = pd.Series({"A": 0.6, "B": 0.4})
    assert effective_days(weights, pd.Series({"A": 0.1, "B": 0.9})) == pytest.approx(1.0)


def test_equal_three_day_basket():
    weights = pd.Series({"A": 0.5, "B": 0.5})
    days = pd.Series({"A": 3.0, "B": 3.0})
    assert effective_days(weights, days) == pytest.approx(1 + 4 / 9 + 1 / 9)
