import numpy as np
import pandas as pd
import pytest

from riskbid.cost import name_costs, risk_bid, risk_premium_bps


def make_liq():
    return pd.DataFrame(
        {
            "spread_20": [0.001, 0.002],
            "vol_20": [0.02, 0.01],
            "pct_adv": [0.25, 0.04],
            "weight": [0.6, 0.4],
            "days_to_unwind": [6.0, 0.4],
            "notional_cad": [600.0, 400.0],
        },
        index=pd.Index(["A", "B"], name="ticker"),
    )


def test_hand_checked_values():
    out = name_costs(make_liq())
    assert out.loc["A", "half_spread_bps"] == pytest.approx(5.0)
    assert out.loc["A", "impact_bps"] == pytest.approx(100.0)
    assert out.loc["A", "cost_bps"] == pytest.approx(105.0)
    assert out.loc["B", "cost_bps"] == pytest.approx(30.0)


def test_impact_coef_scales_impact_only():
    out0 = name_costs(make_liq(), impact_coef=0.0)
    out2 = name_costs(make_liq(), impact_coef=2.0)
    assert (out0["impact_bps"] == 0).all()
    assert out2.loc["A", "impact_bps"] == pytest.approx(200.0)
    assert out2.loc["A", "half_spread_bps"] == pytest.approx(5.0)


def test_square_root_law():
    liq = make_liq()
    big = liq.copy()
    big["pct_adv"] = liq["pct_adv"] * 4
    ratio = name_costs(big)["impact_bps"] / name_costs(liq)["impact_bps"]
    assert np.allclose(ratio, 2.0)


def test_bigger_size_never_cheaper():
    liq = make_liq()
    big = liq.copy()
    big["pct_adv"] = liq["pct_adv"] * 1.5
    assert (name_costs(big)["cost_bps"] > name_costs(liq)["cost_bps"]).all()


def test_does_not_mutate_input():
    liq = make_liq()
    name_costs(liq)
    assert "cost_bps" not in liq.columns


def test_premium_hand_checked():
    assert risk_premium_bps(0.01, days=6.0) == pytest.approx(100 * np.sqrt(3))


def test_premium_minimum_is_one_overnight():
    assert risk_premium_bps(0.01, days=0.0) == pytest.approx(100.0)


def test_premium_shape_in_days():
    ratio = risk_premium_bps(0.01, days=24.0) / risk_premium_bps(0.01, days=6.0)
    assert ratio == pytest.approx(np.sqrt(3))


def test_premium_scales_with_lambda():
    assert risk_premium_bps(0.01, days=6.0, risk_aversion=0.0) == 0.0
    assert risk_premium_bps(0.01, days=6.0, risk_aversion=0.5) == pytest.approx(50 * np.sqrt(3))


def test_more_risk_never_cheaper():
    assert risk_premium_bps(0.02, days=3.0) > risk_premium_bps(0.01, days=3.0)
    assert risk_premium_bps(0.01, days=5.0) > risk_premium_bps(0.01, days=3.0)


def test_premium_rejects_negative_inputs():
    with pytest.raises(ValueError):
        risk_premium_bps(-0.01, days=2.0)
    with pytest.raises(ValueError):
        risk_premium_bps(0.01, days=-1.0)
    with pytest.raises(ValueError):
        risk_premium_bps(0.01, days=2.0, risk_aversion=-1.0)


def test_bid_hand_checked():
    bid = risk_bid(make_liq(), resid_vol=0.01)
    assert bid["spread_bps"] == pytest.approx(7.0)
    assert bid["impact_bps"] == pytest.approx(68.0)
    assert bid["premium_bps"] == pytest.approx(100 * np.sqrt(3))
    assert bid["days"] == pytest.approx(6.0)
    assert bid["bid_bps"] == pytest.approx(75 + 100 * np.sqrt(3))
    assert bid["bid_cad"] == pytest.approx((75 + 100 * np.sqrt(3)) / 1e4 * 1000)


def test_components_add_up():
    bid = risk_bid(make_liq(), resid_vol=0.01)
    parts = bid["spread_bps"] + bid["impact_bps"] + bid["premium_bps"]
    assert bid["bid_bps"] == pytest.approx(parts)
    by_name = bid["by_name"]["contrib_bps"].sum()
    assert by_name == pytest.approx(bid["spread_bps"] + bid["impact_bps"])


def test_no_risk_means_cost_only():
    bid = risk_bid(make_liq(), resid_vol=0.0)
    assert bid["premium_bps"] == 0.0
    assert bid["bid_bps"] == pytest.approx(75.0)


def test_bigger_basket_wider_bid():
    small = make_liq()
    big = small.copy()
    big["pct_adv"] *= 2
    big["days_to_unwind"] *= 2
    assert risk_bid(big, 0.01)["bid_bps"] > risk_bid(small, 0.01)["bid_bps"]


def test_riskier_basket_wider_bid():
    liq = make_liq()
    assert risk_bid(liq, 0.02)["bid_bps"] > risk_bid(liq, 0.01)["bid_bps"]
