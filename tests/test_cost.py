import numpy as np
import pandas as pd
import pytest

from riskbid.cost import name_costs


def make_liq():
    return pd.DataFrame(
        {
            "spread_20": [0.001, 0.002],
            "vol_20": [0.02, 0.01],
            "pct_adv": [0.25, 0.04],
            "weight": [0.6, 0.4],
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