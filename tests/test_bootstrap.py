import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from riskbid.bootstrap import bootstrap_sd


def make_trades(months=("2024-01", "2024-02", "2024-03", "2024-04")):
    rng = np.random.default_rng(0)
    n = 40 * len(months)
    groups = ["low", "high"] * (n // 2)
    return pd.DataFrame({"month": np.repeat(months, 40), "group": groups, "z": rng.normal(size=n)})


def test_bootstrap_has_one_row_per_draw_and_one_column_per_group():
    out = bootstrap_sd(make_trades(), n_boot=20)
    assert len(out) == 20
    assert set(out.columns) == {"low", "high"}


def test_bootstrap_keeps_months_whole():
    trades = make_trades(months=("2024-01",))
    out = bootstrap_sd(trades, n_boot=20)
    actual = trades.groupby("group")["z"].std()
    assert out["low"].to_numpy() == pytest.approx(actual["low"])


def test_bootstrap_draws_differ_and_are_reproducible():
    out = bootstrap_sd(make_trades(), n_boot=20, seed=1)
    assert out["low"].nunique() > 1
    pdt.assert_frame_equal(out, bootstrap_sd(make_trades(), n_boot=20, seed=1))
