import numpy as np
import pandas as pd


def name_costs(liq: pd.DataFrame, impact_coef: float = 1.0, window: int = 20) -> pd.DataFrame:
    """Return a copy of add_liquidity's output with, per name, in bps:
    - half_spread_bps = spread_{window} / 2 * 1e4
    - impact_bps      = impact_coef * vol_{window} * sqrt(pct_adv) * 1e4
    - cost_bps        = half_spread_bps + impact_bps
    """
    out = liq.copy()

    out["half_spread_bps"] = out[f"spread_{window}"] / 2 * 1e4
    out["impact_bps"] = impact_coef * out[f"vol_{window}"] * np.sqrt(out["pct_adv"]) * 1e4
    out["cost_bps"] = out["half_spread_bps"] + out["impact_bps"]

    return out


def risk_premium_bps(resid_vol: float, days: float, risk_aversion: float = 1.0) -> float:
    """Premium for holding the hedged basket: full overnight, and then a linear unwind over `days`

    risk_aversion * resid_vol * np.sqrt(1 + days/3) * 1e4
    Raises ValueError if resid_vol, days or risk_aversion is negative.
    """
    if risk_aversion < 0 or resid_vol < 0 or days < 0:
        raise ValueError()

    return risk_aversion * resid_vol * np.sqrt(1 + days / 3) * 1e4


def risk_bid(
    liq: pd.DataFrame,
    resid_vol: float,
    impact_coef: float = 1.0,
    risk_aversion: float = 1.0,
    window: int = 20,
) -> dict:
    """Price a basket as a risk bid.

    Returns a dict with:
    - spread_bps, impact_bps, premium_bps: the three components
    - bid_bps: their sum
    - bid_cad: bid_bps / 1e4 * gross notional (CAD)
    - days: T, the slowest name's days_to_unwind
    - by_name: name_costs output plus contrib_bps = weight * cost_bps
    """

    costs = name_costs(liq=liq, impact_coef=impact_coef, window=window)
    spread_bps = (costs["weight"] * costs["half_spread_bps"]).sum()
    impact_bps = (costs["weight"] * costs["impact_bps"]).sum()
    days = liq["days_to_unwind"].max()
    premium_bps = risk_premium_bps(resid_vol=resid_vol, days=days, risk_aversion=risk_aversion)
    bid_bps = spread_bps + impact_bps + premium_bps
    bid_cad = bid_bps / 1e4 * liq["notional_cad"].abs().sum()

    costs["contrib_bps"] = costs["weight"] * costs["cost_bps"]
    return {
        "spread_bps": spread_bps,
        "impact_bps": impact_bps,
        "premium_bps": premium_bps,
        "bid_bps": bid_bps,
        "bid_cad": bid_cad,
        "days": days,
        "by_name": costs,
    }
