import numpy as np
import pandas as pd

def name_costs(liq: pd.DataFrame, impact_coef: float = 1.0, window: int = 20) -> pd.DataFrame:
    """Return a copy of add_liquidity's output with, per name, in bps:
    - half_spread_bps = spread_{window} / 2 * 1e4
    - impact_bps      = impact_coef * vol_{window} * sqrt(pct_adv) * 1e4
    - cost_bps        = half_spread_bps + impact_bps
    """
    out = liq.copy() 

    out["half_spread_bps"] = out[f"spread_20"] / 2 * 1e4
    out["impact_bps"] = impact_coef * out[f"vol_{window}"] * np.sqrt(out["pct_adv"]) * 1e4
    out["cost_bps"] = out["half_spread_bps"] + out["impact_bps"] 

    return out