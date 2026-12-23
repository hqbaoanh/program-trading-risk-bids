import numpy as np
import pandas as pd

REQUIRED = ["ticker", "shares", "side"]


def load_basket(path) -> pd.DataFrame:
    """Read a basket CSV with columns ticker, shares, side.

    - side is lowercased and must be 'buy' or 'sell'
    - shares must be positive
    - raise ValueError if any check fails
    """
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]

    if missing:
        raise ValueError(f"Basket is missing columns: {missing}")

    df["side"] = df["side"].str.lower()
    if not df["side"].isin(["buy", "sell"]).all():
        raise ValueError("side must be 'buy' or 'sell'")

    if not (df["shares"] > 0).all():
        raise ValueError("share must be positive")
    return df


def enrich_basket(
    basket: pd.DataFrame,
    features: pd.DataFrame,
    universe: pd.DataFrame,
    fx: pd.Series,
    trade_date: str,
    window: int = 20,
) -> pd.DataFrame:
    """One row per basket name, indexed by ticker, using only data before trade_date.

    Adds:
    - price_date: the last date each ticker traded before trade_date
    - close, adv_{window}, vol_{window}, spread_{window} from that date
    - sector, country, currency from the universe
    - fx_to_cad: CAD per unit of local currency (1.0 for CAD names)
    - notional_cad = shares * close * fx_to_cad
    - pct_adv = shares / share_adv_{window}
    Raises ValueError if a basket ticker has no data before trade_date.
    """

    trade_date = pd.Timestamp(trade_date)

    past = features[features.index.get_level_values("date") < trade_date]

    latest = past.groupby(level="ticker").tail(1).reset_index(level="date")
    latest = latest.rename(columns={"date": "price_date"})

    missing = sorted(set(basket["ticker"]) - set(latest.index))
    if missing:
        raise ValueError(f"Basket is missing columns: {missing}")

    cols = ["price_date", "close", f"share_adv_{window}", f"vol_{window}", f"spread_{window}"]
    out = (
        basket.set_index("ticker")
        .join(latest[cols])
        .join(universe[["sector", "country", "currency"]])
    )

    rate = fx[fx.index < trade_date].iloc[-1]
    out["fx_to_cad"] = np.where(out["currency"] == "USD", rate, 1.0)

    out["notional_cad"] = out["shares"] * out["close"] * out["fx_to_cad"]

    out["pct_adv"] = out["shares"] / out[f"share_adv_{window}"]

    return out


def add_liquidity(
    enriched: pd.DataFrame, participation: float = 0.10, hard_days: float = 1.0
) -> pd.DataFrame:
    """Return a copy with:
    - desk_sign: +1 if the client sells (desk goes long), -1 if the client buys
    - weight: |notional_cad| / gross notional
    - days_to_unwind: pct_adv / participation
    - hard_to_trade: days_to_unwind > hard_days
    """
    out = enriched.copy()

    out["desk_sign"] = np.where(out["side"] == "sell", 1, -1)

    gross = out["notional_cad"].abs().sum()

    out["weight"] = out["notional_cad"] / gross

    out["days_to_unwind"] = out["pct_adv"] / participation
    out["hard_to_trade"] = out["days_to_unwind"] > hard_days

    return out


def basket_summary(liq: pd.DataFrame, window: int = 20) -> pd.Series:
    """Basket-level numbers from add_liquidity's output:
    gross_cad, net_cad, n_names, max_days, n_hard, spread_bps
    """
    n_names = len(liq)
    gross_cad = liq["notional_cad"].abs().sum()
    net_cad = (liq["desk_sign"] * liq["notional_cad"]).sum()
    max_days = liq["days_to_unwind"].max()
    n_hard = liq["hard_to_trade"].sum()
    spread_bps = (liq["weight"] * liq[f"spread_{window}"]).sum() * 10000

    return pd.Series(
        {
            "gross_cad": gross_cad,
            "net_cad": net_cad,
            "n_names": n_names,
            "max_days": max_days,
            "n_hard": n_hard,
            "spread_bps": spread_bps,
        }
    )


def exposure(liq: pd.DataFrame, by: str) -> pd.Series:
    """Share of gross notional per group (e.g. by='sector' or 'country'), largest first."""
    gross_cad = liq["notional_cad"].abs().sum()
    per_group = liq["notional_cad"].abs().groupby(liq[by]).sum()
    return (per_group / gross_cad).sort_values(ascending=False)
