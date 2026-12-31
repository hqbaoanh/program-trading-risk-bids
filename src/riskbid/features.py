import numpy as np
import pandas as pd


def add_returns(panel: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of panel with a 'ret' column: daily log return of adj_close.

    - computed separately for each ticker
    - each ticker's first day is NaN (no previous price)
    """
    out = panel.copy()
    log_price = np.log(out["adj_close"])
    # adj_close for in case of a split, ...
    # adj_close is the price series whose returns reflect what a holder actually earned
    out["ret"] = log_price.groupby(level="ticker").diff()

    return out


def add_volatility(panel: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Return a copy of panel with a f'vol_{window}' column.

    - rolling standard deviation of 'ret' over `window` days, per ticker
    - NaN until a ticker has `window` returns
    - expects the 'ret' column to exist
    """
    out = panel.copy()

    # rolling std of returns over `window` days, separtely for each ticker
    # volatility is the std of last `window` return
    out[f"vol_{window}"] = (
        out["ret"]
        .groupby(level="ticker")
        .transform(lambda s: s.rolling(window, min_periods=window).std())
    )

    return out


# dollar adv is for comparing liquidity across stocks
def add_dollar_adv(panel: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    out = panel.copy()

    volume = out["volume"] * out["close"]

    out[f"dollar_adv_{window}"] = volume.groupby(level="ticker").transform(
        lambda s: s.rolling(window, min_periods=window).mean()
    )

    return out


# share adv is for comparing a basket's order to the stick itself
def add_share_adv(panel: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    out = panel.copy()

    out[f"share_adv_{window}"] = (
        out["volume"]
        .groupby(level="ticker")
        .transform(lambda s: s.rolling(window, min_periods=window).mean())
    )

    return out


# Abdi Ranaldo estimator
# c = lnC, n = lnH + lnL /2
# s^2 = 4 E[(ct-1 - nt)(ct-1- nt-1)]


def add_spread(panel: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Return a copy with f'spread_{window}': Abdi-Ranaldo bid/ask spread estimate.

    - uses adjusted high, low and close
    - day t uses only days t-1 and t (no look-ahead)
    - rolling mean over `window` days, per ticker
    - negative estimates clipped to 0 before the square root
    """
    out = panel.copy()
    factor = out["adj_close"] / out["close"]

    c = np.log(out["adj_close"])
    eta = (np.log(out["high"] * factor) + np.log(out["low"] * factor)) / 2

    c_prev = c.groupby(level="ticker").shift(1)
    eta_prev = eta.groupby(level="ticker").shift(1)

    product = (c_prev - eta_prev) * (c_prev - eta)
    mean = product.groupby(level="ticker").transform(
        lambda s: s.rolling(window, min_periods=window).mean()
    )
    out[f"spread_{window}"] = np.sqrt((4 * mean).clip(lower=0))

    return out


def add_tier_spread(panel: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    out = panel.copy()

    dollar_adv = out[f"dollar_adv_{window}"]

    tick = 0.01 / out["close"]
    tier_spread = (
        np.select([dollar_adv >= 1e8, dollar_adv >= 2e7, dollar_adv >= 5e6], [3, 8, 20], default=60)
        / 1e4
    )
    out[f"spread_{window}"] = np.maximum(tick, tier_spread).where(dollar_adv.notna())

    return out


def build_features(panel: pd.DataFrame, universe: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """All features for stocks and ETFs, FX excluded.

    Adds: ret, vol_{window}, adv_{window}, dollar_adv_{window}, spread_{window}
    """
    tradable = universe.index[universe["kind"] != "fx"]

    mask = panel.index.get_level_values("ticker").isin(tradable)
    out = panel[mask]

    out = add_returns(out)
    out = add_volatility(out, window)
    out = add_dollar_adv(out, window)
    out = add_share_adv(out, window)
    out = add_tier_spread(out, window)

    return out
