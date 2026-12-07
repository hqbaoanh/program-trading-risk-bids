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
        .transform(lambda s: s.rolling(window, min_periods = window).std())

        
    )

    return out 

# dollar adv is for comparing liquidity across stocks 
def add_dollar_adv(panel: pd.DataFrame, window: int =20 ) -> pd.DataFrame: 
    out = panel.copy()

    volume = out["volume"] * out["close"]

    out[f"dollar_adv_{window}"] = (
        volume
        .groupby(level = "ticker")
        .transform(lambda s: s.rolling(window, min_periods = window).mean())
    )

    return out


# share adv is for comparing a basket's order to the stick itself
def add_share_adv(panel: pd.DataFrame, window: int =20 ) -> pd.DataFrame: 
    out = panel.copy()

    out[f"share_adv_{window}"] = (
        out["volume"]
        .groupby(level = "ticker")
        .transform(lambda s: s.rolling(window, min_periods = window).mean())
    )

    return out