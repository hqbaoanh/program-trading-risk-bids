import numpy as np
import pandas as pd


def return_matrix(
    features: pd.DataFrame, tickers: list[str], trade_date: str, lookback: int = 60
) -> pd.DataFrame:
    """Wide table of daily returns: rows = dates, columns = tickers (in the given order).

    - only dates before trade_date
    - the last `lookback` dates
    - missing returns (market closed) filled with 0
    """
    trade_date = pd.Timestamp(trade_date)
    past = features[features.index.get_level_values("date") < trade_date]
    wide = past["ret"].unstack("ticker")
    wide = wide.reindex(columns=tickers)
    return wide.tail(lookback).fillna(0.0)


def basket_returns(
    liq: pd.DataFrame, features: pd.DataFrame, trade_date: str, lookback: int = 60
) -> pd.Series:
    """Daily return of today's basket over the lookback window, from the desk's side.

    r_B,t = sum_i desk_sign_i * weight_i * ret_i,t
    """
    rets = return_matrix(features, list(liq.index), trade_date, lookback)
    w = liq["desk_sign"] * liq["weight"]
    return (rets * w).sum(axis=1).rename("basket")


def fit_hedge(basket_ret: pd.Series, etf_rets: pd.DataFrame) -> dict:
    """OLS of basket returns on ETF returns, with an intercept.

    Returns a dict with:
    - ratios: pd.Series of hedge ratios h_j, indexed by ETF ticker
    - r_squared: share of basket variance explained by the ETFs
    - basket_vol: sd of basket returns (before hedge)
    - resid_vol: sd of residuals (after hedge)
    """
    y = basket_ret.to_numpy()
    X = etf_rets.to_numpy()
    X1 = np.column_stack([np.ones(len(X)), X])
    coef, *_ = np.linalg.lstsq(X1, y, rcond=None)
    resid = y - X1 @ coef
    return {
        "ratios": pd.Series(coef[1:], index=etf_rets.columns),
        "r_squared": 1 - resid.var(ddof=1) / y.var(ddof=1),
        "basket_vol": y.std(ddof=1),
        "resid_vol": resid.std(ddof=1),
    }



def hedge_notionals(ratios: pd.Series, gross_cad: float) -> pd.Series:
    """CAD amount of each ETF to trade: negative = short. -h_j * gross_cad"""
    return -ratios * gross_cad

BROAD = {"CA": "XIU.TO", "US": "SPY"}

def select_hedge_etfs(liq: pd.DataFrame, universe: pd.DataFrame, min_weight: float = 0.15) -> list[str]:
    """Choose hedge ETFs for a basket.

    - one broad ETF (from BROAD) per country in the basket, largest country first
    - one sector ETF per (country, sector) with weight >= min_weight, largest first,
      if the universe has an ETF for that country and sector
    - no duplicates
    """
     # 1. one broad ETF per country, largest country first
    by_country = liq.groupby("country")["weight"].sum().sort_values(ascending=False)
    etfs = [BROAD[c] for c in by_country.index if c in BROAD]

    # 2. big (country, sector) chunks, largest first
    chunks = liq.groupby(["country", "sector"])["weight"].sum().sort_values(ascending=False)
    chunks = chunks[chunks >= min_weight]

    # 3. add a matching sector ETF for each big chunk, if one exists
    sector_etfs = universe[universe["kind"] == "etf"]
    for country, sector in chunks.index:
        match = sector_etfs[
            (sector_etfs["country"] == country) & (sector_etfs["sector"] == sector)
        ]
        if len(match) > 0 and match.index[0] not in etfs:
            etfs.append(match.index[0])

    return etfs
