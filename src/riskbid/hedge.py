import pandas as pd


def return_matrix(
    features: pd.DataFrame, tickers: list[str], trade_date: str, lookback: int = 60
) -> pd.DataFrame:
    """Wide table of daily returns: rows = dates, columns = tickers (in the given order).

    - only dates before trade_date
    - the last `lookback` dates
    - missing returns (market closed) filled with 0
    """
    


def basket_returns(
    liq: pd.DataFrame, features: pd.DataFrame, trade_date: str, lookback: int = 60
) -> pd.Series:
    """Daily return of today's basket over the lookback window, from the desk's side.

    r_B,t = sum_i desk_sign_i * weight_i * ret_i,t
    """
    