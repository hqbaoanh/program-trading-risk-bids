import numpy as np
import pandas as pd


def unwind_schedule(days_to_unwind: pd.Series) -> pd.DataFrame:
    """Fraction of each name still held going into each day.

    Rows: day 1..N, where N = the slowest name's days_to_unwind, rounded up (at least 1).
    Columns: tickers. Day 1 is always 1.0.
    """

    n = max(int(np.ceil(days_to_unwind.max() - 1e-9)), 1)

    days_sold = np.arange(n).reshape(-1, 1)
    u = days_to_unwind.to_numpy()
    held = np.clip(1 - days_sold / u, 0, None)

    return pd.DataFrame(held, index=range(1, n + 1), columns=days_to_unwind.index)

def forward_returns(
    features: pd.DataFrame, tickers: list[str], trade_date: str, n_days: int
) -> pd.DataFrame:
    """Daily returns for the first n_days on or after trade_date.

    Rows: day 1..n_days (to line up with unwind_schedule). Columns: tickers, in the given order.
    Missing returns (market closed) are 0.
    Raises ValueError if there are fewer than n_days of data.
    """
    trade_date = pd.Timestamp(trade_date)
    future = features[features.index.get_level_values("date")>= trade_date]
    wide = future["ret"].unstack("ticker")
    wide = wide.reindex(columns=tickers)
    wide = wide.head(n_days)
    
    if len(wide) < n_days: 
        raise ValueError(f"Need {n_days} days of data from {trade_date.date()}, found {len(wide)}")
    
    wide.index = range(1, n_days+1)
    return wide.fillna(0.0)
    