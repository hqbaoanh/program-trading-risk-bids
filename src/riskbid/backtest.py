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
