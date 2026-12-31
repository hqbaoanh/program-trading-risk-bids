import numpy as np
import pandas as pd


def bootstrap_sd(trades: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    by_month = {month: trade for month, trade in trades.groupby("month")}
    months = list(by_month)
    rows = []
    for _ in range(n_boot):
        selected = rng.choice(months, size=len(months), replace=True)
        tables = [by_month[month] for month in selected]
        sample = pd.concat(tables)
        result = sample.groupby("group", observed=True)["z"].std()
        rows.append(result)
    return pd.DataFrame(rows).reset_index(drop=True)
