import numpy as np
import pandas as pd

from riskbid.data import COLUMNS, clean_raw


def make_raw(): 
    idx = pd.DatetimeIndex(
        ["2026-12-03", "2024-04-28", "2025-06-23"], tz="America/Toronto"
    )

    return pd.DataFrame(
        {
            "Open": [10.0, 9.0, 11.0],
            "High": [11.0, 10.0, 12.0],
            "Low": [9.0, 8.0, 10.0],
            "Close": [10.5, 9.5, np.nan],
            "Adj Close": [10.4, 9.4, np.nan],
            "Volume": [1000, 2000, 1500],
            "Dividends": [0.0, 0.0, 0.0],
            "Stock Splits": [0.0, 0.0, 0.0],
        },
        index=idx,
    )

def test_standard_columns(): 
    out = clean_raw(make_raw())
    assert list(out.columns) == COLUMNS

def test_sorted_no_tz(): 
    out = clean_raw(make_raw())
    assert out.index.is_monotonic_increasing
    assert out.index.tz is None 
    assert out.index.name == "date"

def test_drop_rows_with_missing_close(): 
    out = clean_raw(make_raw())
    assert len(out) == 2 
    assert out["close"].notna().all()

# empty table must not crash -> return the right columns still 
def test_empty_input_keeps_columns(): 
    out = clean_raw(pd.DataFrame())
    assert out.empty
    assert list(out.columns) == COLUMNS



