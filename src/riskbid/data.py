from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

COLUMNS = ["open", "high", "low", "close", "adj_close", "volume"]


def clean_raw(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn yfinance output into a clean daily table.

    Output rules:
    - columns exactly COLUMNS, in that order (lowercase, 'Adj Close' -> 'adj_close')
    - index is dates with no timezone, named 'date', sorted oldest to newest
    - rows with a missing close are dropped
    - empty input returns an empty table that still has COLUMNS
    """
    if raw.empty:
        return pd.DataFrame(columns=COLUMNS, index=pd.DatetimeIndex([], name="date"))

    df = raw.rename(
        columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Adj Close": "adj_close",
            "Volume": "volume",
        }
    )

    df = df[COLUMNS]

    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)

    df.index.name = "date"

    df = df.sort_index()

    df = df.dropna(subset=["close"])

    return df


def download_ticker(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download daily prices for one ticker and return clean_raw() of it."""
    raw = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=False)
    # auto-adjust = False matters here. Without it, yf overwrites Close with adjusted prices, and drops the Adj Close column

    return clean_raw(raw)


def load_ticker(
    ticker: str,
    start: str,
    end: str,
    cache_dir: str | Path = "data/raw",
    refresh: bool = False,
    fetch: Callable = download_ticker,
) -> pd.DataFrame:
    """Return clean daily prices, reading from the cache when possible.

    - cache file: <cache_dir>/<ticker>_<start>_<end>.parquet
    - file exists and refresh is False -> read and return it, no download
    - otherwise -> fetch(ticker, start, end), save it, return it
    - empty download -> return it but do NOT save
    """
    path = Path(cache_dir) / f"{ticker}_{start}_{end}.parquet"

    if path.exists() and not refresh:
        return pd.read_parquet(path=path)

    df = fetch(ticker=ticker, start=start, end=end)

    if not df.empty:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path=path)

    return df


def load_universe(path: str | Path = "config/universe.csv") -> pd.DataFrame:
    """Read the universe CSV, indexed by ticker."""
    return pd.read_csv(path, index_col="ticker")


def load_prices(
    tickers: list[str],
    start: str,
    end: str,
    cache_dir: str | Path = "data/raw",
    fetch: Callable = download_ticker,
) -> pd.DataFrame:
    """Load many tickers into one long table.

    - index: MultiIndex (date, ticker), sorted
    - columns: COLUMNS
    - tickers that come back empty are skipped, and their names are printed
    """
    frames = {}
    skipped = []

    for ticker in tickers:
        df = load_ticker(ticker, start=start, end=end, cache_dir=cache_dir, fetch=fetch)

        if df.empty:
            skipped.append(ticker)
        else:
            frames[ticker] = df

    if skipped:
        print(f"Skipped (no data): {skipped}")
    panel = pd.concat(frames, names=["ticker", "date"])
    panel = panel.swaplevel()  # (date, ticker)
    panel = panel.sort_index()
    return panel


def quality_report(panel: pd.DataFrame, jump_threshold: float = 0.25) -> pd.DataFrame:
    """One row per ticker, counting suspicious days.

    Columns:
    - n_days: number of rows
    - first_date, last_date
    - zero_volume: days with volume == 0
    - bad_ohlc: days where high < low, or close is above high or below low
    - big_move: days where |log return of adj_close| > jump_threshold
    """
    flags = pd.DataFrame(index=panel.index)
    flags["zero_volume"] = panel["volume"] == 0
    flags["bad_ohlc"] = (
        (panel["high"] < panel["low"])
        | (panel["close"] > panel["high"])
        | (panel["close"] < panel["low"])
    )

    log_price = np.log(panel["adj_close"])
    ret = log_price.groupby(level="ticker").diff()

    flags["big_move"] = ret.abs() > jump_threshold

    report = flags.groupby(level="ticker").sum()
    report["n_days"] = panel.groupby(level="ticker").size()

    dates = pd.Series(panel.index.get_level_values("date"), index=panel.index)
    report["first_date"] = dates.groupby(level="ticker").min()
    report["last_date"] = dates.groupby(level="ticker").max()

    return report


def fx_rate(panel: pd.DataFrame, ticker: str = "CAD=X") -> pd.Series:
    """Daily USD/CAD close (CAD per 1 USD), indexed by date."""
    return panel.xs(ticker, level="ticker")["close"]
