import numpy as np
import pandas as pd

from riskbid.pricer import price_basket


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
    future = features[features.index.get_level_values("date") >= trade_date]
    wide = future["ret"].unstack("ticker")
    wide = wide.reindex(columns=tickers)
    wide = wide.head(n_days)

    if len(wide) < n_days:
        raise ValueError(f"Need {n_days} days of data from {trade_date.date()}, found {len(wide)}")

    wide.index = range(1, n_days + 1)
    return wide.fillna(0.0)


def basket_pnl(priced: dict, features: pd.DataFrame, trade_date: str) -> dict:
    """Desk P&L for one basket, from taking it on until it is fully sold.

    Returns a dict with:
    - bid_bps: what the client paid
    - stock_bps: price moves on the stocks still held
    - hedge_bps: price moves on the ETF hedge, which shrinks as the basket is sold
    - cost_bps: spread + impact paid to sell
    - pnl_bps: bid + stock + hedge - cost
    - pnl_cad: pnl_bps / 1e4 * gross_cad
    - days: number of days in the unwind
    """
    bid_bps = priced["bid"]["bid_bps"]
    names = priced["bid"]["by_name"]
    ratios = priced["hedge"]["ratios"]
    held = unwind_schedule(names["days_to_unwind"])
    n = len(held)
    stock_rets = forward_returns(features, list(names.index), trade_date, n)
    etf_rets = forward_returns(features, list(ratios.index), trade_date, n)

    stock_bps = (held * stock_rets * names["weight"] * names["desk_sign"]).sum().sum() * 1e4

    basket_held = (held * names["weight"]).sum(axis=1)

    hedge_bps = -(((etf_rets * ratios).sum(axis=1) * basket_held).sum()) * 1e4

    cost_bps = priced["bid"]["spread_bps"] + priced["bid"]["impact_bps"]
    pnl_bps = hedge_bps + stock_bps + bid_bps - cost_bps
    pnl_cad = pnl_bps / 1e4 * priced["summary"]["gross_cad"]
    return {
        "bid_bps": bid_bps,
        "stock_bps": stock_bps,
        "hedge_bps": hedge_bps,
        "cost_bps": cost_bps,
        "pnl_bps": pnl_bps,
        "pnl_cad": pnl_cad,
        "days": n,
    }


def random_basket(
    features: pd.DataFrame,
    universe: pd.DataFrame,
    trade_date: str,
    rng: np.random.Generator,
    n_names: int = 15,
    max_pct_adv: float = 0.30,
) -> pd.DataFrame:
    """A made-up client basket with columns ticker, shares, side.

    - n_names different stocks (no ETFs), chosen at random
    - each size is a random 1% to max_pct_adv of share_adv_20, using data before trade_date
    - one random side, 'buy' or 'sell', for the whole basket
    """
    past = features[features.index.get_level_values("date") < pd.Timestamp(trade_date)]

    adv = past["share_adv_20"].groupby(level="ticker").last()
    stocks = universe.index[universe["kind"] == "stock"]
    adv = adv[adv.index.isin(stocks)].dropna()

    tickers = rng.choice(adv.index.to_numpy(), size=n_names, replace=False)
    pct = rng.uniform(0.01, max_pct_adv, size=n_names)
    shares = (pct * adv[tickers].to_numpy()).round().astype(int)

    side = rng.choice(["buy", "sell"])

    return pd.DataFrame({"ticker": tickers, "shares": shares, "side": side})


def run_backtest(
    features: pd.DataFrame,
    universe: pd.DataFrame,
    fx: pd.Series,
    n_baskets: int = 200,
    seed: int = 0,
    n_names: int = 15,
    lookback: int = 60,
    max_days: int = 3,
    max_pct_adv: float = 0.3,
    min_history: int = 60,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = features.index.get_level_values("date").unique().sort_values()
    allowed = dates[max(lookback, min_history) : len(dates) - max_days + 1]

    baskets = []
    for _ in range(n_baskets):
        trade_date = pd.Timestamp(rng.choice(allowed))
        basket = random_basket(features, universe, trade_date, rng, n_names, max_pct_adv)
        priced = price_basket(basket, features, universe, fx, trade_date, lookback=lookback)
        pnl = basket_pnl(priced, features, trade_date)
        baskets.append(
            {"trade_date": trade_date, "premium_bps": priced["bid"]["premium_bps"], **pnl}
        )

    return pd.DataFrame(baskets)
