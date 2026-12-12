# Program Trading Risk Bids

A risk bid pricer for equity program trades.

When a client wants to sell a basket of stocks, a bank can buy the whole basket at a fixed price and unwind it over the next few days. This project estimates what that price should be. It looks at how liquid each stock is, how much the basket can be hedged with ETFs, and how much risk is left over. Then it backtests the pricing on historical market data.

The baskets in the backtest are simulated. The prices and volumes are real daily data from Yahoo Finance.

## Status

- [x] Data: download, clean and cache daily prices for about 60 Canadian and US stocks and 18 ETFs
- [x] Data checks: flag zero volume, impossible prices and moves over 25% per ticker
- [x] Features: returns, volatility, average daily volume done and and a bid/ask spread estimate
- [x] Basket analytics
- [ ] ETF hedge
- [ ] Risk bid model
- [ ] Backtest
- [ ] Dashboard

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest 
```

## Load the data

```python
from riskbid.data import load_universe, load_prices

universe = load_universe()
prices = load_prices(list(universe.index), "2022-01-01", "2026-12-05")
```

The first run downloads everything and saves it to `data/raw`. Later runs read from there.

## Layout

```
config/universe.csv    stocks and ETFs, with country, currency and sector
src/riskbid/data.py    download, clean, cache, load, data checks
src/riskbid/features.py  returns, volatility, average daily volume, spread
tests/                 pytest tests
```