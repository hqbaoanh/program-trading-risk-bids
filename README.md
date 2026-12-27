# Program Trading Risk Bids

A risk bid pricer for equity program trades.

When a client wants to sell a basket of stocks, a bank can buy the whole basket at a fixed price and unwind it over the next few days. This project estimates what that price should be. It looks at how liquid each stock is, how much of the basket's risk can be hedged with ETFs, and how much risk is left over.

The next step is a backtest of the pricing on historical market data. The baskets will be simulated. The prices and volumes are real daily data from Yahoo Finance.

## Status

- [x] Data: download, clean and cache daily prices for about 60 Canadian and US stocks and 18 ETFs
- [x] Data checks: flag zero volume, impossible prices and moves over 25% per ticker
- [x] Features: returns, volatility, average daily volume and a bid/ask spread estimate
- [x] Basket analytics
- [x] ETF hedge
- [x] Risk bid model
- [ ] Backtest
- [ ] Dashboard

## How the bid works

The bid is the discount to the last close, in basis points, that the desk charges to take the whole basket.

$$
\text{Bid} = \sum_i w_i \left( \frac{s_i}{2} + Y \sigma_i \sqrt{\frac{Q_i}{V_i}} \right) + \lambda \sigma_{res} \sqrt{1 + \frac{T}{3}}
$$

| Part | What it pays for |
| --- | --- |
| Half spread | Crossing from the mid price to the bid or ask |
| Impact | Moving the price by trading. It grows with the square root of size relative to daily volume |
| Risk premium | Holding the hedged basket for one full night, then selling it down evenly over T days |

- $w_i$ is the stock's share of the basket's value, $s_i$ its spread and $\sigma_i$ its daily volatility
- $Q_i / V_i$ is the number of shares divided by average daily volume
- $\sigma_{res}$ is the daily volatility left after the ETF hedge
- $T$ is the number of days needed to sell the slowest stock at 10% of its daily volume
- $Y$ and $\lambda$ are both set to 1 for now and will be calibrated with the backtest

The hedge is a regression of the basket's returns on ETF returns over the last 60 days. It uses one broad ETF per country, plus sector ETFs for large sector positions. All inputs come from before the trade date.

## Example

`baskets/example_tsx_sell.csv` is a client selling ten large Canadian and US stocks, worth about $53M CAD, on 2026-12-04.

| | Bid (bps) |
| --- | --- |
| Spread | 33.0 |
| Impact | 16.7 |
| Risk premium | 23.7 |
| **Total** | **73.4** |

That is about $389,000 CAD. The spread part is too high, as explained below. The hedge explains 95% of the basket's variance and cuts its daily volatility from 1.05% to 0.23%.

## Known issue: the spread estimate

Pricing this basket showed a problem that the tests did not catch. The spread makes up 33 of the 73.4 bps. The model gives Shopify a half spread of 113 bps and Enbridge exactly 0, which is not realistic for stocks this liquid.

The spread comes from the Abdi-Ranaldo estimator, which uses daily high, low and close prices. For liquid stocks, daily price moves are much larger than the spread, so the estimate is mostly noise. The hedge is not affected, because it only depends on returns.

How I plan to fix it:

1. **Use a simpler rule.** Group stocks into tiers by average daily dollar volume, and give the more liquid tiers a tighter spread, with a minimum of one tick. At a full spread of about 3 bps for stocks this liquid, the bid would be about 42 bps.
2. **Use quoted spreads.** Check the tiers against live bid and ask quotes, and replace them with quoted spreads where the data is available. This is what a desk would use.

## Limitations

- The spread estimate is unreliable for liquid stocks (see above).
- The data is daily, so the model cannot see how prices move within a day.
- Impact does not depend on how fast the basket is sold, so the 10% participation rate is fixed and not optimized.
- Fees, borrow costs and the cost of trading the hedge are not included.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Price the example basket

Run this from the repo root:

```bash
python scripts/price_example.py
```

The first run downloads the prices and saves them to `data/raw`. Later runs read from there.

To price your own basket, make a CSV with the columns `ticker,shares,side` and change the path in the script. Every ticker has to be in `config/universe.csv`.

## Layout

```
baskets/                   example client baskets
config/universe.csv        stocks and ETFs, with country, currency and sector
scripts/price_example.py   prices the example basket
src/riskbid/data.py        download, clean, cache, load, data checks
src/riskbid/features.py    returns, volatility, average daily volume, spread
src/riskbid/basket.py      load a basket, value it, measure its liquidity
src/riskbid/hedge.py       choose hedge ETFs and fit the hedge
src/riskbid/cost.py        spread, impact, risk premium and the bid
src/riskbid/pricer.py      runs every step for one basket
tests/                     pytest tests
```