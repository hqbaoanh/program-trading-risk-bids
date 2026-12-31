# Program Trading Risk Bids

[![CI](https://github.com/hqbaoanh/program-trading-risk-bids/actions/workflows/ci.yml/badge.svg)](https://github.com/hqbaoanh/program-trading-risk-bids/actions/workflows/ci.yml)

What should a bank charge to buy a client's whole stock portfolio on the spot, and take on the risk of selling it? This project sets that price, then replays it on real market data to check whether it was fair.

![Risk seen after the trade divided by the premium charged, by premium group](docs/premium_check.png)

- **The price is about right on average.** 87% of 500 simulated trades made money, against about 84% expected if the risk premium is the right size.
- **It charges too much when a basket has been volatile**, by 10% to 33%. A client would take the trade to another bank.
- **I tried a fix that looked great, tested it again, and it did not hold up.** So it is not in the model.

The client orders are simulated. The prices and volumes are real daily data for 62 Canadian and US stocks, from 2022 to 2026.

Built with Python, NumPy, pandas, pytest, Ruff and GitHub Actions.

## Why I built it

I wanted to understand what a program trading desk does. When a fund needs to sell many stocks at once, the desk can buy all of them at a small discount to the last close. This is a risk bid. The desk then hedges with ETFs and sells the stocks over the next few days. If the discount is too small, the desk loses money. If it is too big, another bank wins the trade.

## Results

| Test | Result | How it was measured |
| --- | --- | --- |
| Is the premium the right size? | Risk is 0.92 times the premium (1.0 is perfect) | 500 random baskets, 15 stocks each |
| How often does a trade make money? | 87% (about 84% expected) | Same 500 baskets |
| Average profit per trade | 92.6 bps, almost all of it the 97.2 bps premium | Same 500 baskets, assumes the client accepts every bid |
| How bad are the bad trades? | The worst 1% lost 246 bps on average | 2,000 baskets |
| Does it work for slow baskets? | 0.92, 0.92 and 0.93 for baskets that take 1, 3 and 10 days to sell | 500 baskets of each size |
| Is it fair in all conditions? | 1.07 for the lowest premiums, 0.84 for the highest | 2,000 baskets, the chart above. The difference is 0.23, with a 95% range of 0.08 to 0.41 |

1 bp is 0.01%. "Risk" is the standard deviation of the move the hedge missed divided by the premium. Below 1 means the desk charged too much, above 1 too little.

**Where 84% comes from.** The premium is $\lambda$ times the expected risk, and I set $\lambda = 1$. A trade then loses money only when the hedge misses by more than one standard deviation, which leaves 84% on a normal curve.

**The error bars.** Many of the 2,000 baskets share the same days, so they are not 2,000 separate pieces of evidence. I redraw whole months at a time, 1,000 times, and take the middle 95% (a block bootstrap). The highest group stays below 1 (0.75 to 0.91), so the overcharging is unlikely to come from a few odd months. The lowest group (0.92 to 1.23) includes 1, so I cannot say it is undercharged.

**One real basket.** For ten large stocks worth $53M CAD, on 2026-12-04, the model quotes 41.9 bps, or about $222,000: 1.5 for spread, 16.7 for market impact and 23.7 for risk. The ETF hedge cuts daily volatility from 1.05% to 0.23%.

## How it works

```mermaid
flowchart LR
    A[Client basket] --> B[Size against<br/>daily volume]
    B --> C[Hedge with ETFs]
    C --> D[Set the price]
    D --> E[Sell over the<br/>next days]
    E --> F[Profit or loss]
```

Everything up to the price uses only data from before the trade date. A test changes all later data and checks that the price stays the same.

$$
\text{Bid} = \sum_i w_i \left( \frac{s_i}{2} + Y \sigma_i \sqrt{\frac{Q_i}{V_i}} \right) + \lambda \sigma_{res} \sqrt{1 + \frac{T}{3}}
$$

| Part | What it pays for |
| --- | --- |
| Half the spread, $s_i / 2$ | Selling at the bid instead of the mid price |
| Impact, $Y \sigma_i \sqrt{Q_i / V_i}$ | Pushing the price down by selling. $Q_i / V_i$ is the position divided by daily volume |
| Risk premium, $\lambda \sigma_{res} \sqrt{1 + T/3}$ | Holding what the hedge cannot cover for one night, then selling it evenly over $T$ days |

$w_i$ is each stock's share of the basket, $\sigma_i$ its daily volatility, and $\sigma_{res}$ the basket's daily volatility after the hedge. $Y$ (impact) and $\lambda$ (how much to charge for risk) are both 1.

The hedge is an OLS regression of the basket's returns on ETF returns over the last 60 days.

In the backtest the desk pays the same spread and impact it charged, so those cancel out. Profit is the premium plus whatever the hedge missed. That makes it a test of the premium only.

## What went wrong along the way

**All the tests passed, and the first real price was still wrong.** The model quoted 73.4 bps, and 33 of that was spread. It gave Shopify a half spread of 113 bps and Enbridge exactly 0. Neither makes sense for stocks this liquid. I was using the Abdi-Ranaldo estimator, which works from daily highs, lows and closes. For large stocks the daily moves are so much bigger than the spread that the estimate is mostly noise. The tests only showed that the formula was coded correctly, not that it was the right one to use.

I replaced it with tiers based on daily dollar volume, with a minimum of one cent. The bid fell from 73.4 to 41.9 bps. The backtest profit did not change at all, because the desk charges and pays the same spread. So the backtest could never have caught this.

**I expected large baskets to be overpriced, and they were not.** The formula uses the slowest stock to decide how long the whole basket takes to sell, which looked too cautious. But the slowest stocks are also the biggest positions, so they carry most of the risk.

**A longer window looked like a big improvement, then it wasn't.** The premium comes from the last 60 days, so it overreacts when a basket has been volatile. I tried 120 days. The table shows the gap between the most overcharged and most undercharged group, where 0 is perfectly even:

| Window | First test, 500 baskets | Second test, 2,000 new baskets |
| --- | --- | --- |
| 60 days | 0.34 | 0.23 |
| 120 days | **0.06** | 0.18 |

Most of the first result was luck. I also chose a window using 2023-24 only and checked it on 2025-26. It picked 120 days, which was barely better than 60 on the later years (0.31 against 0.36). I kept 60. A 250 day window was more even than 60 in every test, but I only noticed after seeing all the results, so it needs new data first.

## Choices I made

| I chose | Instead of | Why |
| --- | --- | --- |
| $\sqrt{1 + T/3}$ for the time at risk | $\sqrt{T}$ | $\sqrt{T}$ assumes the desk holds everything until the last day. It sells a bit each day. This is still slightly cautious: with daily steps it overstates the risk, by about 15% for a one day sale |
| Dollar volume tiers for spreads | The Abdi-Ranaldo estimate | It cannot see a 3 bps spread behind 100 bps daily moves |
| Selling at 10% of daily volume | Finding the best speed | My impact formula ignores speed, so it would always say to sell faster |
| One broad ETF per country, plus sector ETFs for big sectors | All 18 ETFs | 60 days of data is not enough to fit 18 hedge ratios well |
| Free daily data | Intraday data | Anyone can rerun it. The cost is that I cannot see prices within the day |

## What doesn't work yet

- The spread tiers (3, 8, 20 and 60 bps) are my assumptions. Next step: check them against live quotes.
- The model assumes the last 60 days will continue. Next step: blend in long run volatility, and test it on data I have not used yet.
- The backtest cannot tell whether the spread and impact estimates are right, because it charges and pays the same amount.
- All 62 stocks are large. Small caps, where this matters most, are not tested.
- The client always says yes. Real clients compare banks, and may know something the desk does not.
- Position sizes are converted to CAD, but US stock returns stay in USD, so currency risk is ignored. If a market is closed, that day's return counts as 0.
- Fees, borrowing costs and the cost of trading the hedge are left out.

## Run it

```bash
git clone https://github.com/hqbaoanh/program-trading-risk-bids.git
cd program-trading-risk-bids
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest                             # needs no download
python scripts/price_example.py    # price one basket
```

The first script run downloads prices from Yahoo Finance and saves them in `data/raw`. After that it reads from there.

To price your own basket, edit `baskets/example_tsx_sell.csv`. The columns are `ticker,shares,side`, and every ticker has to be in `config/universe.csv`.

To reproduce the results:

```bash
python scripts/run_backtest.py     # 500 baskets
python scripts/size_test.py        # 1, 3 and 10 day baskets
python scripts/lookback_test.py    # 60, 120 and 250 day windows
python scripts/error_bars.py       # 95% ranges and the worst 1%
python scripts/plot_premium.py     # 2,000 baskets and the chart
```

## Where things are

```
src/riskbid/data.py       download, clean and cache prices
src/riskbid/features.py   returns, volatility, volume, spread
src/riskbid/basket.py     value a basket and measure how hard it is to sell
src/riskbid/hedge.py      choose ETFs and fit the hedge
src/riskbid/cost.py       the bid formula
src/riskbid/pricer.py     every step for one basket
src/riskbid/backtest.py   random baskets, daily selling, profit and loss
src/riskbid/bootstrap.py  error bars from redrawing whole months
```