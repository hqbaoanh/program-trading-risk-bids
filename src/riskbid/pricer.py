import pandas as pd

from riskbid.basket import add_liquidity, basket_summary, enrich_basket
from riskbid.cost import risk_bid
from riskbid.hedge import (
    basket_returns,
    fit_hedge,
    return_matrix,
    select_hedge_etfs,
    hedge_notionals
)



def price_basket(
    basket: pd.DataFrame,
    features: pd.DataFrame,
    universe: pd.DataFrame,
    fx: pd.Series,
    trade_date: str,
    participation: float = 0.10,
    lookback: int = 60,
    impact_coef: float = 1.0,
    risk_aversion: float = 1.0,
    window: int = 20,
) -> dict:
    """Price a client basket end to end, using only data before trade_date.

    Returns a dict with:
    - summary: basket_summary output
    - hedge: fit_hedge output plus "notionals" (CAD per ETF, negative = short)
    - bid: risk_bid output
    """

    
    enriched = enrich_basket(basket, features, universe, fx, trade_date, window)

    liq = add_liquidity(enriched, participation)

    summary = basket_summary(liq, window)

    etfs = select_hedge_etfs(liq, universe)

    basket_ret = basket_returns(liq, features, trade_date, lookback)
    etf_rets = return_matrix(features, etfs, trade_date, lookback)

    hedge = fit_hedge(basket_ret, etf_rets)
    ratios = hedge["ratios"]
    resid_vol = hedge["resid_vol"]
    gross_cad = summary["gross_cad"]
    hedge["notionals"] = hedge_notionals(ratios, gross_cad)

    bid = risk_bid(liq, resid_vol, impact_coef, risk_aversion, window)


    return {
        "summary": summary, 
        "hedge": hedge, 
        "bid": bid
    }

    

    

