"""Fetch real market-implied volatility from real, listed vanilla option
chains (via yfinance).

Neither the lookback nor the rainbow/basket option in this app trades with
public quotes (see the mechanism sections on the two "market-calibrated"
tabs) - so there is no real *price* to validate against. What IS real and
freely accessible is the implied volatility embedded in real, exchange-listed
vanilla option prices on the same underlyings. Using that (instead of
historical realised volatility, as the plain Market Data Backtest tab does)
is a genuine step up in how much real market information feeds the model.
"""

import datetime

import numpy as np
import yfinance as yf


def fetch_atm_implied_vol(ticker, target_days=30):
    """Real ATM implied volatility (annualised, decimal) from the real listed
    option chain whose expiration is closest to `target_days` from today.
    Averages the call and put IV at the strike closest to the current spot."""
    t = yf.Ticker(ticker)
    hist = t.history(period="5d")
    if hist.empty:
        raise ValueError(f"No price history found for ticker '{ticker}'.")
    spot = float(hist["Close"].iloc[-1])

    expirations = t.options
    if not expirations:
        raise ValueError(f"No listed options found for ticker '{ticker}'.")

    today = datetime.date.today()
    best_exp, best_diff = None, None
    for exp in expirations:
        exp_date = datetime.date.fromisoformat(exp)
        diff = abs((exp_date - today).days - target_days)
        if best_diff is None or diff < best_diff:
            best_exp, best_diff = exp, diff

    chain = t.option_chain(best_exp)
    calls, puts = chain.calls, chain.puts
    if calls.empty or puts.empty:
        raise ValueError(f"Empty option chain for '{ticker}' at expiry {best_exp}.")

    call_idx = (calls["strike"] - spot).abs().idxmin()
    put_idx = (puts["strike"] - spot).abs().idxmin()
    call_iv = float(calls.loc[call_idx, "impliedVolatility"])
    put_iv = float(puts.loc[put_idx, "impliedVolatility"])
    iv = float(np.mean([call_iv, put_iv]))

    exp_date = datetime.date.fromisoformat(best_exp)
    return {
        "iv": iv,
        "spot": spot,
        "expiration": best_exp,
        "actual_days_to_expiry": (exp_date - today).days,
        "call_iv": call_iv,
        "put_iv": put_iv,
        "call_strike": float(calls.loc[call_idx, "strike"]),
        "put_strike": float(puts.loc[put_idx, "strike"]),
    }
