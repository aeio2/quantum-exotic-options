"""Backtest classical and quantum lookback pricers against real market data.

This is NOT a "ground truth" comparison in the same sense as
`classical.lookback.closed_form_price` (which is the true price of the exact
model both pricers already implement). A lookback option's *price* is an
expectation over many possible future paths; a real historical price window
gives only ONE realised path. So "error" here means
`model_price - discounted_realised_payoff` - how far the model's price ended
up from what actually happened in that one historical window, which is
dominated by market randomness as much as by any model shortcoming. It is a
real, honest comparison against real data, just a different (weaker) claim
than a pricing-error benchmark.
"""

import numpy as np
import pandas as pd
import yfinance as yf

from classical.lookback import binomial_price
from quantum.lookback import price_quantum_lookback, MAX_STEPS as LOOKBACK_MAX_STEPS

TRADING_DAYS_PER_YEAR = 252


def fetch_close_series(ticker, period="2y"):
    data = yf.download(ticker, period=period, progress=False, auto_adjust=True)
    if data.empty:
        raise ValueError(f"No data returned for ticker '{ticker}'.")
    close = data["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    return close.dropna()


def fetch_risk_free_rate_pct(default=4.0):
    try:
        data = yf.download("^IRX", period="5d", progress=False, auto_adjust=True)
        close = data["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        return float(close.dropna().iloc[-1])
    except Exception:
        return default


def run_backtest(ticker, window_days, n_windows, trailing_vol_days, r, q,
                  n_tree, n_quantum, epsilon_target=0.03, alpha=0.05, shots=64,
                  period="2y", sigma_override=None):
    """`sigma_override`, if given, uses that one (e.g. real market-implied)
    volatility for every window instead of a trailing-historical estimate -
    see the Lookback-Style Market-Calibrated tab."""
    close = fetch_close_series(ticker, period=period)
    prices = close.to_numpy(dtype=float)
    dates = close.index.to_pydatetime()

    needed = trailing_vol_days + n_windows * window_days + 1
    if len(prices) < needed:
        max_windows = max(1, (len(prices) - trailing_vol_days - 1) // window_days)
        raise ValueError(
            f"Only {len(prices)} trading days of data available for '{ticker}', need "
            f"~{needed} for {n_windows} windows of {window_days} days plus a "
            f"{trailing_vol_days}-day trailing volatility lookback. Try at most "
            f"~{max_windows} windows, a shorter window, or a longer fetch period."
        )

    log_returns = np.diff(np.log(prices))

    rows = []
    start_idx = len(prices) - 1 - n_windows * window_days
    for w in range(n_windows):
        i0 = start_idx + w * window_days
        i1 = i0 + window_days

        if sigma_override is not None:
            sigma = sigma_override
        else:
            vol_slice = log_returns[max(0, i0 - trailing_vol_days):i0]
            sigma = vol_slice.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)

        S0 = prices[i0]
        Smax0 = S0
        window_path = prices[i0:i1 + 1]
        realized_max = max(Smax0, window_path.max())
        S_T = prices[i1]
        T = window_days / TRADING_DAYS_PER_YEAR

        classical_price = binomial_price(S0, r, q, sigma, T, Smax0, n_tree, is_american=False)
        try:
            qres = price_quantum_lookback(S0, r, q, sigma, T, Smax0, n_quantum,
                                           epsilon_target=epsilon_target, alpha=alpha, shots=shots)
            quantum_price = qres["price"]
        except Exception:
            quantum_price = np.nan

        realized_payoff = max(realized_max - S_T, 0.0)
        discounted_realized = np.exp(-r * T) * realized_payoff

        rows.append({
            "window_start_date": dates[i0],
            "window_end_date": dates[i1],
            "S0": S0,
            "sigma": sigma,
            "S_T": S_T,
            "realized_max": realized_max,
            "discounted_realized_payoff": discounted_realized,
            "classical_price": classical_price,
            "quantum_price": quantum_price,
            "error_classical": classical_price - discounted_realized,
            "error_quantum": quantum_price - discounted_realized,
        })

    return pd.DataFrame(rows)


def run_basket_backtest(ticker1, ticker2, window_days, n_windows, r, q1, q2,
                         sigma1, sigma2, weights, qubits_per_asset, corr_trailing_days=60,
                         epsilon_target=0.03, alpha=0.05, shots=64, period="2y"):
    """Backtest a 2-ETF weighted-sum basket call: real prices for both legs,
    real market-implied sigma1/sigma2 (passed in, fetched by the caller from
    real option chains), and a real *historical* pairwise correlation
    estimated only from data before each window (no forward-looking
    correlation quote exists in free data, so this is the honest substitute).
    The strike is set at-the-money on the basket value at each window's start."""
    from classical.rainbow import monte_carlo_rainbow
    from quantum.rainbow import price_quantum_rainbow

    close1 = fetch_close_series(ticker1, period=period)
    close2 = fetch_close_series(ticker2, period=period)
    common_dates = close1.index.intersection(close2.index)
    close1, close2 = close1.loc[common_dates], close2.loc[common_dates]
    prices1, prices2 = close1.to_numpy(dtype=float), close2.to_numpy(dtype=float)
    dates = close1.index.to_pydatetime()

    needed = corr_trailing_days + n_windows * window_days + 1
    if len(prices1) < needed:
        max_windows = max(1, (len(prices1) - corr_trailing_days - 1) // window_days)
        raise ValueError(
            f"Only {len(prices1)} overlapping trading days for '{ticker1}'/'{ticker2}', need "
            f"~{needed}. Try at most ~{max_windows} windows, a shorter window, or a longer fetch period."
        )

    ret1 = np.diff(np.log(prices1))
    ret2 = np.diff(np.log(prices2))

    rows = []
    start_idx = len(prices1) - 1 - n_windows * window_days
    T = window_days / TRADING_DAYS_PER_YEAR
    w0, w1 = weights
    for w in range(n_windows):
        i0 = start_idx + w * window_days
        i1 = i0 + window_days

        trail = slice(max(0, i0 - corr_trailing_days), i0)
        raw_corr = float(np.corrcoef(ret1[trail], ret2[trail])[0, 1])
        # Clip away from +/-1: real trailing-window correlation can land exactly
        # there (or a hair outside, from floating point) in degenerate windows,
        # which makes the covariance matrix singular and Cholesky raise - clip
        # instead of letting one bad window kill the whole backtest.
        corr = float(np.clip(raw_corr, -0.999, 0.999))

        S1_0, S2_0 = prices1[i0], prices2[i0]
        S1_T, S2_T = prices1[i1], prices2[i1]
        K = w0 * S1_0 + w1 * S2_0  # at-the-money basket strike

        s0_list, q_list, sig_list = [S1_0, S2_0], [q1, q2], [sigma1, sigma2]
        try:
            mc = monte_carlo_rainbow(K, r, T, s0_list, q_list, sig_list, [corr],
                                      4000, 5, use_av_mm=True, weights=list(weights))
            classical_price = mc["price"]
        except Exception:
            classical_price = np.nan
        try:
            qres = price_quantum_rainbow(K, r, T, s0_list, q_list, sig_list, [corr],
                                          qubits_per_asset, epsilon_target=epsilon_target,
                                          alpha=alpha, shots=shots, weights=list(weights))
            quantum_price = qres["price"]
        except Exception:
            quantum_price = np.nan

        realized_basket_T = w0 * S1_T + w1 * S2_T
        realized_payoff = max(realized_basket_T - K, 0.0)
        discounted_realized = np.exp(-r * T) * realized_payoff

        rows.append({
            "window_start_date": dates[i0],
            "window_end_date": dates[i1],
            "S1_0": S1_0, "S2_0": S2_0, "S1_T": S1_T, "S2_T": S2_T,
            "K": K, "correlation": corr,
            "realized_basket_T": realized_basket_T,
            "discounted_realized_payoff": discounted_realized,
            "classical_price": classical_price,
            "quantum_price": quantum_price,
            "error_classical": classical_price - discounted_realized,
            "error_quantum": quantum_price - discounted_realized,
        })

    return pd.DataFrame(rows)
