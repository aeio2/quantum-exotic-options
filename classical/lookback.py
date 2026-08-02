"""Classical pricers for the floating-strike lookback option.

Adapted from the user-supplied `lookback options .py` script:
- `binomial_price`: Cox-Ross-Rubinstein binomial tree with explicit
  running-maximum tracking per node (European / American).
- `monte_carlo_price`: risk-neutral Monte Carlo simulation of the
  running maximum, repeated to build a sampling distribution / CI.
- `closed_form_price`: the actual, model-independent ground truth —
  Goldman/Sosin/Gatto's (1979) closed-form price for a *continuously*
  monitored floating-strike lookback put under Black-Scholes, as given in
  Haug, "The Complete Guide to Option Pricing Formulas" (1997), and
  implemented identically in the peer-reviewed R package `fExoticOptions`
  (`FloatingStrikeLookbackOption`, TypeFlag="p"). Neither the binomial tree
  nor the Monte Carlo pricer above are this ground truth: both only monitor
  the running maximum at `n` discrete steps, and a discretely-monitored
  lookback is provably cheaper than the continuously-monitored one (fewer
  monitoring points can only miss, never exceed, the true running max) -
  the gap shrinks slowly, like `O(1/sqrt(n))`, as `n` grows.
"""

import numpy as np
from scipy.stats import norm


def crr_params(sigma, r, q, T, n):
    dt = T / n
    u = np.exp(sigma * np.sqrt(dt))
    d = np.exp(-sigma * np.sqrt(dt))
    p = (np.exp((r - q) * dt) - d) / (u - d)
    return dt, u, d, p


def closed_form_price(S0, r, q, sigma, T, Smax0):
    """Goldman-Sosin-Gatto / Haug (1997) closed-form price for the
    continuously-monitored floating-strike lookback put."""
    b = r - q
    if abs(b) < 1e-8:
        b = 1e-8  # avoid division by zero at the r == q edge case
    m = Smax0
    N = norm.cdf
    a1 = (np.log(S0 / m) + (b + sigma ** 2 / 2) * T) / (sigma * np.sqrt(T))
    a2 = a1 - sigma * np.sqrt(T)
    return (
        m * np.exp(-r * T) * N(-a2)
        - S0 * np.exp((b - r) * T) * N(-a1)
        + np.exp(-r * T) * (sigma ** 2 / (2 * b)) * S0
        * (-(S0 / m) ** (-2 * b / sigma ** 2) * N(a1 - 2 * b / sigma * np.sqrt(T))
           + np.exp(b * T) * N(a1))
    )


def build_tree(S0, r, q, sigma, T, Smax0, n):
    """CRR stock-price tree plus, per node, the set of running maxima
    reachable at that node (the max depends on the specific path taken to
    reach it, not just the node's price, so each node can carry several
    distinct smax values). Shared by the classical and QAE-assisted
    American backward induction."""
    dt, u, d, p = crr_params(sigma, r, q, T, n)

    stock = np.zeros((n + 1, n + 1))
    stock[0, 0] = S0
    for k in range(1, n + 1):
        for j in range(k + 1):
            stock[j, k] = S0 * (u ** (k - j)) * (d ** j)

    smax_tree = [[list() for _ in range(n + 1)] for _ in range(n + 1)]
    smax_tree[0][0].append(round(Smax0, 6))
    for k in range(n):
        for j in range(k + 1):
            S_up = round(stock[j, k + 1], 6)
            S_down = round(stock[j + 1, k + 1], 6)
            for smax in smax_tree[j][k]:
                ss_up = round(max(smax, S_up), 6)
                ss_down = round(max(smax, S_down), 6)
                if ss_up not in smax_tree[j][k + 1]:
                    smax_tree[j][k + 1].append(ss_up)
                if ss_down not in smax_tree[j + 1][k + 1]:
                    smax_tree[j + 1][k + 1].append(ss_down)
    return stock, smax_tree, dt, u, d, p


def binomial_price(S0, r, q, sigma, T, Smax0, n, is_american):
    """Brute-force CRR tree that tracks the set of possible running maxima
    at every node (same algorithm as the source script, O(n^3)-ish)."""
    stock, smax_tree, dt, u, d, p = build_tree(S0, r, q, sigma, T, Smax0, n)

    opt = [[{} for _ in range(n + 1)] for _ in range(n + 1)]
    for j in range(n + 1):
        S_T = stock[j, n]
        for smax in smax_tree[j][n]:
            opt[j][n][smax] = round(max(smax - S_T, 0), 6)

    discount = np.exp(-r * dt)
    for k in range(n - 1, -1, -1):
        for j in range(k + 1):
            S_cur = stock[j, k]
            S_up = stock[j, k + 1]
            S_down = stock[j + 1, k + 1]
            for smax in smax_tree[j][k]:
                smax_up = max(smax, S_up)
                smax_down = max(smax, S_down)
                key_up = min(opt[j][k + 1].keys(), key=lambda x: abs(x - smax_up))
                key_down = min(opt[j + 1][k + 1].keys(), key=lambda x: abs(x - smax_down))
                V_up = opt[j][k + 1][key_up]
                V_down = opt[j + 1][k + 1][key_down]
                hold = discount * (p * V_up + (1 - p) * V_down)
                if is_american:
                    exercise = max(smax - S_cur, 0)
                    opt[j][k][smax] = max(hold, exercise)
                else:
                    opt[j][k][smax] = hold
    return opt[0][0][round(Smax0, 6)]


def binomial_monte_carlo_price(S0, r, q, sigma, T, Smax0, n_steps, n_sims, repetitions, seed=None):
    """Monte Carlo sampling of paths from the *same* CRR binomial lattice the
    quantum circuit (`quantum.lookback.price_quantum_lookback`) represents
    exactly - i.e. Bernoulli(p) up/down draws with the tree's own u, d, p,
    not a separately-discretised continuous GBM path (see `monte_carlo_price`
    for that). Used to give classical MC and quantum QAE a genuinely shared
    target (the exact `n`-step binomial expectation) for a fair
    compute-cost-vs-error comparison."""
    rng = np.random.default_rng(seed)
    dt, u, d, p = crr_params(sigma, r, q, T, n_steps)
    discount = np.exp(-r * T)

    rep_prices = np.empty(repetitions)
    for rep in range(repetitions):
        ups = rng.random((n_sims, n_steps)) < p
        S_path = S0 * np.cumprod(np.where(ups, u, d), axis=1)
        running_max = np.maximum(Smax0, S_path.max(axis=1))
        S_T = S_path[:, -1]
        payoff = np.maximum(running_max - S_T, 0.0)
        rep_prices[rep] = discount * payoff.mean()

    mean_price = rep_prices.mean()
    se = rep_prices.std(ddof=1) if repetitions > 1 else rep_prices.std()
    return {"price": mean_price, "se": se, "rep_prices": rep_prices, "total_paths": n_sims * repetitions}


def monte_carlo_price(S0, r, q, sigma, T, Smax0, n_steps, n_sims, repetitions, seed=None):
    """Vectorized risk-neutral MC for the floating lookback put, repeated
    `repetitions` times to build a sampling distribution (-> SE, 95% CI)."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    drift = (r - q - 0.5 * sigma ** 2) * dt
    vol = sigma * np.sqrt(dt)
    discount = np.exp(-r * T)

    rep_prices = np.empty(repetitions)
    for rep in range(repetitions):
        z = rng.standard_normal((n_sims, n_steps))
        log_incr = drift + vol * z
        log_path = np.cumsum(log_incr, axis=1)
        S_path = S0 * np.exp(log_path)
        running_max = np.maximum(Smax0, np.max(S_path, axis=1))
        S_T = S_path[:, -1]
        payoff = np.maximum(running_max - S_T, 0.0)
        rep_prices[rep] = discount * payoff.mean()

    mean_price = rep_prices.mean()
    se = rep_prices.std(ddof=1) if repetitions > 1 else rep_prices.std()
    ci = (mean_price - 2 * se, mean_price + 2 * se)
    return {
        "price": mean_price,
        "se": se,
        "ci": ci,
        "rep_prices": rep_prices,
        "total_paths": n_sims * repetitions,
    }
