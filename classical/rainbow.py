"""Classical Monte Carlo pricer for a rainbow (max-of-n-assets) call.

Adapted from the user-supplied
`rainbow option pricing by monte carlo, av & mm , inverse cholesky .py`.
Uses numpy's Cholesky decomposition (equivalent to the hand-rolled one in
the source script) and offers the same two variance-reduction modes:
plain MC, and antithetic-variates + moment-matching (AV&MM).
"""

import numpy as np


def build_covariance(sigma_list, corr_list, T):
    n = len(sigma_list)
    cov = np.zeros((n, n))
    for i in range(n):
        cov[i, i] = sigma_list[i] ** 2 * T
    idx = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            cov[i, j] = sigma_list[i] * sigma_list[j] * corr_list[idx] * T
            cov[j, i] = cov[i, j]
            idx += 1
    return cov


def monte_carlo_rainbow(K, r, T, s0_list, q_list, sigma_list, corr_list,
                         n_sims, repetitions, use_av_mm=False, seed=None,
                         return_samples=False, weights=None):
    """`weights=None` prices the max-of-n-assets rainbow call
    (payoff = max(max(S) - K, 0)); pass a weights list to price a weighted-sum
    **basket** call instead (payoff = max(w . S - K, 0)) - the mechanism real,
    exchange-listed ETF/index options actually use."""
    rng = np.random.default_rng(seed)
    n = len(s0_list)
    s0 = np.array(s0_list)
    q = np.array(q_list)
    sig = np.array(sigma_list)
    drift = (r - q - 0.5 * sig ** 2) * T
    w = np.array(weights) if weights is not None else None

    cov = build_covariance(sigma_list, corr_list, T)
    A = np.linalg.cholesky(cov).T  # so that z @ A has covariance `cov`

    discount = np.exp(-r * T)
    rep_prices = np.empty(repetitions)
    all_S_T, all_payoff = [], []
    for rep in range(repetitions):
        z = rng.standard_normal((n_sims, n))
        if use_av_mm:
            half = n_sims // 2
            z[half:] = -z[:half]
            z = (z - z.mean(axis=0)) / z.std(axis=0)
        correlated = z @ A
        S_T = s0 * np.exp(drift + correlated)
        basket_value = (S_T * w).sum(axis=1) if w is not None else S_T.max(axis=1)
        payoff = np.maximum(basket_value - K, 0.0)
        rep_prices[rep] = discount * payoff.mean()
        if return_samples:
            all_S_T.append(S_T)
            all_payoff.append(discount * payoff)

    mean_price = rep_prices.mean()
    se = rep_prices.std(ddof=1) if repetitions > 1 else rep_prices.std()
    ci = (mean_price - 2 * se, mean_price + 2 * se)
    out = {
        "price": mean_price,
        "se": se,
        "ci": ci,
        "rep_prices": rep_prices,
        "cov": cov,
        "A": A,
        "total_paths": n_sims * repetitions,
    }
    if return_samples:
        out["S_T_samples"] = np.concatenate(all_S_T, axis=0)
        out["discounted_payoff_samples"] = np.concatenate(all_payoff, axis=0)
    return out
