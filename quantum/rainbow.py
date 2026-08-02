"""Quantum Amplitude Estimation (QAE) pricer for an n-asset rainbow call,
max(S1_T, ..., Sn_T) - K.

The correlated terminal log-prices are jointly normal (the same model the
classical Cholesky Monte Carlo simulates from). Each asset's log-price is
discretised into 2^q grid points; the joint probability of every grid cell
is estimated from a large classical Cholesky-correlated sample (same
correlation machinery as `classical.rainbow`, just used here to build a
distribution table instead of to average a payoff directly), then loaded
*exactly* into a quantum register via `StatePreparation` - this is the
quantum analogue of the classical Cholesky step: both are ways of encoding
the same covariance matrix into a sampling / amplitude distribution.

Because the payoff-encoding step needs one gate per grid cell
(`O(2^(q1+...+qn))`), this only stays tractable for a handful of assets at
low per-asset resolution - see the qubit cap below and the Limitations page.
"""

import numpy as np

from classical.rainbow import build_covariance
from quantum.common import payoff_encoding_circuit, run_amplitude_estimation, price_from_amplitude

MAX_TOTAL_QUBITS = 8  # sum of qubits across all assets - keeps IQAE on the state-vector
                       # simulator responsive live (k=8 register already takes ~10s+)


def _discretize_asset(mu_i, var_i, num_qubits, n_std=3.0):
    std = np.sqrt(var_i)
    low, high = mu_i - n_std * std, mu_i + n_std * std
    centers = np.linspace(low, high, 2 ** num_qubits)
    edges = np.concatenate([[-np.inf], (centers[:-1] + centers[1:]) / 2, [np.inf]])
    return centers, edges


def _joint_probabilities_by_sampling(mu, cov, edges, n_samples, seed):
    """Estimate the discretised joint probability table by drawing a large
    Cholesky-correlated sample (exactly the classical rainbow MC's sampling
    step) and binning it onto the per-asset grids."""
    rng = np.random.default_rng(seed)
    n_assets = len(mu)
    A = np.linalg.cholesky(cov).T
    z = rng.standard_normal((n_samples, n_assets))
    log_S = mu + z @ A

    shape = tuple(len(e) - 1 for e in edges)
    bin_idx = np.empty((n_samples, n_assets), dtype=int)
    for i in range(n_assets):
        idx = np.searchsorted(edges[i], log_S[:, i], side="right") - 1
        bin_idx[:, i] = np.clip(idx, 0, shape[i] - 1)

    counts = np.zeros(shape)
    np.add.at(counts, tuple(bin_idx[:, i] for i in range(n_assets)), 1)
    probs = counts / n_samples
    return probs


def price_quantum_rainbow(K, r, T, s0_list, q_list, sigma_list, corr_list, qubits_per_asset,
                           epsilon_target=0.02, alpha=0.05, shots=128,
                           dist_samples=300_000, seed=None, weights=None):
    """`weights=None` prices the max-of-n-assets rainbow call; pass a weights
    list to price a weighted-sum basket call instead (see
    `classical.rainbow.monte_carlo_rainbow` for the matching classical version)."""
    n_assets = len(s0_list)
    if isinstance(qubits_per_asset, int):
        qubits_per_asset = [qubits_per_asset] * n_assets
    total_qubits = sum(qubits_per_asset)
    if total_qubits > MAX_TOTAL_QUBITS:
        raise ValueError(f"Total grid qubits (sum over assets) must be <= {MAX_TOTAL_QUBITS} "
                          f"for the live quantum demo; got {total_qubits}.")

    S0 = np.array(s0_list, dtype=float)
    q = np.array(q_list, dtype=float)
    sig = np.array(sigma_list, dtype=float)
    mu = np.log(S0) + (r - q - 0.5 * sig ** 2) * T
    cov = build_covariance(sigma_list, corr_list, T)

    grids, edges = [], []
    for i in range(n_assets):
        centers, e = _discretize_asset(mu[i], cov[i, i], qubits_per_asset[i])
        grids.append(np.exp(centers))
        edges.append(e)

    joint_probs = _joint_probabilities_by_sampling(mu, cov, edges, dist_samples, seed)

    shape = tuple(2 ** qi for qi in qubits_per_asset)
    offsets = np.cumsum([0] + list(qubits_per_asset[:-1]))
    n_states = 2 ** total_qubits
    register_probs = np.zeros(n_states)
    payoffs = np.zeros(n_states)
    for idx in np.ndindex(*shape):
        x = 0
        for i, ix in enumerate(idx):
            x |= ix << offsets[i]
        register_probs[x] = joint_probs[idx]
        prices_at_idx = [grids[i][idx[i]] for i in range(n_assets)]
        basket_value = sum(w * p for w, p in zip(weights, prices_at_idx)) if weights is not None else max(prices_at_idx)
        payoffs[x] = max(basket_value - K, 0.0)

    payoff_max = payoffs.max()
    payoff_scaled = payoffs / payoff_max if payoff_max > 0 else payoffs

    qc, k = payoff_encoding_circuit(register_probs, payoff_scaled)
    result = run_amplitude_estimation(qc, k, epsilon_target=epsilon_target, alpha=alpha, shots=shots)

    discount = np.exp(-r * T)
    out = price_from_amplitude(result, payoff_max, discount)
    out["num_qubits"] = k + 1
    out["n_states"] = n_states
    out["n_assets"] = n_assets
    out["circuit"] = qc
    out["classical_expectation_check"] = discount * np.sum(register_probs * payoffs)
    out["grid"] = {
        "centers": grids, "probs": joint_probs, "qubits_per_asset": qubits_per_asset,
        "register_probs": register_probs, "payoffs": payoffs,
    }
    return out
