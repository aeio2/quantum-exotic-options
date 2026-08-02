"""Quantum Amplitude Estimation (QAE) pricer for the floating lookback put.

Each of the n binomial steps is one qubit: an RY rotation prepares
P(|0>) = p (up-move probability), P(|1>) = 1-p (down-move), independently
per qubit. Because the steps are i.i.d. under the risk-neutral measure,
the resulting n-qubit product state exactly reproduces the probability of
every ordered up/down path of the CRR binomial model - not an approximation,
the same discrete model the classical tree and classical Monte Carlo use.

For every one of the 2^n basis states (= one full price path) we compute the
lookback payoff classically, then encode it as an ancilla-qubit rotation
(see `quantum.common`). QAE then estimates the discounted expected payoff.
This single-shot circuit only works for the *European* payoff: QAE estimates
a static expectation, with no notion of an early-exercise decision.

--------------------------------------------------------------------------
American (QAE-assisted backward induction)
--------------------------------------------------------------------------
An American option needs an optimal-stopping decision at every node of the
tree, which is an inherently sequential dynamic program - no single QAE
circuit can encode "decide whether to exercise, given a decision already
made one step in the future". `price_quantum_lookback_american` instead runs
the same node-by-node backward induction as the classical CRR tree, but at
*every node* replaces the classical arithmetic average
`hold = discount * (p * V_up + (1-p) * V_down)` with a QAE estimate of that
same two-outcome expectation (`quantum.common.two_point_amplitude_estimation`)
- a real, if tiny (1 register qubit + 1 ancilla), quantum computation at each
step of the recursion.

This is an honest but limited way to bring quantum computing into American
pricing: it does not reproduce the quadratic *overall* speedup of a real
quantum optimal-stopping algorithm (Doriguello et al. 2022), because it
fires one independent QAE call per node rather than one algorithm shared
across all nodes - the oracle-call count below multiplies with the number of
tree nodes rather than amortising. See the Limitations page for what a
genuine quantum speedup for American options would require.
"""

import numpy as np

from classical.lookback import build_tree, crr_params
from quantum.common import (
    payoff_encoding_circuit,
    run_amplitude_estimation,
    price_from_amplitude,
    two_point_amplitude_estimation,
)

MAX_STEPS = 8  # 2^8 = 256 basis states / mcry gates - keeps the live demo responsive
MAX_STEPS_AMERICAN = 7  # bounds the number of (node, smax) QAE calls in the backward induction


def price_quantum_lookback(S0, r, q, sigma, T, Smax0, n_steps,
                            epsilon_target=0.02, alpha=0.05, shots=128):
    if n_steps > MAX_STEPS:
        raise ValueError(f"n_steps must be <= {MAX_STEPS} for the live quantum demo "
                          f"(circuit needs one mcry gate per one of 2^n_steps paths).")

    dt, u, d, p = crr_params(sigma, r, q, T, n_steps)
    n_paths = 2 ** n_steps

    register_probs = np.empty(n_paths)
    payoffs = np.empty(n_paths)
    for x in range(n_paths):
        S = S0
        running_max = Smax0
        n_up = 0
        for i in range(n_steps):
            bit = (x >> i) & 1
            S = S * (d if bit else u)
            n_up += 0 if bit else 1
            running_max = max(running_max, S)
        n_down = n_steps - n_up
        register_probs[x] = (p ** n_up) * ((1 - p) ** n_down)
        payoffs[x] = max(running_max - S, 0.0)

    payoff_max = payoffs.max()
    payoff_scaled = payoffs / payoff_max if payoff_max > 0 else payoffs

    qc, k = payoff_encoding_circuit(register_probs, payoff_scaled)
    result = run_amplitude_estimation(qc, k, epsilon_target=epsilon_target, alpha=alpha, shots=shots)

    discount = np.exp(-r * T)
    out = price_from_amplitude(result, payoff_max, discount)
    out["num_qubits"] = k + 1
    out["n_paths"] = n_paths
    out["circuit"] = qc
    out["classical_expectation_check"] = discount * np.sum(register_probs * payoffs)
    return out


def price_quantum_lookback_american(S0, r, q, sigma, T, Smax0, n_steps,
                                     epsilon_target=0.05, alpha=0.05, shots=64):
    """QAE-assisted backward induction for the American lookback put (see
    module docstring). Every node's continuation value is estimated by a
    1-qubit QAE circuit instead of computed by plain arithmetic."""
    if n_steps > MAX_STEPS_AMERICAN:
        raise ValueError(f"n_steps must be <= {MAX_STEPS_AMERICAN} for the live QAE-assisted "
                          f"backward induction (one QAE call per tree node).")

    stock, smax_tree, dt, u, d, p = build_tree(S0, r, q, sigma, T, Smax0, n_steps)

    opt = [[{} for _ in range(n_steps + 1)] for _ in range(n_steps + 1)]
    for j in range(n_steps + 1):
        S_T = stock[j, n_steps]
        for smax in smax_tree[j][n_steps]:
            opt[j][n_steps][smax] = round(max(smax - S_T, 0.0), 6)

    discount_step = np.exp(-r * dt)
    total_oracle_queries = 0
    n_qae_calls = 0
    n_trivial = 0

    for k in range(n_steps - 1, -1, -1):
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

                expectation, oracle_q = two_point_amplitude_estimation(
                    p, V_up, V_down, epsilon_target=epsilon_target, alpha=alpha, shots=shots)
                if oracle_q == 0:
                    n_trivial += 1
                else:
                    n_qae_calls += 1
                    total_oracle_queries += oracle_q
                continuation = discount_step * expectation

                exercise = max(smax - S_cur, 0.0)
                opt[j][k][smax] = max(continuation, exercise)

    price = opt[0][0][round(Smax0, 6)]
    n_nodes = sum(len(smax_tree[j][k]) for k in range(n_steps) for j in range(k + 1))
    return {
        "price": price,
        "n_qae_calls": n_qae_calls,
        "n_trivial_skipped": n_trivial,
        "n_nodes": n_nodes,
        "oracle_queries": total_oracle_queries,
        "epsilon_target": epsilon_target,
    }
