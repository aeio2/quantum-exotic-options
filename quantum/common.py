"""Shared building blocks for the quantum amplitude-estimation (QAE) pricers.

Both exotic payoffs are reduced to the same primitive:

    price = discount * E[payoff]  =  discount * payoff_max * a

where `a = P(ancilla = 1)` is a probability encoded into a single ancilla
qubit by a "uniformly controlled rotation": for every basis state |x> of a
register that represents a discretised path / joint asset outcome, we rotate
the ancilla by theta_x = 2*arcsin(sqrt(payoff(x) / payoff_max)), controlled
on the register being exactly |x>. Amplitude Estimation then estimates `a`
with error O(1/M) in the number of oracle calls M, versus O(1/sqrt(M)) for
classical Monte Carlo sampling of the same expectation.

This is an *exact* discretisation of the payoff (no linear-ramp
approximation), at the cost of O(2^k) gates for a k-qubit register -
appropriate for the small, illustrative qubit counts used in this app.
"""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation
from qiskit.primitives import Sampler
from qiskit_algorithms import EstimationProblem, IterativeAmplitudeEstimation


def payoff_encoding_circuit(register_probs, payoff_scaled):
    """Build the full (register + 1 ancilla) circuit: state prep of
    `register_probs` (length 2^k, sums to 1) followed by the payoff
    rotation encoding `payoff_scaled` (length 2^k, values in [0, 1])."""
    k = int(np.log2(len(register_probs)))
    amplitudes = np.sqrt(np.clip(register_probs, 0, None))
    amplitudes = amplitudes / np.linalg.norm(amplitudes)
    state_prep = StatePreparation(amplitudes)

    qc = QuantumCircuit(k + 1)
    qc.append(state_prep, range(k))

    ancilla = k
    for x in range(2 ** k):
        p = payoff_scaled[x]
        if p <= 1e-12:
            continue
        theta = 2 * np.arcsin(np.sqrt(min(p, 1.0)))
        bits = [(x >> i) & 1 for i in range(k)]
        flips = [i for i, b in enumerate(bits) if b == 0]
        for i in flips:
            qc.x(i)
        qc.mcry(theta, list(range(k)), ancilla)
        for i in flips:
            qc.x(i)
    return qc, k


def run_amplitude_estimation(qc, register_qubits, epsilon_target=0.02, alpha=0.05, shots=128):
    """Run Iterative QAE on `qc`, estimating P(ancilla = 1)."""
    problem = EstimationProblem(state_preparation=qc, objective_qubits=[register_qubits])
    sampler = Sampler(options={"shots": shots})
    ae = IterativeAmplitudeEstimation(epsilon_target=epsilon_target, alpha=alpha, sampler=sampler)
    result = ae.estimate(problem)
    # IterativeAmplitudeEstimationResult does not always populate epsilon_target/shots
    # on the result object itself, so carry the requested values through explicitly.
    result.epsilon_target = epsilon_target
    result.shots = shots
    return result


def two_point_amplitude_estimation(p_up, v_up, v_down, epsilon_target=0.05, alpha=0.05, shots=64):
    """Estimate E[V] = p_up * v_up + (1 - p_up) * v_down with a single-qubit
    QAE circuit (a 1-qubit "up/down" register + 1 ancilla). This is the
    building block used to turn one node of a binomial backward induction
    into a genuine quantum computation: the classical arithmetic average
    `p*V_up + (1-p)*V_down` is replaced by an amplitude-estimated one.
    Returns (expectation, oracle_queries)."""
    if v_up <= 1e-12 and v_down <= 1e-12:
        return 0.0, 0
    payoff_max = max(v_up, v_down)
    register_probs = np.array([p_up, 1 - p_up])
    payoff_scaled = np.array([v_up, v_down]) / payoff_max
    qc, k = payoff_encoding_circuit(register_probs, payoff_scaled)
    result = run_amplitude_estimation(qc, k, epsilon_target=epsilon_target, alpha=alpha, shots=shots)
    expectation = result.estimation * payoff_max
    return expectation, result.num_oracle_queries


def price_from_amplitude(result, payoff_max, discount):
    a = result.estimation
    ci_lo, ci_hi = result.confidence_interval
    price = discount * payoff_max * a
    ci = (discount * payoff_max * ci_lo, discount * payoff_max * ci_hi)
    return {
        "price": price,
        "ci": ci,
        "amplitude": a,
        "oracle_queries": result.num_oracle_queries,
        "epsilon_target": result.epsilon_target,
        "shots": result.shots,
    }
