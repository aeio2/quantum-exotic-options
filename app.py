import warnings
warnings.filterwarnings("ignore")

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from classical.lookback import binomial_price as classical_binomial_lookback
from classical.lookback import monte_carlo_price as classical_mc_lookback
from classical.lookback import binomial_monte_carlo_price as classical_binomial_mc_lookback
from classical.lookback import closed_form_price as closed_form_lookback
from classical.rainbow import monte_carlo_rainbow as classical_mc_rainbow
from quantum.lookback import (
    price_quantum_lookback,
    price_quantum_lookback_american,
    MAX_STEPS as LOOKBACK_MAX_STEPS,
    MAX_STEPS_AMERICAN as LOOKBACK_MAX_STEPS_AMERICAN,
)
from quantum.rainbow import price_quantum_rainbow, MAX_TOTAL_QUBITS as RAINBOW_MAX_QUBITS
from market.backtest import run_backtest, run_basket_backtest, fetch_risk_free_rate_pct
from market.implied_vol import fetch_atm_implied_vol

BLUE = "#2a78d6"     # classical series
ORANGE = "#eb6834"   # quantum series
MUTED = "#898781"
GRID = "#e1e0d9"

st.set_page_config(page_title="Quantum Computing for Exotic Options", layout="wide")

st.markdown(
    """
    <style>
    .stTabs [data-baseweb="tab-list"] { gap: 4px; }
    .metric-note { color: #898781; font-size: 0.85rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def comparison_bar_chart(labels, prices, errors, title):
    colors = [BLUE if i == 0 else ORANGE for i in range(len(labels))]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=labels, y=prices,
        error_y=dict(type="data", array=errors, visible=True, color=MUTED),
        marker_color=colors,
        text=[f"{p:.4f}" for p in prices],
        textposition="outside",
    ))
    fig.update_layout(
        title=title,
        yaxis_title="Option price",
        showlegend=False,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(gridcolor=GRID, zerolinecolor=GRID),
        margin=dict(t=50, b=10),
        height=420,
    )
    return fig


def references_block(entries):
    for e in entries:
        st.markdown(f"- **{e['authors']} ({e['year']}).** *{e['title']}*. {e['venue']}. "
                     f"[arXiv:{e['arxiv']}](https://arxiv.org/abs/{e['arxiv']})")


def density_overlay_chart(classical_samples, quantum_values, quantum_probs, title, xaxis_title, n_bins=40):
    """Overlay a classical MC sample histogram (probability density) against a
    quantum discrete grid's probability mass, rescaled to density on the same
    bins, so the two are directly visually comparable on one axis."""
    lo = min(classical_samples.min(), quantum_values.min())
    hi = max(classical_samples.max(), quantum_values.max())
    if hi <= lo:
        hi = lo + 1.0
    edges = np.linspace(lo, hi, n_bins + 1)
    widths = np.diff(edges)
    centers = (edges[:-1] + edges[1:]) / 2

    classical_density, _ = np.histogram(classical_samples, bins=edges, density=True)
    quantum_mass, _ = np.histogram(quantum_values, bins=edges, weights=quantum_probs)
    quantum_density = quantum_mass / widths

    fig = go.Figure()
    fig.add_trace(go.Bar(x=centers, y=classical_density, width=widths * 0.95,
                          name="Classical MC (density)", marker_color=BLUE, opacity=0.55))
    fig.add_trace(go.Bar(x=centers, y=quantum_density, width=widths * 0.55,
                          name="Quantum grid (density)", marker_color=ORANGE, opacity=0.9))
    fig.update_layout(
        barmode="overlay", title=title, xaxis_title=xaxis_title, yaxis_title="Probability density",
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(gridcolor=GRID), xaxis=dict(gridcolor=GRID),
        legend=dict(orientation="h", y=1.12), margin=dict(t=60, b=10), height=380,
    )
    return fig


# ---------------------------------------------------------------------------
# Shared reference list (deduplicated across tabs, filtered per tab by key)
# ---------------------------------------------------------------------------
REFERENCES = {
    "rebentrost2018": dict(authors="Rebentrost, P., Gupt, B., Bromley, T. R.", year=2018,
        title="Quantum computational finance: Monte Carlo pricing of financial derivatives",
        venue="Physical Review A, 98, 022321", arxiv="1805.00109"),
    "woerner2019": dict(authors="Woerner, S., Egger, D. J.", year=2019,
        title="Quantum risk analysis", venue="npj Quantum Information, 5, 15", arxiv="1806.06893"),
    "stamatopoulos2020": dict(authors="Stamatopoulos, N., Egger, D. J., Sun, Y., Zoufal, C., Iten, R., Shen, N., Woerner, S.",
        year=2020, title="Option Pricing using Quantum Computers", venue="Quantum, 4, 291", arxiv="1905.02666"),
    "grinko2021": dict(authors="Grinko, D., Gacon, J., Zoufal, C., Woerner, S.", year=2021,
        title="Iterative Quantum Amplitude Estimation", venue="npj Quantum Information, 7, 52", arxiv="1912.05559"),
    "chakrabarti2021": dict(authors="Chakrabarti, S., Krishnakumar, R., Mazzola, G., Stamatopoulos, N., Woerner, S., Zeng, W. J.",
        year=2021, title="A Threshold for Quantum Advantage in Derivative Pricing",
        venue="Quantum, 5, 463", arxiv="2012.03819"),
    "doriguello2022": dict(authors="Doriguello, J. F., Luongo, A., Bao, J., Rebentrost, P., Santha, M.", year=2022,
        title="Quantum algorithm for stochastic optimal stopping problems with applications in finance",
        venue="TQC 2022 (LIPIcs, Vol. 232)", arxiv="2111.15332"),
    "cibrario2024": dict(authors="Cibrario, F., Samimi Golan, O., Ranieri, G., Dri, E., Ippoliti, M., Cohen, R., Mattia, C., Montrucchio, B., Naveh, A., Corbelletto, D.",
        year=2024, title="Quantum Amplitude Loading for Rainbow Options Pricing",
        venue="arXiv preprint", arxiv="2402.05574"),
    "brassard2002": dict(authors="Brassard, G., Høyer, P., Mosca, M., Tapp, A.", year=2002,
        title="Quantum Amplitude Amplification and Estimation", venue="Contemporary Mathematics, 305",
        arxiv="quant-ph/0005055"),
}

# Non-arXiv references (closed-form lookback formula, no arXiv ID) rendered separately.
CLASSICAL_REFERENCES_HTML = """
- **Goldman, M. B., Sosin, H. B., Gatto, M. A. (1979).** *Path Dependent Options: Buy at the Low,
  Sell at the High*. Journal of Finance, 34(5), 1111-1127. — original closed-form floating-strike
  lookback pricing formula, used in this app as the ground-truth reference (`classical.lookback.closed_form_price`).
- **Haug, E. G. (1997).** *The Complete Guide to Option Pricing Formulas*. McGraw-Hill. — the
  specific parameterisation implemented here, cross-checked against the peer-reviewed R package
  [`fExoticOptions`](https://cran.r-project.org/package=fExoticOptions) (`FloatingStrikeLookbackOption`).
"""

# ---------------------------------------------------------------------------
(tab_overview, tab_lookback, tab_rainbow, tab_market,
 tab_lookback_mkt, tab_basket_mkt, tab_refs) = st.tabs(
    ["Overview", "Lookback Option", "Rainbow Option", "Market Data Backtest",
     "Lookback-Style (Market-Calibrated)", "Basket-Style (Market-Calibrated)",
     "References, Limitations & Future Work"]
)

# ===========================================================================
# OVERVIEW
# ===========================================================================
with tab_overview:
    st.title("Quantum Computing for Exotic Option Pricing")
    st.markdown(
        """
This app takes two exotic-option pricers originally written as classical numerical
scripts and re-implements the pricing step on a **simulated gate-based quantum
computer**, using **Quantum Amplitude Estimation (QAE)**. Both the classical and
quantum versions are runnable side by side so you can compare price, statistical
error, and computational cost directly.

| | Floating-strike Lookback Option | Rainbow / Basket (n-assets) Option |
|---|---|---|
| Path dependency | Yes — payoff depends on the running maximum of the price path | No — payoff depends only on terminal prices, but on **up to 5 correlated** assets |
| Payoff | `max(S_max - S_T, 0)` | `max(max(S) - K, 0)` (rainbow) or `max(w.S - K, 0)` (basket, a `weights=` option on the same pricers — mechanically what real ETF/index options are, see the Basket-Style tab) |
| Classical method | CRR binomial tree (European/American) + Monte Carlo | Cholesky-correlated Monte Carlo (+ antithetic variates & moment matching) |
| Quantum method (European / no early exercise) | Iterative QAE over an exact binomial path-distribution circuit | Iterative QAE over a discretised n-asset log-normal circuit |
| Quantum method (American / early exercise) | QAE-assisted backward induction (one QAE call per tree node — see Mechanism) | Not applicable (rainbow/basket option here is European-style) |

### Why quantum amplitude estimation?

Both exotics are ultimately priced as a **discounted expectation**,
`price = e^{-rT} * E[payoff]`. Classically this expectation is estimated by Monte
Carlo: draw `M` samples, average the payoff, and the standard error shrinks as
`O(1/sqrt(M))`. Quantum Amplitude Estimation encodes the same expectation as the
probability `a` of measuring a marked ("good") state in a quantum register, and
estimates `a` to accuracy `epsilon` using `O(1/epsilon)` **oracle calls** instead of
`O(1/epsilon^2)` classical samples — a **quadratic speedup** in query complexity
(Brassard et al. 2002; Rebentrost et al. 2018; Woerner & Egger 2019).

This app uses **Iterative QAE** (Grinko et al. 2021), which needs no Quantum Phase
Estimation ancilla register, making it cheaper in qubits — the version implemented
in `qiskit_algorithms.IterativeAmplitudeEstimation` and used throughout this app.

### What is actually "quantum" here

Every circuit below runs on Qiskit's classical **state-vector simulator**
(`qiskit.primitives.Sampler`, pinned to Qiskit 1.2.4) — there is no real quantum
hardware involved. The value of the exercise is architectural: build the
*same* circuits that would run on real hardware, and see where the
speedup argument holds up and where it currently breaks down (see the
**References, Limitations & Future Work** tab).

### What counts as "ground truth" in this app

It's worth being precise about this, since it's easy to conflate two very different
checks. The **Lookback tab's "Sanity check"** only confirms the quantum circuit
reproduces the *same discrete model* as the classical tree — not that either is
close to the option's true price. For that, the Lookback tab also computes the
**closed-form continuous-monitoring price** (Goldman-Sosin-Gatto 1979) as an
independent, model-free reference, and charts how both pricers converge toward it.
Separately, the **Market Data Backtest tab** compares model prices to real historical
stock data — but a single realised historical outcome is not a ground truth for a
price either (an expectation over many possible paths vs. one path that happened);
that tab is an honest *outcome* backtest, not a pricing-accuracy benchmark. The
**Lookback-Style** and **Basket-Style (Market-Calibrated)** tabs go one step further:
neither lookback nor rainbow/basket options trade with public quotes anywhere (checked
directly, not assumed — see each tab's Mechanism section), so those tabs instead feed
the same outcome-backtest structure with **real market-implied volatility** from real
listed vanilla option chains, rather than historical realised volatility. All of these
are different, and the app tries to label each one for what it is.
        """
    )

# ===========================================================================
# LOOKBACK OPTION
# ===========================================================================
with tab_lookback:
    st.header("Floating-Strike Lookback Option")

    st.subheader("Mechanism")
    st.markdown(
        r"""
A **floating-strike lookback put** pays the difference between the highest price the
underlying reached over the option's life and its price at maturity:

$$\text{payoff} = \max(S_{\max} - S_T,\ 0), \qquad S_{\max} = \max\left(S_{\max,t},\ \max_{0 \le u \le T} S_u\right)$$

There is no fixed strike — the "strike" floats at the running maximum, so the
holder effectively sells at the best price observed. This makes it **path-dependent**:
two paths with the same terminal price $S_T$ can have very different payoffs
depending on how high the price ran on the way there. That is what makes this
option harder to price than a vanilla call/put, both classically and quantum-mechanically.
        """
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Classical principle**")
        st.markdown(
            """
- **CRR binomial tree**: at each of `n` steps the price moves up (`u`) or down (`d`)
  with risk-neutral probability `p`. Every node also tracks the *set* of running
  maxima reachable at that node (since the max depends on the specific path taken
  to reach it, not just the node's price) — backward induction then gives the
  European price exactly, or the American price by comparing continuation value
  against immediate exercise `max(S_max - S, 0)` at every node.
- **Monte Carlo**: simulate `M` risk-neutral GBM price paths, track the running
  maximum along each one, average the discounted payoff. Standard error `~ 1/sqrt(M)`.
            """
        )
    with col2:
        st.markdown("**Quantum principle — European (single QAE circuit)**")
        st.markdown(
            """
- Each of the `n` binomial steps becomes **one qubit**: an `RY` rotation prepares
  `P(|0>) = p` (up), `P(|1>) = 1-p` (down). Because the risk-neutral binomial steps
  are i.i.d., the resulting `n`-qubit product state's amplitudes reproduce the
  probability of *every individual ordered path* exactly — the same discrete model
  the classical tree and Monte Carlo use, loaded as quantum amplitudes instead of samples.
- For each of the `2^n` basis states (= one full price path) the lookback payoff is
  computed classically and encoded as a rotation on one ancilla qubit
  (a "uniformly controlled rotation"), so `P(ancilla=1) = E[payoff]/payoff_max` exactly.
- **Iterative QAE** then estimates this probability to a target precision using
  `O(1/epsilon)` circuit evaluations, instead of `O(1/epsilon^2)` Monte Carlo samples.
- This single-shot circuit only works for a **static expectation** — it has no
  notion of an early-exercise decision, so it prices the European payoff only.
            """
        )

    st.markdown("**Quantum principle — American (QAE-assisted backward induction)**")
    st.markdown(
        """
Early exercise is an *optimal-stopping* decision, which a single amplitude-estimation
circuit cannot represent — the "hard part" of quantum option pricing. This app takes
the most direct honest route: run the **same node-by-node backward induction** as the
classical tree (walking backward through time, comparing continuation value against
immediate exercise at every node), but at **every node**, replace the classical
arithmetic average `hold = discount * (p * V_up + (1-p) * V_down)` with a tiny QAE
circuit (1 register qubit + 1 ancilla) that estimates that same two-outcome
expectation. Every node's continuation value is therefore a genuine quantum
computation, not just arithmetic — but the recursion across nodes and time steps is
still classical control flow, run one QAE call at a time.

This is **not** the same as a full quantum speedup for American pricing: the number
of oracle calls below scales with the number of tree nodes (`O(n^2)`-ish), rather than
being shared across nodes the way a genuine quantum optimal-stopping algorithm would
(Doriguello et al. 2022, using quantum access to a pre-trained regression model — not
implemented here). See Limitations for what that would take.
        """
    )

    st.divider()
    st.subheader("Run the pricers")

    with st.form("lookback_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            S0 = st.number_input("S0 (spot)", value=50.0, min_value=0.01)
            r_pct = st.number_input("r (%, risk-free)", value=5.0)
            q_pct = st.number_input("q (%, dividend yield)", value=0.0)
        with c2:
            sigma_pct = st.number_input("sigma (%, volatility)", value=30.0, min_value=0.01)
            T = st.number_input("T (years)", value=0.25, min_value=0.001)
            Smax0 = st.number_input("S_max,t (running max so far)", value=50.0, min_value=0.01)
        with c3:
            n_tree = st.slider("Classical tree/MC steps n", 2, 150, 50)
            n_quantum = st.slider(f"Quantum steps n, European (qubits = n+1, max {LOOKBACK_MAX_STEPS})", 2, LOOKBACK_MAX_STEPS, 5)
            n_quantum_amer = st.slider(f"Quantum steps n, American (max {LOOKBACK_MAX_STEPS_AMERICAN})", 2, LOOKBACK_MAX_STEPS_AMERICAN, 5)
            mc_sims = st.number_input("Classical MC paths per repetition", value=2000, min_value=100, step=100)
            mc_reps = st.number_input("Classical MC repetitions", value=20, min_value=2, step=1)
        c4, c5, c6 = st.columns(3)
        with c4:
            epsilon_target = st.number_input("QAE epsilon_target (target precision on amplitude)", value=0.01, min_value=0.0005, format="%.4f")
        with c5:
            alpha = st.number_input("QAE alpha (1 - confidence)", value=0.05, min_value=0.001, max_value=0.5, format="%.3f")
        with c6:
            shots = st.number_input("QAE shots per circuit evaluation", value=128, min_value=16, step=16)
        submitted = st.form_submit_button("Price the lookback option")

    if submitted:
        r, q, sigma = r_pct / 100, q_pct / 100, sigma_pct / 100
        with st.spinner("Running classical binomial tree, classical Monte Carlo, and quantum QAE..."):
            euro_tree = classical_binomial_lookback(S0, r, q, sigma, T, Smax0, n_tree, is_american=False)
            amer_tree = classical_binomial_lookback(S0, r, q, sigma, T, Smax0, n_tree, is_american=True)
            mc = classical_mc_lookback(S0, r, q, sigma, T, Smax0, n_tree, int(mc_sims), int(mc_reps))
            try:
                qres = price_quantum_lookback(S0, r, q, sigma, T, Smax0, n_quantum,
                                               epsilon_target=epsilon_target, alpha=alpha, shots=int(shots))
                q_error = None
            except Exception as exc:
                qres, q_error = None, str(exc)
            try:
                qres_amer = price_quantum_lookback_american(S0, r, q, sigma, T, Smax0, n_quantum_amer,
                                                              epsilon_target=epsilon_target, alpha=alpha, shots=int(shots))
                q_amer_error = None
            except Exception as exc:
                qres_amer, q_amer_error = None, str(exc)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Classical European tree", f"{euro_tree:.4f}")
        m2.metric("Classical American tree", f"{amer_tree:.4f}")
        m3.metric("Classical Monte Carlo", f"{mc['price']:.4f}", f"SE {mc['se']:.4f}")
        if qres:
            m4.metric("Quantum QAE (European)", f"{qres['price']:.4f}",
                      f"CI width {qres['ci'][1]-qres['ci'][0]:.4f}")
        else:
            m4.error(f"Quantum pricer error: {q_error}")

        if qres:
            euro_tree_same_n = classical_binomial_lookback(S0, r, q, sigma, T, Smax0, n_quantum, is_american=False)
            st.markdown(
                f"**Sanity check (European)** — at the *same* discretisation (`n={n_quantum}`), the classical "
                f"European binomial price is `{euro_tree_same_n:.4f}`; the exact expectation encoded "
                f"in the quantum circuit (before QAE sampling noise) is "
                f"`{qres['classical_expectation_check']:.4f}`. These should match almost exactly, since "
                f"the circuit reproduces the same discrete model — only the QAE *estimate* of that "
                f"expectation carries statistical error."
            )

            labels = ["Classical MC", "Quantum QAE"]
            prices = [mc["price"], qres["price"]]
            errors = [2 * mc["se"], (qres["ci"][1] - qres["ci"][0]) / 2]
            st.plotly_chart(comparison_bar_chart(labels, prices, errors,
                             "Classical Monte Carlo vs Quantum QAE, European (95% interval)"), use_container_width=True)

            cost1, cost2 = st.columns(2)
            with cost1:
                st.markdown("**Classical cost**")
                st.markdown(f"- Total simulated paths: `{mc['total_paths']:,}`")
                st.markdown(f"- Standard error: `{mc['se']:.5f}` (scales as `1/sqrt(M)`)")
            with cost2:
                st.markdown("**Quantum cost**")
                st.markdown(f"- Qubits used: `{qres['num_qubits']}` ({n_quantum} path qubits + 1 ancilla)")
                st.markdown(f"- Oracle (circuit) evaluations: `{qres['oracle_queries']:,}`")
                st.markdown(f"- Target precision `epsilon`: `{qres['epsilon_target']:.4f}` (scales as `1/epsilon`)")

        st.markdown("#### American: classical tree vs QAE-assisted backward induction")
        if qres_amer:
            amer_tree_same_n = classical_binomial_lookback(S0, r, q, sigma, T, Smax0, n_quantum_amer, is_american=True)
            a1, a2 = st.columns(2)
            a1.metric(f"Classical American tree (n={n_quantum_amer})", f"{amer_tree_same_n:.4f}")
            a2.metric("Quantum-assisted American (QAE backward induction)", f"{qres_amer['price']:.4f}")
            st.markdown(
                f"Every node's continuation value in this quantum run was estimated by its own QAE call — "
                f"`{qres_amer['n_qae_calls']}` non-trivial calls (`{qres_amer['n_trivial_skipped']}` nodes "
                f"skipped because both children were worth 0) across `{qres_amer['n_nodes']}` total "
                f"(node, running-max) combinations, for `{qres_amer['oracle_queries']:,}` oracle queries in "
                f"total. The gap to the classical tree price comes from QAE sampling noise **compounding** "
                f"through the backward recursion — noisy continuation-value estimates from later steps feed "
                f"into the exercise decisions at earlier steps."
            )
            st.plotly_chart(comparison_bar_chart(
                ["Classical American tree", "Quantum-assisted American"],
                [amer_tree_same_n, qres_amer["price"]], [0, 0],
                "Classical vs QAE-assisted backward induction, American"), use_container_width=True)
        else:
            st.error(f"Quantum American pricer error: {q_amer_error}")

    st.caption(
        "Note: the classical tree/MC step count `n` and the quantum step counts are independent controls "
        "above — the classical brute-force tree used here is faithful to the original script (it enumerates "
        "reachable running-maxima per node) and gets slow well before 150 steps. The European quantum circuit "
        f"needs one gate per one of 2^n paths, capped at {LOOKBACK_MAX_STEPS} steps; the American QAE-assisted "
        f"backward induction needs one QAE call per tree node, capped at {LOOKBACK_MAX_STEPS_AMERICAN} steps, "
        "to stay responsive in this live demo."
    )

    st.divider()
    st.subheader("What is the actual ground truth here?")
    st.markdown(
        """
The **"Sanity check"** above is *not* a ground-truth check — it compares the quantum
circuit's exact expectation to the classical binomial tree **at the same n**. All
that proves is that the quantum circuit correctly reproduces the same discrete-time
model as the tree; both could still be equally far from the option's true price.

Neither the binomial tree nor the classical Monte Carlo pricer in this app is model-free:
both only monitor the running maximum at `n` discrete points in time. The actual,
independent ground truth is the **closed-form price of a *continuously* monitored**
floating-strike lookback put under Black-Scholes — Goldman, Sosin & Gatto (1979),
as given in Haug (1997) *The Complete Guide to Option Pricing Formulas* and
implemented identically in the peer-reviewed R package `fExoticOptions`
(`classical.lookback.closed_form_price` in this app). Discrete monitoring can only
*miss* extremes between observation points, never exceed the true continuous running
max, so **the discretely-monitored price is always below the continuous-monitoring
ground truth** — and it converges to it slowly, like `O(1/sqrt(n))`, not `O(1/n)`.
        """
    )

    with st.form("ground_truth_form"):
        g1, g2, g3 = st.columns(3)
        with g1:
            gt_S0 = st.number_input("S0 (spot)", value=50.0, min_value=0.01, key="gt_S0")
            gt_r_pct = st.number_input("r (%, risk-free)", value=5.0, key="gt_r")
        with g2:
            gt_sigma_pct = st.number_input("sigma (%, volatility)", value=30.0, min_value=0.01, key="gt_sigma")
            gt_T = st.number_input("T (years)", value=0.25, min_value=0.001, key="gt_T")
        with g3:
            gt_q_pct = st.number_input("q (%, dividend yield)", value=0.0, key="gt_q")
            gt_Smax0 = st.number_input("S_max,t (running max so far)", value=50.0, min_value=0.01, key="gt_Smax0")
        gt_submitted = st.form_submit_button("Compute convergence to the closed-form ground truth")

    if gt_submitted:
        gt_r, gt_q, gt_sigma = gt_r_pct / 100, gt_q_pct / 100, gt_sigma_pct / 100
        ground_truth = closed_form_lookback(gt_S0, gt_r, gt_q, gt_sigma, gt_T, gt_Smax0)
        st.metric("Closed-form ground truth (continuous monitoring)", f"{ground_truth:.4f}")

        classical_ns = [2, 3, 4, 5, 6, 7, 8, 15, 30, 60, 100, 150]
        quantum_ns = [n for n in classical_ns if n <= LOOKBACK_MAX_STEPS]

        with st.spinner("Computing classical tree and quantum QAE prices across a range of n..."):
            classical_errors, classical_prices = [], []
            for n in classical_ns:
                p = classical_binomial_lookback(gt_S0, gt_r, gt_q, gt_sigma, gt_T, gt_Smax0, n, is_american=False)
                classical_prices.append(p)
                classical_errors.append(p - ground_truth)

            quantum_errors, quantum_prices = [], []
            for n in quantum_ns:
                qres_gt = price_quantum_lookback(gt_S0, gt_r, gt_q, gt_sigma, gt_T, gt_Smax0, n,
                                                  epsilon_target=0.03, alpha=0.05, shots=64)
                quantum_prices.append(qres_gt["price"])
                quantum_errors.append(qres_gt["price"] - ground_truth)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=classical_ns, y=classical_errors, mode="lines+markers",
                                  name="Classical tree error", line=dict(color=BLUE, width=2)))
        fig.add_trace(go.Scatter(x=quantum_ns, y=quantum_errors, mode="lines+markers",
                                  name="Quantum QAE error", line=dict(color=ORANGE, width=2)))
        fig.add_hline(y=0, line_dash="dash", line_color=MUTED,
                       annotation_text="closed-form ground truth", annotation_position="bottom right")
        fig.update_layout(
            title="Pricing error vs. closed-form ground truth, as n grows",
            xaxis_title="n (discretisation steps / qubits)", yaxis_title="Model price - ground truth",
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            yaxis=dict(gridcolor=GRID, zerolinecolor=GRID), xaxis=dict(gridcolor=GRID),
            legend=dict(orientation="h", y=1.1), margin=dict(t=60, b=10), height=460,
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown(
            f"Both errors are **negative and shrink toward zero** as `n` grows — exactly the expected "
            f"discrete-monitoring bias, converging slowly (`O(1/sqrt(n))`). The quantum QAE line tracks the "
            f"classical tree line closely over their shared range (both are pricing the *same* discrete model, "
            f"as the Sanity check above already showed) and simply stops at `n={LOOKBACK_MAX_STEPS}` where the "
            f"live quantum demo is capped; the classical tree continues on alone toward the ground truth at "
            f"larger `n`, still visibly short of it even at `n=150`."
        )

    st.divider()
    st.subheader("Complexity vs. error trade-off (the quadratic speedup, made concrete)")
    st.markdown(
        """
The headline theoretical claim throughout this app is that QAE needs `O(1/epsilon)`
oracle calls to reach error `epsilon`, versus `O(1/epsilon^2)` samples for classical
Monte Carlo. To show this cleanly, both pricers below are set to estimate the
**exact same quantity**: the discrete `n`-step binomial model's expectation at a
*fixed `n=6`* (computed exactly, with no sampling noise, via the classical tree) —
not the continuous closed-form price, and independent of whatever `n` you set in the
form above. That matters because classical MC here samples paths from *this exact*
binomial lattice (Bernoulli up/down draws with the tree's own `u, d, p`), the same
discrete model the quantum circuit encodes exactly, so any gap between the two
curves below is genuinely about **query efficiency**, not about two different models
converging to two different targets. The spot/rate/vol/maturity inputs are still
taken from the form above (the S0, r, sigma, T, Smax fields), only `n` is pinned.
        """
    )
    if st.button("Compute complexity vs. error trade-off"):
        gt_r2, gt_q2, gt_sigma2 = gt_r_pct / 100, gt_q_pct / 100, gt_sigma_pct / 100
        n_fixed = 6
        exact_target = classical_binomial_lookback(gt_S0, gt_r2, gt_q2, gt_sigma2, gt_T, gt_Smax0,
                                                     n_fixed, is_american=False)

        with st.spinner(f"Sweeping classical MC sample counts and quantum epsilon targets at n={n_fixed}..."):
            mc_sim_counts = [200, 1000, 5000, 20000, 80000]
            classical_costs, classical_errs = [], []
            for m in mc_sim_counts:
                mc = classical_binomial_mc_lookback(gt_S0, gt_r2, gt_q2, gt_sigma2, gt_T, gt_Smax0,
                                                      n_fixed, n_sims=m, repetitions=15, seed=1)
                rmse = float(np.sqrt(np.mean((mc["rep_prices"] - exact_target) ** 2)))
                classical_costs.append(m * 15)
                classical_errs.append(max(rmse, 1e-6))

            epsilons = [0.2, 0.1, 0.05, 0.025, 0.0125, 0.006]
            quantum_costs, quantum_errs = [], []
            for eps in epsilons:
                qres_tr = price_quantum_lookback(gt_S0, gt_r2, gt_q2, gt_sigma2, gt_T, gt_Smax0, n_fixed,
                                                   epsilon_target=eps, alpha=0.05, shots=64)
                err = abs(qres_tr["price"] - exact_target)
                quantum_costs.append(max(qres_tr["oracle_queries"], 1))
                quantum_errs.append(max(err, 1e-6))

        fig_tf = go.Figure()
        fig_tf.add_trace(go.Scatter(x=classical_costs, y=classical_errs, mode="lines+markers",
                                     name="Classical MC (RMSE over 15 repetitions)",
                                     line=dict(color=BLUE, width=2)))
        fig_tf.add_trace(go.Scatter(x=quantum_costs, y=quantum_errs, mode="lines+markers",
                                     name="Quantum QAE (single run per epsilon)",
                                     line=dict(color=ORANGE, width=2)))
        fig_tf.update_layout(
            title=f"Cost to estimate the exact n={n_fixed} binomial expectation, log-log",
            xaxis_title="Computational cost (classical: total simulated paths: | quantum: oracle queries)",
            yaxis_title="Absolute error vs. exact n=6 expectation",
            xaxis_type="log", yaxis_type="log",
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            yaxis=dict(gridcolor=GRID), xaxis=dict(gridcolor=GRID),
            legend=dict(orientation="h", y=1.1), margin=dict(t=60, b=10), height=460,
        )
        st.plotly_chart(fig_tf, use_container_width=True)
        st.markdown(
            f"**Reading the slopes**: on a log-log plot, classical Monte Carlo error falls roughly as "
            f"`cost^(-1/2)` (halving the error needs ~4x the paths) while quantum QAE error falls roughly as "
            f"`cost^(-1)` (halving the error needs ~2x the oracle queries) — the quantum line should look "
            f"visibly steeper. In this run, quantum reached error `{quantum_errs[-1]:.4f}` using "
            f"`{quantum_costs[-1]:,}` oracle queries, while classical needed `{classical_costs[-1]:,}` total "
            f"simulated paths to reach error `{classical_errs[-1]:.4f}` — compare the two costs at a similar "
            f"error level to see the gap directly."
        )

# ===========================================================================
# RAINBOW OPTION
# ===========================================================================
with tab_rainbow:
    st.header("Rainbow (Best-of / Max-of-Assets) Option")

    st.subheader("Mechanism")
    st.markdown(
        r"""
A **rainbow call on the maximum of $n$ assets** pays the amount by which the best
performer among a correlated basket ends above a fixed strike $K$:

$$\text{payoff} = \max\left(\max(S_{1,T}, \dots, S_{n,T}) - K,\ 0\right)$$

It is not path-dependent (only terminal prices matter), but it is genuinely
**multi-dimensional and correlated**: the assets' terminal log-returns are jointly
normal with a covariance matrix built from each asset's volatility and every
pairwise correlation $\rho_{ij}$. Getting that correlation structure into the
pricing engine — classically via Cholesky decomposition, quantum-mechanically via
a correlated joint-distribution circuit — is the crux of this option, and it is
exactly what gets harder as the number of assets `n` grows.
        """
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Classical principle**")
        st.markdown(
            """
- Build the `n x n` covariance matrix `C` of the assets' log-returns from
  volatilities and pairwise correlations, factor it as `C = A^T A` via
  **Cholesky decomposition**.
- Draw independent standard normals `Z` and correlate them via `Z @ A`; simulate
  terminal prices, take the basket max, discount the average payoff.
- **Variance reduction**: antithetic variates (mirror each `Z` through `-Z`) and
  moment matching (rescale samples so the empirical mean/std exactly match the
  theoretical ones) reduce the Monte Carlo standard error for the same sample count.
- Scales easily to any number of assets — Cholesky is `O(n^3)` once, then simulation
  is `O(n)` per path.
            """
        )
    with col2:
        st.markdown("**Quantum principle (QAE)**")
        st.markdown(
            """
- Each asset's terminal log-price is discretised onto a `2^q`-point grid (`q`
  qubits per asset). The joint probability of every grid cell across all `n` assets
  is estimated from a **large classical Cholesky-correlated sample** (the same
  correlation machinery as the classical pricer, used here to build a distribution
  table instead of to average a payoff), then loaded **exactly** as quantum
  amplitudes with `StatePreparation`.
- The basket-max payoff at each of the `2^(q1+...+qn)` grid cells is computed
  classically and encoded as an ancilla rotation, exactly as for the lookback option.
- **Iterative QAE** estimates the resulting expectation with `O(1/epsilon)` oracle
  calls. This mirrors the approach used in real quantum-finance rainbow-option
  papers (Stamatopoulos et al. 2020; Cibrario et al. 2024).
- Total register qubits (`q1 + ... + qn`) are capped for the live demo — as `n`
  grows, each asset gets fewer grid points, so **more assets means coarser
  resolution and more discretisation bias** (see the sanity check below, and
  Limitations).
            """
        )

    st.divider()
    st.subheader("Run the pricers")

    n_assets = st.slider("Number of assets n", 2, 5, 3, key="rb_n_assets")
    max_qubits_per_asset = max(1, RAINBOW_MAX_QUBITS // n_assets)
    default_qubits = min(2, max_qubits_per_asset)

    with st.form("rainbow_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            K = st.number_input("K (strike)", value=100.0, min_value=0.01)
            r_pct = st.number_input("r (%, risk-free)", value=5.0, key="rb_r")
            T = st.number_input("T (years)", value=0.5, min_value=0.001, key="rb_T")
        with c2:
            rho = st.slider("rho (pairwise correlation, applied between every asset pair)", -0.9, 0.99, 0.3, key="rb_rho")
            q_div_pct = st.number_input("q (%, dividend yield, all assets)", value=0.0, key="rb_q")
        with c3:
            if max_qubits_per_asset <= 1:
                st.markdown(f"Grid qubits per asset (total <= {RAINBOW_MAX_QUBITS})")
                st.caption(f"Fixed at 1 qubit/asset — {n_assets} assets already uses the full qubit budget.")
                qubits_per_asset = 1
            else:
                qubits_per_asset = st.slider(f"Grid qubits per asset (total <= {RAINBOW_MAX_QUBITS})",
                                              1, max_qubits_per_asset, default_qubits, key="rb_qpa")
            mc_sims = st.number_input("Classical MC paths per repetition", value=5000, min_value=100, step=100, key="rb_sims")

        st.markdown(f"**Per-asset spot & volatility** ({n_assets} assets)")
        s0_list, sigma_list = [], []
        for row_start in range(0, n_assets, 3):
            row_cols = st.columns(3)
            for i in range(row_start, min(row_start + 3, n_assets)):
                with row_cols[i - row_start]:
                    s0_i = st.number_input(f"S{i+1}_0 (spot)", value=100.0, min_value=0.01, key=f"rb_s0_{i}")
                    sigma_i = st.number_input(f"sigma{i+1} (%)", value=20.0 + 2.0 * i, min_value=0.01, key=f"rb_sigma_{i}")
                    s0_list.append(s0_i)
                    sigma_list.append(sigma_i)

        c4, c5 = st.columns(2)
        with c4:
            mc_reps = st.number_input("Classical MC repetitions", value=20, min_value=2, step=1, key="rb_reps")
            epsilon_target_r = st.number_input("QAE epsilon_target", value=0.02, min_value=0.0005, format="%.4f", key="rb_eps")
        with c5:
            shots_r = st.number_input("QAE shots per circuit evaluation", value=64, min_value=16, step=16, key="rb_shots")
        submitted_r = st.form_submit_button("Price the rainbow option")

    if submitted_r:
        r, q_div = r_pct / 100, q_div_pct / 100
        sigma_list_dec = [s / 100 for s in sigma_list]
        q_list = [q_div] * n_assets
        corr_list = [rho] * (n_assets * (n_assets - 1) // 2)
        total_qubits = n_assets * qubits_per_asset

        try:
            with st.spinner("Running classical Cholesky Monte Carlo and quantum QAE..."):
                mc_basic = classical_mc_rainbow(K, r, T, s0_list, q_list, sigma_list_dec, corr_list,
                                                 int(mc_sims), int(mc_reps), use_av_mm=False, return_samples=True)
                mc_avmm = classical_mc_rainbow(K, r, T, s0_list, q_list, sigma_list_dec, corr_list,
                                                int(mc_sims), int(mc_reps), use_av_mm=True)
                qres, q_error = None, None
                try:
                    qres = price_quantum_rainbow(K, r, T, s0_list, q_list, sigma_list_dec, corr_list,
                                                  qubits_per_asset,
                                                  epsilon_target=epsilon_target_r, alpha=0.05, shots=int(shots_r))
                except Exception as exc:
                    q_error = str(exc)
            classical_error = None
        except np.linalg.LinAlgError:
            mc_basic = mc_avmm = qres = None
            classical_error = (f"rho = {rho} is not a valid pairwise correlation for {n_assets} assets "
                                f"(the resulting covariance matrix is not positive semi-definite — equicorrelation "
                                f"needs roughly rho > -1/(n-1) = {-1/(n_assets-1):.3f}). Try a less negative rho.")

        if classical_error:
            st.error(classical_error)
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("Classical MC (basic)", f"{mc_basic['price']:.4f}", f"SE {mc_basic['se']:.4f}")
            m2.metric("Classical MC (AV & MM)", f"{mc_avmm['price']:.4f}", f"SE {mc_avmm['se']:.4f}")
            if qres:
                m3.metric("Quantum QAE", f"{qres['price']:.4f}", f"CI width {qres['ci'][1]-qres['ci'][0]:.4f}")
            else:
                m3.error(f"Quantum pricer error: {q_error}")

            if qres:
                labels = ["Classical MC (basic)", "Classical MC (AV & MM)", "Quantum QAE"]
                prices = [mc_basic["price"], mc_avmm["price"], qres["price"]]
                errors = [2 * mc_basic["se"], 2 * mc_avmm["se"], (qres["ci"][1] - qres["ci"][0]) / 2]
                fig = go.Figure()
                colors = [BLUE, BLUE, ORANGE]
                fig.add_trace(go.Bar(x=labels, y=prices,
                                      error_y=dict(type="data", array=errors, visible=True, color=MUTED),
                                      marker_color=colors,
                                      text=[f"{p:.4f}" for p in prices], textposition="outside"))
                fig.update_layout(title=f"Classical Monte Carlo (basic / variance-reduced) vs Quantum QAE ({n_assets} assets)",
                                   yaxis_title="Option price", showlegend=False,
                                   plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                                   yaxis=dict(gridcolor=GRID, zerolinecolor=GRID), margin=dict(t=50, b=10), height=420)
                st.plotly_chart(fig, use_container_width=True)

                st.markdown(
                    f"**Sanity check** — the exact expectation encoded in the quantum circuit "
                    f"(before QAE sampling noise) is `{qres['classical_expectation_check']:.4f}`. Any remaining gap "
                    f"to the classical Monte Carlo price is dominated by **grid discretisation error** "
                    f"(only `2^{qubits_per_asset}` = `{2**qubits_per_asset}` price levels per asset, "
                    f"`{qres['n_states']}` joint combinations for {n_assets} assets) rather than QAE sampling "
                    f"noise — more assets forces fewer grid points per asset at the same total-qubit budget, "
                    f"which is exactly why this gap tends to widen as `n` grows."
                )

                grid = qres["grid"]

                st.markdown("#### Superimposing distributions: classical MC vs the quantum state-vector grid")
                st.markdown(
                    "Expected values only tell you the two pricers roughly agree — they don't show *why*, or "
                    "where they might disagree on the shape of risk. The charts below put the classical Monte "
                    "Carlo sample histogram and the quantum circuit's discrete probability grid **on the same "
                    "axes**, both rescaled to a comparable density, so you can see directly how well the "
                    "quantum grid's discrete break-points trace the classical distribution's continuous "
                    "contour — and, just as informatively, where they don't (typically the tails, where a "
                    "coarse grid has too few points to represent rare extreme outcomes)."
                )

                discount = np.exp(-r * T)
                payoff_fig = density_overlay_chart(
                    mc_basic["discounted_payoff_samples"],
                    grid["payoffs"] * discount,
                    grid["register_probs"],
                    "Discounted payoff distribution: classical MC histogram vs quantum grid",
                    "Discounted payoff ($)",
                )
                st.plotly_chart(payoff_fig, use_container_width=True)

                st.markdown("**Per-asset terminal price distribution**")
                marg_cols = st.columns(n_assets)
                probs_arr = grid["probs"]
                S_T_samples = mc_basic["S_T_samples"]
                for i in range(n_assets):
                    marginal = probs_arr.sum(axis=tuple(j for j in range(n_assets) if j != i))
                    with marg_cols[i]:
                        afig = density_overlay_chart(
                            S_T_samples[:, i], grid["centers"][i], marginal,
                            f"Asset {i + 1}", f"S{i + 1}_T",
                        )
                        afig.update_layout(height=300, showlegend=(i == 0), margin=dict(t=40, b=10))
                        st.plotly_chart(afig, use_container_width=True)

                if n_assets == 2:
                    heat = go.Figure(data=go.Heatmap(
                        z=grid["probs"].T, x=np.round(grid["centers"][0], 1), y=np.round(grid["centers"][1], 1),
                        colorscale=[[0, "#cde2fb"], [0.5, "#5598e7"], [1, "#0d366b"]],
                        colorbar=dict(title="P"),
                    ))
                    heat.update_layout(title="Discretised joint probability loaded into the quantum register "
                                              "(shows the correlation structure the overlays above can't)",
                                        xaxis_title="S1 grid", yaxis_title="S2 grid",
                                        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", height=420)
                    st.plotly_chart(heat, use_container_width=True)

                cost1, cost2 = st.columns(2)
                with cost1:
                    st.markdown("**Classical cost**")
                    st.markdown(f"- Total simulated paths: `{mc_basic['total_paths']:,}`")
                    st.markdown(f"- Standard error (basic): `{mc_basic['se']:.5f}`, (AV&MM): `{mc_avmm['se']:.5f}`")
                with cost2:
                    st.markdown("**Quantum cost**")
                    st.markdown(f"- Qubits used: `{qres['num_qubits']}` ({total_qubits} grid qubits + 1 ancilla, "
                                f"{qubits_per_asset} per asset x {n_assets} assets)")
                    st.markdown(f"- Oracle (circuit) evaluations: `{qres['oracle_queries']:,}`")
                    st.markdown(f"- Joint grid size: `{qres['n_states']}` price-level combinations")

    st.caption(
        f"The quantum rainbow pricer supports up to 5 assets, capped at {RAINBOW_MAX_QUBITS} total grid qubits "
        "(summed across all assets) to stay responsive live — the slider above adjusts the per-asset qubit "
        "range automatically as you change the number of assets. The classical pricer supports any number of "
        "assets with no such cap, matching the original script. Correlation is simplified to a single "
        "equicorrelation `rho` applied to every asset pair, rather than a full n x n correlation matrix."
    )

    st.divider()
    st.subheader("Parameter sensitivity / stress test")
    st.markdown(
        """
A single (sigma, rho) input only shows the quantum-vs-classical gap at one point in
parameter space. This stress test scans a **grid of volatilities and correlations**
(fixed at 2 assets, a small qubit budget, for speed) and plots
`quantum price - classical price` as a heatmap, to expose how discretisation error
behaves across market regimes rather than just at whatever numbers you typed above.
        """
    )
    st_c1, st_c2, st_c3 = st.columns(3)
    with st_c1:
        stress_K = st.number_input("K (strike)", value=100.0, min_value=0.01, key="stress_K")
        stress_S0 = st.number_input("S0 (spot, both assets)", value=100.0, min_value=0.01, key="stress_S0")
    with st_c2:
        stress_r_pct = st.number_input("r (%, risk-free)", value=5.0, key="stress_r")
        stress_T = st.number_input("T (years)", value=0.5, min_value=0.001, key="stress_T")
    with st_c3:
        stress_qubits = st.slider("Grid qubits per asset (fixed 2 assets)", 1, 4, 2, key="stress_qubits")

    if st.button("Run stress test (36-point grid)"):
        sigmas = np.linspace(0.10, 0.80, 6)
        rhos = np.linspace(-0.5, 0.9, 6)
        diff_grid = np.zeros((len(rhos), len(sigmas)))
        with st.spinner("Sweeping 6x6 (sigma, rho) grid — classical MC + quantum QAE at each point..."):
            for si, sigma in enumerate(sigmas):
                for ri, rho_val in enumerate(rhos):
                    mc_s = classical_mc_rainbow(stress_K, stress_r_pct / 100, stress_T,
                                                 [stress_S0, stress_S0], [0.0, 0.0], [sigma, sigma], [rho_val],
                                                 3000, 1, use_av_mm=False, seed=1)
                    try:
                        qres_s = price_quantum_rainbow(stress_K, stress_r_pct / 100, stress_T,
                                                         [stress_S0, stress_S0], [0.0, 0.0], [sigma, sigma], [rho_val],
                                                         stress_qubits, epsilon_target=0.04, alpha=0.05, shots=48, seed=1)
                        diff_grid[ri, si] = qres_s["price"] - mc_s["price"]
                    except Exception:
                        diff_grid[ri, si] = np.nan

        max_abs = np.nanmax(np.abs(diff_grid))
        heat_stress = go.Figure(data=go.Heatmap(
            z=diff_grid, x=[f"{s*100:.0f}%" for s in sigmas], y=[f"{rv:.1f}" for rv in rhos],
            colorscale=[[0, "#e34948"], [0.5, "#f0efec"], [1, "#2a78d6"]],
            zmid=0, zmin=-max_abs, zmax=max_abs,
            colorbar=dict(title="Quantum -<br>Classical ($)"),
            text=np.round(diff_grid, 2), texttemplate="%{text}",
        ))
        heat_stress.update_layout(
            title=f"Quantum - classical price, {stress_qubits} qubits/asset, across volatility x correlation",
            xaxis_title="Volatility sigma (both assets)", yaxis_title="Correlation rho",
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", height=460,
        )
        st.plotly_chart(heat_stress, use_container_width=True)
        frac_positive = float(np.nanmean(diff_grid > 0))
        sign_note = (
            "every cell in this run came out **quantum > classical** (all blue) — the coarse grid consistently "
            "overshoots here rather than swinging both ways"
            if frac_positive >= 0.95 else
            "every cell in this run came out **quantum < classical** (all red) — the coarse grid consistently "
            "undershoots here rather than swinging both ways"
            if frac_positive <= 0.05 else
            "cells swing both ways in this run (blue = quantum overshot, red = quantum undershot)"
        )
        st.markdown(
            f"**Reading this heatmap**: colour is `quantum price - classical price` at that (sigma, rho) "
            f"combination; darker means a bigger gap either way. In this run, {sign_note}. With a fixed, "
            f"small qubit budget (`{stress_qubits}` qubits/asset = `{2**stress_qubits}` price levels), higher "
            f"volatility spreads the true distribution across a wider range that the same fixed number of grid "
            f"points must now cover — so the size of the gap should visibly grow moving **left to right**. "
            f"Correlation's effect is subtler: higher `rho` pulls the two assets' outcomes together, shrinking "
            f"the effective spread of `max(S1, S2)` and typically **shrinking** the gap moving **bottom to "
            f"top**, though this can reverse near extreme volatility — that interaction is exactly what makes "
            f"this a 2D sweep rather than two separate 1D ones."
        )

# ===========================================================================
# MARKET DATA BACKTEST
# ===========================================================================
with tab_market:
    st.header("Market Data Backtest: Classical vs Quantum vs What Actually Happened")

    st.markdown(
        """
Every other tab compares model prices to each other, or to the closed-form ground
truth of the *same* modeled distribution. This tab instead prices a lookback put at
the start of real historical windows for a real stock, using volatility estimated
from real trailing returns — and compares the model prices to the **discounted
payoff that actually realised** over each window, using real historical prices.

**This is a fundamentally different, weaker kind of comparison than "ground
truth."** An option price is an expectation over every path the market *could* take;
a historical window is exactly one realised path, drawn from a distribution nobody
observes directly. So the "error" charted below — `model price - discounted realised
payoff` — is not a pricing error in the statistical sense used elsewhere in this app.
It is dominated by market randomness (how that one path happened to unfold) as much
as by anything about the model. Treat it as an honest **outcome backtest**, not a
validation of either pricer's correctness — that validation is what the closed-form
ground truth on the Lookback tab is for.
        """
    )

    st.divider()
    st.subheader("Run the backtest")

    with st.form("market_form"):
        b1, b2, b3 = st.columns(3)
        with b1:
            ticker = st.text_input("Ticker (Yahoo Finance symbol)", value="AAPL")
            fetch_period = st.selectbox("History to fetch", ["1y", "2y", "5y"], index=1)
        with b2:
            window_days = st.slider("Window length (trading days)", 5, 60, 21)
            n_windows = st.slider("Number of rolling windows", 3, 30, 10)
        with b3:
            trailing_vol_days = st.slider("Trailing days used to estimate volatility", 20, 120, 60)
            use_real_rate = st.checkbox("Use real risk-free rate (^IRX, 13-week T-bill)", value=True)
        b4, b5, b6 = st.columns(3)
        with b4:
            manual_r_pct = st.number_input("r (%, used if not fetching real rate)", value=4.0, key="mkt_r")
            q_pct = st.number_input("q (%, dividend yield)", value=0.0, key="mkt_q")
        with b5:
            n_tree = st.slider("Classical tree steps n", 5, 100, 40, key="mkt_ntree")
            n_quantum = st.slider(f"Quantum steps n (max {LOOKBACK_MAX_STEPS})", 2, LOOKBACK_MAX_STEPS, 5, key="mkt_nq")
        with b6:
            epsilon_target_m = st.number_input("QAE epsilon_target", value=0.03, min_value=0.0005, format="%.4f", key="mkt_eps")
            shots_m = st.number_input("QAE shots per circuit evaluation", value=64, min_value=16, step=16, key="mkt_shots")
        submitted_m = st.form_submit_button("Fetch data and run backtest")

    if submitted_m:
        r_pct = fetch_risk_free_rate_pct(default=manual_r_pct) if use_real_rate else manual_r_pct
        r, q = r_pct / 100, q_pct / 100
        try:
            with st.spinner(f"Fetching {ticker} from Yahoo Finance and pricing {n_windows} windows..."):
                df = run_backtest(ticker, window_days, n_windows, trailing_vol_days, r, q,
                                   n_tree, n_quantum, epsilon_target=epsilon_target_m, alpha=0.05,
                                   shots=int(shots_m), period=fetch_period)
            fetch_error = None
        except Exception as exc:
            df, fetch_error = None, str(exc)

        if fetch_error:
            st.error(f"Backtest failed: {fetch_error}")
        else:
            st.caption(f"Risk-free rate used: {r_pct:.3f}% "
                       f"({'real ^IRX quote' if use_real_rate else 'manual input'})")

            rmse_classical = float(np.sqrt(np.mean(df["error_classical"] ** 2)))
            rmse_quantum = float(np.sqrt(np.nanmean(df["error_quantum"] ** 2)))
            bias_classical = float(df["error_classical"].mean())
            bias_quantum = float(df["error_quantum"].mean())

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Classical RMSE vs realised", f"{rmse_classical:.3f}")
            m2.metric("Quantum RMSE vs realised", f"{rmse_quantum:.3f}")
            m3.metric("Classical mean error (bias)", f"{bias_classical:+.3f}")
            m4.metric("Quantum mean error (bias)", f"{bias_quantum:+.3f}")

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df["window_end_date"], y=df["error_classical"], mode="lines+markers",
                                      name="Classical error", line=dict(color=BLUE, width=2)))
            fig.add_trace(go.Scatter(x=df["window_end_date"], y=df["error_quantum"], mode="lines+markers",
                                      name="Quantum error", line=dict(color=ORANGE, width=2)))
            fig.add_hline(y=0, line_dash="dash", line_color=MUTED)
            fig.update_layout(
                title=f"{ticker}: model price - realised discounted payoff, per window",
                xaxis_title="Window end date", yaxis_title="Error ($)",
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                yaxis=dict(gridcolor=GRID, zerolinecolor=GRID), xaxis=dict(gridcolor=GRID),
                legend=dict(orientation="h", y=1.1), margin=dict(t=60, b=10), height=460,
            )
            st.plotly_chart(fig, use_container_width=True)

            st.markdown(
                "**Reading this chart**: both lines bounce around zero in roughly the same pattern, because "
                "both pricers are fed the same real `S0`, real trailing-volatility `sigma`, and the same real "
                "risk-free rate for every window — the quantum line mostly tracks the classical line (as it "
                "should, since it is estimating the same discrete model), offset by its own discretisation and "
                "QAE sampling noise. Neither line trending consistently to one side of zero across many tickers "
                "would be more informative than any single window's error."
            )

            st.markdown("#### Baseline alignment: quantum vs classical, with market noise removed")
            st.markdown(
                f"The chart above mixes two different sources of \"error\": real market randomness (both "
                f"pricers are comparing against the same one realised path) and any systematic gap between "
                f"the quantum and classical pricers themselves. Subtracting the two model prices directly "
                f"cancels the market-noise term (it appears in both and cancels out), leaving **only** the "
                f"quantum-vs-classical discrepancy — on the exact same real historical inputs. To make this a "
                f"fair comparison, the classical price used here is recomputed **at the same n as the quantum "
                f"circuit** (`n={n_quantum}`), not at the (typically much larger) `n_tree={n_tree}` used above — "
                f"otherwise this chart would mostly be measuring the discretisation gap between two different "
                f"step counts, not a quantum-vs-classical gap."
            )
            T_window = window_days / 252
            classical_same_n = [
                classical_binomial_lookback(row.S0, r, q, row.sigma, T_window, row.S0, n_quantum, is_american=False)
                for row in df.itertuples()
            ]
            diff = df["quantum_price"] - np.array(classical_same_n)
            fig_diff = go.Figure()
            fig_diff.add_trace(go.Scatter(x=df["window_end_date"], y=diff, mode="lines+markers",
                                           name="Quantum - Classical (same n)", line=dict(color=ORANGE, width=2)))
            fig_diff.add_hline(y=0, line_dash="dash", line_color=MUTED)
            fig_diff.update_layout(
                title=f"{ticker}: quantum price - classical price at matched n={n_quantum}, per window",
                xaxis_title="Window end date", yaxis_title="Quantum - Classical ($)",
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                yaxis=dict(gridcolor=GRID, zerolinecolor=GRID), xaxis=dict(gridcolor=GRID),
                showlegend=False, margin=dict(t=60, b=10), height=380,
            )
            st.plotly_chart(fig_diff, use_container_width=True)
            mean_diff = float(diff.mean())
            std_diff = float(diff.std())
            st.markdown(
                f"Mean quantum-minus-classical gap across these windows: `{mean_diff:+.3f}` "
                f"(std `{std_diff:.3f}`). This isolates **pure QAE sampling/discretisation noise around the "
                f"same discrete model** — it should be small and centred near zero (unlike the raw "
                f"quantum-vs-realised error above, which is dominated by market randomness), and is the "
                f"quantity the Lookback tab's own \"Sanity check\" already validates in a controlled setting."
            )

            with st.expander("Per-window data"):
                display_df = df.copy()
                display_df["window_end_date"] = display_df["window_end_date"].dt.strftime("%Y-%m-%d")
                st.dataframe(display_df.round(4), use_container_width=True)

    st.caption(
        "Data source: Yahoo Finance via the `yfinance` package (closing prices, auto-adjusted for splits/"
        "dividends) and the ^IRX 13-week Treasury bill index as a real risk-free-rate proxy. Volatility for "
        "each window is estimated only from trailing data *before* that window starts, to avoid look-ahead "
        "bias. The running max resets to S0 at the start of every window (each window is treated as a freshly "
        "issued lookback option)."
    )

# ===========================================================================
# LOOKBACK-STYLE, MARKET-CALIBRATED
# ===========================================================================
with tab_lookback_mkt:
    st.header("Lookback-Style Option: Market-Calibrated Backtest")

    st.subheader("Mechanism: how (and whether) this actually trades")
    st.markdown(
        """
**No exchange lists a true floating-strike lookback option with public,
continuously-quoted prices.** This was checked directly rather than assumed: lookback
options are, and always have been, an over-the-counter (OTC) product.

The closest thing to an exchange-facilitated version is **CBOE FLEX Index Options with
Cliquet-style settlement** — a cliquet (ratchet) option resets its strike periodically
and locks in the best level reached at each reset, which is mechanically adjacent to a
lookback's "capture the best price seen" idea, though not identical (a cliquet locks in
gains at discrete reset dates via a *series* of forward-start options; a lookback's
strike floats continuously to the single best price over the *whole* life). FLEX options
trade via a request-for-quote (RFQ) process between institutions, not continuous public
quotes, so there is still no free, retail-accessible price feed for them.

In practice, real lookback-style exposure is sold almost entirely as **OTC structured
notes and warrants** issued by banks — historically including lookback warrants listed
on the Hong Kong Stock Exchange and lookback-linked notes from European structured
product issuers (Vontobel, Société Générale, and others). None of these publish a free,
API-accessible quote feed either.

**What this tab does instead**: since no real lookback price is available to backtest
against, it upgrades the plain Market Data Backtest tab's *volatility input* from
historical realised volatility to **real market-implied volatility**, pulled from a
real, currently-listed vanilla option chain on the same underlying (via `yfinance`).
That is genuine, live, exchange-traded market data — it just calibrates the model
rather than validating a quote for the exotic itself. The backtest structure (compare
to realised historical payoff) and its "outcome, not ground truth" caveat are otherwise
identical to the plain Market Data Backtest tab.
        """
    )

    st.divider()
    st.subheader("Run the market-calibrated backtest")

    with st.form("lookback_mkt_form"):
        lb1, lb2, lb3 = st.columns(3)
        with lb1:
            lm_ticker = st.text_input("Ticker (Yahoo Finance symbol)", value="AAPL", key="lm_ticker")
            lm_iv_days = st.slider("Target days to expiry for the real IV quote", 7, 90, 30, key="lm_iv_days")
        with lb2:
            lm_window_days = st.slider("Window length (trading days)", 5, 60, 21, key="lm_window")
            lm_n_windows = st.slider("Number of rolling windows", 3, 30, 10, key="lm_nwindows")
        with lb3:
            lm_period = st.selectbox("History to fetch", ["1y", "2y", "5y"], index=1, key="lm_period")
            lm_use_real_rate = st.checkbox("Use real risk-free rate (^IRX)", value=True, key="lm_realrate")
        lb4, lb5, lb6 = st.columns(3)
        with lb4:
            lm_manual_r = st.number_input("r (%, if not using real rate)", value=4.0, key="lm_r")
            lm_q = st.number_input("q (%, dividend yield)", value=0.0, key="lm_q")
        with lb5:
            lm_ntree = st.slider("Classical tree steps n", 5, 100, 40, key="lm_ntree")
            lm_nq = st.slider(f"Quantum steps n (max {LOOKBACK_MAX_STEPS})", 2, LOOKBACK_MAX_STEPS, 5, key="lm_nq")
        with lb6:
            lm_eps = st.number_input("QAE epsilon_target", value=0.03, min_value=0.0005, format="%.4f", key="lm_eps")
            lm_shots = st.number_input("QAE shots", value=64, min_value=16, step=16, key="lm_shots")
        lm_submitted = st.form_submit_button("Fetch real IV and run backtest")

    if lm_submitted:
        try:
            with st.spinner(f"Fetching real listed-option implied volatility for {lm_ticker}..."):
                iv_info = fetch_atm_implied_vol(lm_ticker, target_days=lm_iv_days)
            iv_error = None
        except Exception as exc:
            iv_info, iv_error = None, str(exc)

        if iv_error:
            st.error(f"Could not fetch real implied volatility for '{lm_ticker}': {iv_error}")
        else:
            st.markdown(
                f"**Real market data fetched**: spot `${iv_info['spot']:.2f}`, nearest listed expiry "
                f"`{iv_info['expiration']}` (`{iv_info['actual_days_to_expiry']}` days out), ATM call IV "
                f"`{iv_info['call_iv']*100:.1f}%`, ATM put IV `{iv_info['put_iv']*100:.1f}%` → averaged "
                f"`sigma = {iv_info['iv']*100:.1f}%`, used as a **constant** volatility input across every "
                f"backtest window below (there is no free historical implied-vol time series to match "
                f"per-window, only today's live quote — see the mechanism note above)."
            )
            r_pct_lm = fetch_risk_free_rate_pct(default=lm_manual_r) if lm_use_real_rate else lm_manual_r
            r_lm, q_lm = r_pct_lm / 100, lm_q / 100
            try:
                with st.spinner(f"Pricing {lm_n_windows} windows classically and quantum-mechanically..."):
                    df_lm = run_backtest(lm_ticker, lm_window_days, lm_n_windows, 60, r_lm, q_lm,
                                          lm_ntree, lm_nq, epsilon_target=lm_eps, alpha=0.05,
                                          shots=int(lm_shots), period=lm_period, sigma_override=iv_info["iv"])
                bt_error = None
            except Exception as exc:
                df_lm, bt_error = None, str(exc)

            if bt_error:
                st.error(f"Backtest failed: {bt_error}")
            else:
                st.caption(f"Risk-free rate used: {r_pct_lm:.3f}% "
                           f"({'real ^IRX quote' if lm_use_real_rate else 'manual input'})")
                rmse_c = float(np.sqrt(np.mean(df_lm["error_classical"] ** 2)))
                rmse_q = float(np.sqrt(np.nanmean(df_lm["error_quantum"] ** 2)))
                lm1, lm2 = st.columns(2)
                lm1.metric("Classical RMSE vs realised", f"{rmse_c:.3f}")
                lm2.metric("Quantum RMSE vs realised", f"{rmse_q:.3f}")

                fig_lm = go.Figure()
                fig_lm.add_trace(go.Scatter(x=df_lm["window_end_date"], y=df_lm["error_classical"],
                                             mode="lines+markers", name="Classical error", line=dict(color=BLUE, width=2)))
                fig_lm.add_trace(go.Scatter(x=df_lm["window_end_date"], y=df_lm["error_quantum"],
                                             mode="lines+markers", name="Quantum error", line=dict(color=ORANGE, width=2)))
                fig_lm.add_hline(y=0, line_dash="dash", line_color=MUTED)
                fig_lm.update_layout(
                    title=f"{lm_ticker}: model price (real IV = {iv_info['iv']*100:.1f}%) - realised payoff",
                    xaxis_title="Window end date", yaxis_title="Error ($)",
                    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                    yaxis=dict(gridcolor=GRID, zerolinecolor=GRID), xaxis=dict(gridcolor=GRID),
                    legend=dict(orientation="h", y=1.1), margin=dict(t=60, b=10), height=440,
                )
                st.plotly_chart(fig_lm, use_container_width=True)

                with st.expander("Per-window data"):
                    disp = df_lm.copy()
                    disp["window_end_date"] = disp["window_end_date"].dt.strftime("%Y-%m-%d")
                    st.dataframe(disp.round(4), use_container_width=True)

# ===========================================================================
# BASKET-STYLE, MARKET-CALIBRATED
# ===========================================================================
with tab_basket_mkt:
    st.header("Basket-Style (Rainbow-Family) Option: Market-Calibrated Backtest")

    st.subheader("Mechanism: how (and whether) this actually trades")
    st.markdown(
        """
**Confirmed directly**: true rainbow options (max-of / worst-of / best-of a basket) are
"sold over the counter and not on exchanges" — there is no exchange or free API
publishing quotes for them. In practice, worst-of payoffs trade constantly, but almost
always wrapped inside **OTC autocallable structured notes** (e.g. a bank-issued note
tied to the worst performer of 2-3 stocks), whose terms and pricing are private to the
issuing bank and its clients.

**Basket options are different** — and this is the useful finding. A basket option's
payoff is `max(w . S - K, 0)`, a *weighted sum* of the underlyings rather than a max/min.
That is not a niche structure: it is *exactly* the mechanism of a real, exchange-listed,
highly liquid instrument — **ETF and index options**. SPY, QQQ, and similar listed
options are options on a weighted basket of the fund's holdings, priced and quoted
publicly all day. So while this app's rainbow pricer's default max-of payoff has no
exchange analogue, its **weighted-sum basket payoff** (`weights=` parameter in
`classical.rainbow.monte_carlo_rainbow` / `quantum.rainbow.price_quantum_rainbow`) is
mechanically the same family of product as a real, liquid, listed option.

**What this tab does**: prices a synthetic 2-ETF weighted-sum basket call using real
market-implied volatility for **each** real ETF leg (from real listed option chains) and
a real **historical** correlation between the two ETFs' returns (estimated only from
data before each window, no look-ahead) — then backtests against the realised payoff of
that basket, exactly as the other market-data tabs do. There is still no exchange quote
for this *specific* synthetic 50/50 basket to validate against (no exchange lists a
"50% SPY + 50% QQQ" option), so this remains an outcome backtest, not a price-quote
validation — but every volatility and correlation input is real, and the payoff
mechanism matches a real, liquid, traded product family.
        """
    )

    st.divider()
    st.subheader("Run the market-calibrated basket backtest")

    with st.form("basket_mkt_form"):
        bk1, bk2, bk3 = st.columns(3)
        with bk1:
            bk_ticker1 = st.text_input("ETF 1 ticker", value="SPY", key="bk_t1")
            bk_ticker2 = st.text_input("ETF 2 ticker", value="QQQ", key="bk_t2")
        with bk2:
            bk_w1 = st.slider("Weight on ETF 1", 0.1, 0.9, 0.5, step=0.05, key="bk_w1")
            bk_iv_days = st.slider("Target days to expiry for real IV quotes", 7, 90, 30, key="bk_ivdays")
        with bk3:
            bk_period = st.selectbox("History to fetch", ["1y", "2y", "5y"], index=1, key="bk_period")
            bk_use_real_rate = st.checkbox("Use real risk-free rate (^IRX)", value=True, key="bk_realrate")
        bk4, bk5, bk6 = st.columns(3)
        with bk4:
            bk_window = st.slider("Window length (trading days)", 5, 60, 21, key="bk_window")
            bk_nwindows = st.slider("Number of rolling windows", 3, 20, 8, key="bk_nwindows")
        with bk5:
            bk_manual_r = st.number_input("r (%, if not using real rate)", value=4.0, key="bk_r")
            bk_qubits = st.slider("Grid qubits per ETF", 2, 4, 3, key="bk_qubits")
        with bk6:
            bk_eps = st.number_input("QAE epsilon_target", value=0.03, min_value=0.0005, format="%.4f", key="bk_eps")
            bk_shots = st.number_input("QAE shots", value=64, min_value=16, step=16, key="bk_shots")
        bk7, bk8 = st.columns(2)
        with bk7:
            bk_q1 = st.number_input("q1 (%, ETF 1 dividend yield)", value=1.2, key="bk_q1")
        with bk8:
            bk_q2 = st.number_input("q2 (%, ETF 2 dividend yield)", value=0.5, key="bk_q2")
        bk_submitted = st.form_submit_button("Fetch real IVs and run basket backtest")

    if bk_submitted:
        try:
            with st.spinner(f"Fetching real implied volatility for {bk_ticker1} and {bk_ticker2}..."):
                iv1 = fetch_atm_implied_vol(bk_ticker1, target_days=bk_iv_days)
                iv2 = fetch_atm_implied_vol(bk_ticker2, target_days=bk_iv_days)
            iv_error = None
        except Exception as exc:
            iv1 = iv2 = None
            iv_error = str(exc)

        if iv_error:
            st.error(f"Could not fetch real implied volatility: {iv_error}")
        else:
            st.markdown(
                f"**Real market data fetched** — {bk_ticker1}: spot `${iv1['spot']:.2f}`, IV "
                f"`{iv1['iv']*100:.1f}%` (expiry `{iv1['expiration']}`); {bk_ticker2}: spot "
                f"`${iv2['spot']:.2f}`, IV `{iv2['iv']*100:.1f}%` (expiry `{iv2['expiration']}`). Both are "
                f"held constant across all backtest windows below (same live-quote limitation as the "
                f"Lookback-Style tab); pairwise correlation is instead re-estimated **per window** from real "
                f"trailing historical returns, since that changes meaningfully over time and a live quote for "
                f"it does not exist in free data either way."
            )
            r_pct_bk = fetch_risk_free_rate_pct(default=bk_manual_r) if bk_use_real_rate else bk_manual_r
            r_bk = r_pct_bk / 100
            try:
                with st.spinner(f"Pricing {bk_nwindows} basket windows classically and quantum-mechanically..."):
                    df_bk = run_basket_backtest(
                        bk_ticker1, bk_ticker2, bk_window, bk_nwindows, r_bk,
                        q1=bk_q1 / 100, q2=bk_q2 / 100,
                        sigma1=iv1["iv"], sigma2=iv2["iv"], weights=[bk_w1, 1 - bk_w1],
                        qubits_per_asset=bk_qubits, epsilon_target=bk_eps, alpha=0.05,
                        shots=int(bk_shots), period=bk_period)
                bt_error = None
            except Exception as exc:
                df_bk, bt_error = None, str(exc)

            if bt_error:
                st.error(f"Backtest failed: {bt_error}")
            else:
                st.caption(f"Risk-free rate used: {r_pct_bk:.3f}% "
                           f"({'real ^IRX quote' if bk_use_real_rate else 'manual input'}); "
                           f"basket weights {bk_w1:.2f} / {1 - bk_w1:.2f}; "
                           f"mean real historical correlation across windows: `{df_bk['correlation'].mean():.3f}`")
                rmse_c_bk = float(np.sqrt(np.mean(df_bk["error_classical"] ** 2)))
                rmse_q_bk = float(np.sqrt(np.nanmean(df_bk["error_quantum"] ** 2)))
                bkm1, bkm2 = st.columns(2)
                bkm1.metric("Classical RMSE vs realised", f"{rmse_c_bk:.3f}")
                bkm2.metric("Quantum RMSE vs realised", f"{rmse_q_bk:.3f}")

                fig_bk = go.Figure()
                fig_bk.add_trace(go.Scatter(x=df_bk["window_end_date"], y=df_bk["error_classical"],
                                             mode="lines+markers", name="Classical error", line=dict(color=BLUE, width=2)))
                fig_bk.add_trace(go.Scatter(x=df_bk["window_end_date"], y=df_bk["error_quantum"],
                                             mode="lines+markers", name="Quantum error", line=dict(color=ORANGE, width=2)))
                fig_bk.add_hline(y=0, line_dash="dash", line_color=MUTED)
                fig_bk.update_layout(
                    title=f"{bk_ticker1}/{bk_ticker2} basket: model price - realised payoff, per window",
                    xaxis_title="Window end date", yaxis_title="Error ($)",
                    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                    yaxis=dict(gridcolor=GRID, zerolinecolor=GRID), xaxis=dict(gridcolor=GRID),
                    legend=dict(orientation="h", y=1.1), margin=dict(t=60, b=10), height=440,
                )
                st.plotly_chart(fig_bk, use_container_width=True)

                fig_corr = go.Figure(go.Scatter(x=df_bk["window_end_date"], y=df_bk["correlation"],
                                                 mode="lines+markers", line=dict(color=MUTED, width=2)))
                fig_corr.update_layout(
                    title=f"Real trailing historical correlation between {bk_ticker1} and {bk_ticker2}, per window",
                    xaxis_title="Window end date", yaxis_title="Correlation",
                    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                    yaxis=dict(gridcolor=GRID, zerolinecolor=GRID), xaxis=dict(gridcolor=GRID),
                    margin=dict(t=50, b=10), height=320,
                )
                st.plotly_chart(fig_corr, use_container_width=True)

                with st.expander("Per-window data"):
                    disp_bk = df_bk.copy()
                    disp_bk["window_end_date"] = disp_bk["window_end_date"].dt.strftime("%Y-%m-%d")
                    st.dataframe(disp_bk.round(4), use_container_width=True)

    st.caption(
        "Data source: Yahoo Finance via `yfinance` - real listed option chains for implied volatility, real "
        "daily closes for both ETFs, real trailing returns for correlation, and the ^IRX 13-week T-bill index "
        "for the risk-free rate."
    )

# ===========================================================================
# REFERENCES / LIMITATIONS / FUTURE WORK
# ===========================================================================
with tab_refs:
    st.header("References, Limitations & Future Research")

    st.subheader("References")
    st.markdown("**Quantum amplitude estimation & finance — foundations**")
    references_block([REFERENCES[k] for k in ["brassard2002", "rebentrost2018", "woerner2019", "grinko2021"]])
    st.markdown("**Option pricing on quantum computers**")
    references_block([REFERENCES[k] for k in ["stamatopoulos2020", "cibrario2024"]])
    st.markdown("**Feasibility / hardware requirements & American-style pricing**")
    references_block([REFERENCES[k] for k in ["chakrabarti2021", "doriguello2022"]])
    st.markdown("**Closed-form ground truth (classical, no arXiv ID)**")
    st.markdown(CLASSICAL_REFERENCES_HTML)
    st.markdown("**Software & data used in this app**")
    st.markdown(
        """
- [Qiskit](https://www.ibm.com/quantum/qiskit) 1.2.4 — circuit construction and state-vector simulation
  (`qiskit.primitives.Sampler`), `qiskit_algorithms.IterativeAmplitudeEstimation` (implementing Grinko et al. 2021).
- [Streamlit](https://streamlit.io/) — this app; [Plotly](https://plotly.com/python/) — charts.
- [yfinance](https://github.com/ranaroussi/yfinance) — real historical prices, real listed vanilla option
  chains (implied volatility), and the ^IRX 13-week T-bill index, used across all three market-data tabs.
        """
    )

    st.divider()
    st.subheader("Limitations")
    st.markdown(
        """
**1. This is a simulator, not a quantum computer.** All circuits here run on a
classical state-vector simulator. Real superconducting/trapped-ion devices today
have noise, limited qubit counts and shallow coherence times; running these exact
circuits on real hardware at any interesting problem size is not currently
possible. Chakrabarti et al. (2021) estimate that useful quantum advantage in
derivative pricing needs on the order of **8,000 logical qubits** and a T-depth of
tens of millions — i.e., fault-tolerant hardware that does not exist yet.

**2. Exact payoff loading is exponential in the number of discretised qubits.**
This app encodes the payoff *exactly*, at the cost of one gate per basis state
(`O(2^k)` gates for a `k`-qubit register). That is fine for the small, illustrative
qubit counts used here (n <= 8 for the lookback path register, total grid qubits
<= 8 for the rainbow register), but does **not** scale — real quantum-pricing
proposals instead use polynomial-depth approximations (piecewise-linear payoff
functions, comparator circuits) that trade a controlled approximation error for
tractable circuit depth (Stamatopoulos et al. 2020). It is also the direct reason
the state-vector simulator used here gets slow well before "many qubits": circuit
construction and Grover-power simulation both scale with this gate count, and the
pure-Python reference sampler this app uses (`qiskit.primitives.Sampler`) is
noticeably slower than a compiled backend at ~9-10 qubits — `qiskit-aer`'s sampler
would be much faster but crashed reproducibly on these particular
multi-controlled-rotation circuits in this environment's Qiskit/Aer version combo.

**3. American / early-exercise pricing gets only a partial quantum treatment.**
QAE estimates a single static expectation; it has no built-in notion of an
optimal-stopping decision, so no single circuit can price early exercise the way
the European lookback circuit does. This app's American pricer instead runs the
*same* node-by-node backward induction as the classical tree, replacing each
node's continuation-value arithmetic with a small QAE call
(`quantum.lookback.price_quantum_lookback_american`). That is a genuine quantum
computation at every node, but the oracle-call count scales with the **number of
tree nodes**, not with a single global `epsilon` the way the European pricer does —
so it does not reproduce the quadratic *overall* speedup a real quantum
optimal-stopping algorithm would give. That would need quantum access to a
pre-trained continuation-value/regression model shared across all nodes at once
(Doriguello et al. 2022, quantum least-squares Monte Carlo), which is substantially
more involved and is not implemented here. QAE sampling noise from later steps also
**compounds** through the recursion into earlier exercise decisions — visible in
the app as the gap between the classical and quantum-assisted American prices.

**4. The rainbow pricer supports up to 5 assets, but resolution collapses fast.**
Loading a correlated `n`-asset joint distribution and computing a basket max needs
`O(2^{q1+...+qn})` gates, so at a fixed total-qubit budget (capped at 8 here), more
assets directly means fewer grid points per asset — the app enforces this trade-off
via the qubit-per-asset slider, and the resulting discretisation bias is visibly
larger for 4-5 assets than for 2 (see the sanity check in the Rainbow tab). General
multi-asset rainbow circuits in the literature use dedicated multi-register
comparator circuits rather than full joint-distribution enumeration, avoiding this
exponential blow-up.

**5. The rainbow correlation model is simplified to equicorrelation.** The UI
exposes one `rho` applied to every asset pair, rather than a full `n x n`
correlation matrix, to keep the interface manageable up to 5 assets. The
underlying classical (`build_covariance`) and quantum pricers both accept a general
pairwise correlation list, so a full matrix could be wired in without further
algorithmic changes.

**6. Discretisation error is a real, visible effect.** Unlike classical Monte
Carlo (unbiased, only sampling noise), the quantum pricers here introduce a grid
discretisation bias controlled by the qubit count — visible directly in the app as
a gap between the quantum price and the classical benchmark that shrinks as you
increase qubits (try it in the Rainbow tab), and grows again as you add more assets
at a fixed qubit budget.

**7. Neither classical pricer in this app matches the true (continuous-monitoring)
option price either, and the Market Data Backtest is not a pricing-accuracy test.**
The binomial tree and Monte Carlo pricer both only monitor the running maximum at
`n` discrete points, so both are biased low relative to the closed-form
continuously-monitored ground truth (Goldman-Sosin-Gatto 1979) — visibly so even at
`n=150`, per the convergence chart on the Lookback tab. Separately, the Market Data
Backtest tab compares model prices to a single realised historical outcome, not to
an expectation — a small error there can mean "the model is wrong" or just "that
particular historical window happened to be unusual," and this app cannot tell
those apart from one ticker's backtest alone.

**8. The two market-calibrated tabs use *today's* implied volatility for every
historical window, not a point-in-time historical quote.** Free data sources don't
expose a historical implied-volatility time series, only the current listed option
chain — so the Lookback-Style and Basket-Style (Market-Calibrated) tabs fetch one
real IV quote and hold it constant across every backtest window, including windows
years in the past. That is still genuinely real, live market data (an upgrade over
the plain Market Data Backtest's historical-realised-volatility estimate, which *is*
point-in-time correct per window), but it means the two are not directly
apples-to-apples with each other — a discrepancy between them can reflect "today's
market's view of volatility differs from that period's realised volatility" as much
as anything about the pricer. The basket pricer's correlation input does not have
this problem — it is re-estimated per window from real trailing historical returns,
since no free source publishes correlation quotes at all, live or historical.
        """
    )

    st.divider()
    st.subheader("Future Research Directions")
    st.markdown(
        """
- **Efficient distribution loading.** Replace exact `O(2^k)`-gate state preparation
  with trained or algorithmic loaders (e.g. quantum GANs, Grover-Rudolph-style
  recursive loaders) that scale polynomially, at the cost of a controlled
  approximation error — a live research area in its own right (see the discussion
  and caveats in "The Problem with Grover-Rudolph State Preparation for Quantum
  Monte-Carlo", arXiv:2101.02240).
- **General n-asset rainbow / basket circuits** using comparator-tree architectures
  instead of joint-grid enumeration, to make the qubit count grow only with
  `log(n)` grid resolution rather than the full joint state space — this is the
  direct fix for Limitation 4 above.
- **A genuinely batched quantum optimal-stopping algorithm for American exercise**,
  extending Doriguello et al. (2022) to lookback- and basket-style path-dependent
  payoffs, so continuation values across all tree nodes share one quantum
  computation instead of the node-by-node QAE calls used in this app's American
  pricer (Limitation 3).
- **Full correlation matrices for the quantum rainbow pricer**, replacing the
  equicorrelation simplification (Limitation 5) with a general `n x n` structure,
  and testing whether the joint-distribution loading step remains numerically
  stable as correlation heterogeneity increases.
- **Error mitigation and fault-tolerant resource estimation** specific to
  finance workloads, continuing the resource-threshold analysis of
  Chakrabarti et al. (2021), to track how close real hardware roadmaps get to the
  qubit/depth budgets quantum pricing actually needs.
- **A statistically meaningful market backtest**, extending the single-ticker
  outcome backtest in the Market Data tab across many tickers and time periods so
  that classical vs quantum error can be aggregated (e.g. mean/variance of error
  across hundreds of windows) rather than read off one noisy historical path —
  the only way to turn "what actually happened once" into an actual accuracy claim.
- **Benchmarking on real NISQ hardware** at the small qubit counts this app already
  uses, to characterise how measurement/gate noise erodes the quadratic speedup
  in practice, versus the noiseless simulator results shown here.
- **A real historical implied-volatility feed** (a paid data vendor, not the free
  `yfinance` quotes used here) would let the two market-calibrated tabs use a
  point-in-time-correct IV per window instead of today's constant quote
  (Limitation 8), making them directly comparable to the plain Market Data
  Backtest tab rather than a separate, differently-biased comparison.
        """
    )
