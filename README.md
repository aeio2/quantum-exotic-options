# Quantum Computing for Exotic Option Pricing

Streamlit app comparing classical numerical pricers against simulated quantum
(Amplitude Estimation) pricers for two exotic options:

- **Floating-strike lookback option** — CRR binomial tree / Monte Carlo vs.
  Iterative Quantum Amplitude Estimation over an exact binomial path circuit.
- **Rainbow (max-of-2-assets) option** — Cholesky-correlated Monte Carlo vs.
  Iterative QAE over a discretised bivariate log-normal circuit.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The Qiskit stack is pinned deliberately (`qiskit==1.2.4`, `qiskit-aer==0.15.1`,
`qiskit-algorithms==0.3.1`): `qiskit-algorithms` still targets the deprecated V1
primitives, which are removed in Qiskit >= 2.0.

## Run

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (usually http://localhost:8501).

## Project layout

```
app.py                 Streamlit UI (4 tabs: Overview, Lookback, Rainbow, References)
classical/lookback.py  CRR binomial tree + Monte Carlo for the lookback option
classical/rainbow.py   Cholesky Monte Carlo (+ antithetic/moment-matching) for the rainbow option
quantum/common.py      Shared QAE building blocks (state prep, payoff encoding, IQAE runner)
quantum/lookback.py    Quantum lookback pricer
quantum/rainbow.py     Quantum rainbow pricer (2 assets)
```
