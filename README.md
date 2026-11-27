# European Options Pricing & Numerical Methods Engine

A mathematically rigorous, reproducible Black-Scholes derivatives pricing engine in Python, cross-validated against independent risk-neutral Monte Carlo simulation (with antithetic variance reduction) and Brent root-finding for implied volatility.

## Scope & Architecture

- **`pricing.py`** — Closed-form European Call/Put pricing under Geometric Brownian Motion (no dividends), vectorized via NumPy with strict domain validation.
- **`greeks.py`** — Analytical first- and second-order sensitivities ($\Delta, \Gamma, \mathcal{V}, \Theta, \rho$) with explicit unit conventions.
- **`monte_carlo.py`** — Exact terminal-distribution GBM simulation, standard errors, 95% confidence intervals, and antithetic variates with empirical Variance Reduction Factor (VRF).
- **`implied_volatility.py`** — Strict no-arbitrage bound verification and robust numerical inversion via `scipy.optimize.brentq`.
- **`experiments.py` & `main.py`** — Benchmark printer and diagnostic figure generator outputting 5 plots to `results/`.
- **`tests/`** — Comprehensive `pytest` suite covering Put-Call parity, finite-difference Greek verification, statistical MC tolerances, and arbitrage-bound enforcement.

## Mathematical Formulation

Under the risk-neutral measure $\mathbb{Q}$, the asset follows:
$$dS_t = r S_t\,dt + \sigma S_t\,dW_t^{\mathbb{Q}}, \qquad S_T = S_0 \exp\!\left(\left(r - \frac{1}{2}\sigma^2\right)T + \sigma\sqrt{T}Z\right), \quad Z \sim \mathcal{N}(0, 1)$$

Analytical prices satisfy Put-Call parity $C - P = S - Ke^{-rT}$ and strict no-arbitrage bounds:
$$\max(S - Ke^{-rT}, 0) < C < S, \qquad \max(Ke^{-rT} - S, 0) < P < Ke^{-rT}$$

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
python -m pytest -v
```
## Benchmark Results ($S_0 = 100, K = 100, T = 1.0, r = 0.05, \sigma = 0.20$)

| Metric | Analytical BS | Standard MC ($N=100,000$) | Antithetic MC ($N=100,000$) |
| :--- | :--- | :--- | :--- |
| **European Call Price** | `10.450584` | `10.420541` | `10.467314` |
| **European Put Price** | `5.573526` | `5.612204` | `5.579694` |
| **Call Standard Error** | — | `0.046770` | `0.033077` |
| **Empirical VRF (Call / Put)** | — | — | `2.00x` / `1.71x` |

- **Put-Call Parity Residual:** `0.00e+00`
- **Implied Volatility Round-Trip Recovery:** Call `0.20000000` / Put `0.20000000`
## Diagnostic Figures

Generated in `results/`:

1. `fig1_prices_vs_spot.png` — Call & Put prices vs. Spot $S$ against intrinsic value.
2. `fig2_greeks_vs_spot.png` — Delta and Gamma profiles across maturities.
3. `fig3_price_vs_volatility.png` — Option price monotonicity and Vega behavior vs. $\sigma$.
4. `fig4_mc_convergence.png` — Monte Carlo convergence and 95% confidence band vs. $N$.
5. `fig5_rmse_variance_reduction.png` — Multi-seed empirical RMSE: Standard MC vs. Antithetic Variates MC.
