"""Analytical Black-Scholes Greeks for European options (no dividends)."""

import numpy as np
from scipy.stats import norm

from pricing import ArrayLike, OptionType, _maybe_scalar, d1_d2, validate_inputs


def bs_greeks(
    S: ArrayLike,
    K: ArrayLike,
    T: ArrayLike,
    r: ArrayLike,
    sigma: ArrayLike,
    option_type: OptionType = "call",
) -> dict[str, ArrayLike]:
    """Compute analytical Black-Scholes Greeks.

    Conventions & Units:
    - delta: dV / dS (dimensionless).
    - gamma: d^2V / dS^2 (per unit^2 change in S).
    - vega:  dV / dsigma (per 1.00 = 100% volatility; divide by 100 for +1% vol).
    - theta: dV / dt = -dV / dT (annualized; divide by 365 for calendar daily theta).
    - rho:   dV / dr (per 1.00 = 100% rate; divide by 100 for +100 bps).
    """
    S_a, K_a, T_a, r_a, sig_a = validate_inputs(S, K, T, r, sigma)
    d1, d2 = d1_d2(S_a, K_a, T_a, r_a, sig_a)

    sqrt_t = np.sqrt(T_a)
    pdf_d1 = norm.pdf(d1)
    df = np.exp(-r_a * T_a)

    gamma = pdf_d1 / (S_a * sig_a * sqrt_t)
    vega = S_a * pdf_d1 * sqrt_t
    theta_common = -(S_a * pdf_d1 * sig_a) / (2.0 * sqrt_t)

    opt = option_type.lower()
    if opt == "call":
        delta = norm.cdf(d1)
        theta = theta_common - r_a * K_a * df * norm.cdf(d2)
        rho = K_a * T_a * df * norm.cdf(d2)
    elif opt == "put":
        delta = norm.cdf(d1) - 1.0
        theta = theta_common + r_a * K_a * df * norm.cdf(-d2)
        rho = -K_a * T_a * df * norm.cdf(-d2)
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'.")

    return {
        "delta": _maybe_scalar(np.asarray(delta)),
        "gamma": _maybe_scalar(np.asarray(gamma)),
        "vega": _maybe_scalar(np.asarray(vega)),
        "theta": _maybe_scalar(np.asarray(theta)),
        "rho": _maybe_scalar(np.asarray(rho)),
    }