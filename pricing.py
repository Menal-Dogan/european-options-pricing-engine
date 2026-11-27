"""Analytical Black-Scholes pricing for non-dividend-paying European options."""

from typing import Literal, Union
import numpy as np
from scipy.stats import norm

ArrayLike = Union[float, np.ndarray]
OptionType = Literal["call", "put"]


def validate_inputs(
    S: ArrayLike,
    K: ArrayLike,
    T: ArrayLike,
    r: ArrayLike,
    sigma: ArrayLike,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate and cast Black-Scholes parameters to float NumPy arrays."""
    S_arr, K_arr, T_arr, r_arr, sigma_arr = (
        np.asarray(x, dtype=float) for x in (S, K, T, r, sigma)
    )
    if np.any(S_arr <= 0) or np.any(K_arr <= 0):
        raise ValueError("Spot S and strike K must be strictly positive.")
    if np.any(T_arr <= 0) or np.any(sigma_arr <= 0):
        raise ValueError("Maturity T and volatility sigma must be strictly positive.")
    if not np.all(np.isfinite(r_arr)):
        raise ValueError("Risk-free rate r must be finite.")
    return S_arr, K_arr, T_arr, r_arr, sigma_arr


def _maybe_scalar(arr: np.ndarray) -> ArrayLike:
    return float(arr) if arr.ndim == 0 else arr


def d1_d2(
    S: ArrayLike,
    K: ArrayLike,
    T: ArrayLike,
    r: ArrayLike,
    sigma: ArrayLike,
) -> tuple[ArrayLike, ArrayLike]:
    """Compute Black-Scholes d1 and d2 terms."""
    S_a, K_a, T_a, r_a, sig_a = validate_inputs(S, K, T, r, sigma)
    vol_sqrt_t = sig_a * np.sqrt(T_a)
    d1 = (np.log(S_a / K_a) + (r_a + 0.5 * sig_a**2) * T_a) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return _maybe_scalar(d1), _maybe_scalar(d2)


def bs_price(
    S: ArrayLike,
    K: ArrayLike,
    T: ArrayLike,
    r: ArrayLike,
    sigma: ArrayLike,
    option_type: OptionType = "call",
) -> ArrayLike:
    """Compute analytical Black-Scholes European option price (no dividends)."""
    S_a, K_a, T_a, r_a, sig_a = validate_inputs(S, K, T, r, sigma)
    d1, d2 = d1_d2(S_a, K_a, T_a, r_a, sig_a)
    df = np.exp(-r_a * T_a)

    opt = option_type.lower()
    if opt == "call":
        price = S_a * norm.cdf(d1) - K_a * df * norm.cdf(d2)
    elif opt == "put":
        price = K_a * df * norm.cdf(-d2) - S_a * norm.cdf(-d1)
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'.")
    return _maybe_scalar(np.asarray(price))