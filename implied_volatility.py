"""Robust Black-Scholes implied volatility inversion via Brent's method."""

import numpy as np
from scipy.optimize import brentq

from pricing import OptionType, bs_price, validate_inputs


def no_arbitrage_bounds(
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: OptionType = "call",
) -> tuple[float, float]:
    """Return strict open-interval no-arbitrage price bounds (lower, upper) for T > 0."""
    df = float(np.exp(-r * T))
    opt = option_type.lower()
    if opt == "call":
        return max(S - K * df, 0.0), float(S)
    if opt == "put":
        return max(K * df - S, 0.0), float(K * df)
    raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'.")


def implied_volatility(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: OptionType = "call",
    vol_low: float = 1e-8,
    vol_high: float = 5.0,
    tol: float = 1e-8,
) -> float:
    """Invert Black-Scholes formula to find implied volatility via Brent's method."""
    validate_inputs(S, K, T, r, 0.2)
    if not np.isfinite(market_price):
        raise ValueError("market_price must be finite.")

    lower, upper = no_arbitrage_bounds(S, K, T, r, option_type)
    if market_price <= lower or market_price >= upper:
        raise ValueError(
            f"Market price {market_price:.6f} violates strict no-arbitrage bounds "
            f"({lower:.6f}, {upper:.6f}) for a European {option_type}."
        )

    def objective(sigma: float) -> float:
        return float(bs_price(S, K, T, r, sigma, option_type)) - market_price

    # Expand upper bracket dynamically for extreme deep-ITM/OTM high-vol quotes
    while objective(vol_high) < 0.0 and vol_high < 100.0:
        vol_high *= 2.0

    if objective(vol_low) > 0.0 or objective(vol_high) < 0.0:
        raise ValueError("Unable to bracket implied volatility within [1e-8, 100.0].")

    return float(brentq(objective, vol_low, vol_high, xtol=tol, rtol=tol))