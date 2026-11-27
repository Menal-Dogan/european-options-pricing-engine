"""Monte Carlo European option pricing under GBM with antithetic variates."""

from dataclasses import dataclass
from typing import Optional
import numpy as np
from scipy.stats import norm

from pricing import OptionType, validate_inputs


@dataclass(frozen=True)
class MCResult:
    price: float
    std_error: float
    ci_lower: float
    ci_upper: float
    sample_variance: float
    n_paths: int


def _payoff(S_T: np.ndarray, K: float, option_type: OptionType) -> np.ndarray:
    opt = option_type.lower()
    if opt == "call":
        return np.maximum(S_T - K, 0.0)
    if opt == "put":
        return np.maximum(K - S_T, 0.0)
    raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'.")


def mc_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: OptionType = "call",
    n_paths: int = 100_000,
    antithetic: bool = False,
    seed: Optional[int] = None,
) -> MCResult:
    """Price a European option via risk-neutral Monte Carlo simulation."""
    validate_inputs(S, K, T, r, sigma)
    if n_paths < 2:
        raise ValueError("n_paths must be at least 2.")

    rng = np.random.default_rng(seed)
    drift = (r - 0.5 * sigma**2) * T
    vol_sqrt_t = sigma * np.sqrt(T)
    df = np.exp(-r * T)
    z_975 = float(norm.ppf(0.975))

    if antithetic:
        if n_paths % 2 != 0:
            raise ValueError("n_paths must be even when antithetic=True.")
        half_n = n_paths // 2
        z = rng.standard_normal(half_n)
        s_pos = S * np.exp(drift + vol_sqrt_t * z)
        s_neg = S * np.exp(drift - vol_sqrt_t * z)
        # Pair-averaged discounted payoffs preserve i.i.d. structure across pairs
        disc_payoffs = 0.5 * df * (_payoff(s_pos, K, option_type) + _payoff(s_neg, K, option_type))
        eff_n = half_n
    else:
        z = rng.standard_normal(n_paths)
        s_t = S * np.exp(drift + vol_sqrt_t * z)
        disc_payoffs = df * _payoff(s_t, K, option_type)
        eff_n = n_paths

    price = float(np.mean(disc_payoffs))
    sample_var = float(np.var(disc_payoffs, ddof=1))
    std_err = float(np.sqrt(sample_var / eff_n))
    return MCResult(
        price=price,
        std_error=std_err,
        ci_lower=price - z_975 * std_err,
        ci_upper=price + z_975 * std_err,
        sample_variance=sample_var,
        n_paths=n_paths,
    )


def empirical_variance_reduction(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: OptionType = "call",
    n_paths: int = 100_000,
    seed: Optional[int] = None,
) -> tuple[MCResult, MCResult, float]:
    """Compare Standard MC vs Antithetic MC on identical path budget n_paths.

    Monotonicity note: Antithetic variates reduce variance when the payoff f(Z) is
    monotonic in Z, ensuring Cov(f(Z), f(-Z)) <= 0. European Calls/Puts are monotonic
    in S_T (and hence in Z), making them ideal candidates; non-monotonic payoffs (e.g.,
    butterflies or straddles) can yield zero or negative variance reduction.
    """
    std_res = mc_price(S, K, T, r, sigma, option_type, n_paths, antithetic=False, seed=seed)
    anti_res = mc_price(S, K, T, r, sigma, option_type, n_paths, antithetic=True, seed=seed)
    vrf = (std_res.std_error ** 2) / (anti_res.std_error ** 2)
    return std_res, anti_res, float(vrf)