"""CLI entry point: prints analytical/numerical benchmarks and generates figures."""

from experiments import run_all_experiments
from greeks import bs_greeks
from implied_volatility import implied_volatility
from monte_carlo import empirical_variance_reduction
from pricing import bs_price
import math


def main() -> None:
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20
    n_paths = 100_000
    seed = 42

    call_bs = float(bs_price(S, K, T, r, sigma, "call"))
    put_bs = float(bs_price(S, K, T, r, sigma, "put"))
    call_greeks = bs_greeks(S, K, T, r, sigma, "call")
    put_greeks = bs_greeks(S, K, T, r, sigma, "put")

    print("=== Black-Scholes Analytical Benchmark ===")
    print(f"Params: S={S}, K={K}, T={T}, r={r}, sigma={sigma}")
    print(f"Call Price: {call_bs:.6f} | Put Price: {put_bs:.6f}")
    print(f"Put-Call Parity Residual (C - P - (S - K*exp(-rT))): "
          f"{abs((call_bs - put_bs) - (S - K * math.exp(-r * T))):.2e}")

    print("\n=== Analytical Greeks (Call / Put) ===")
    for name in ("delta", "gamma", "vega", "theta", "rho"):
        print(f"{name.capitalize():<6}: Call = {call_greeks[name]:>9.6f} | Put = {put_greeks[name]:>9.6f}")

    print(f"\n=== Monte Carlo vs Antithetic Variates (N={n_paths:,}, seed={seed}) ===")
    for opt in ("call", "put"):
        std_res, anti_res, vrf = empirical_variance_reduction(S, K, T, r, sigma, opt, n_paths, seed)
        print(f"[{opt.upper()}] Standard MC  : {std_res.price:.6f} ± {std_res.ci_upper * std_res.std_error:.6f} "
              f"(SE={std_res.std_error:.6f})")
        print(f"[{opt.upper()}] Antithetic MC: {anti_res.price:.6f} ± {std_res.ci_upper * anti_res.std_error:.6f} "
              f"(SE={anti_res.std_error:.6f}) | VRF={vrf:.2f}x")

    iv_call = implied_volatility(call_bs, S, K, T, r, "call")
    iv_put = implied_volatility(put_bs, S, K, T, r, "put")
    print("\n=== Implied Volatility Recovery ===")
    print(f"True sigma: {sigma:.6f} | Call IV: {iv_call:.8f} | Put IV: {iv_put:.8f}")

    run_all_experiments("results")
    print("\nSaved 5 figures to ./results/")


if __name__ == "__main__":
    main()
