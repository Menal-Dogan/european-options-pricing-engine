"""Numerical experiments and publication-grade Matplotlib figures."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from greeks import bs_greeks
from monte_carlo import mc_price
from pricing import bs_price

plt.rcParams.update({
    "figure.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})


def run_all_experiments(output_dir: str = "results") -> None:
    """Generate and save all five diagnostic figures to output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    K, T, r, sigma = 100.0, 1.0, 0.05, 0.20
    spots = np.linspace(50.0, 150.0, 200)

    # Figure 1: Call and Put prices vs Spot S (with intrinsic value)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(spots, bs_price(spots, K, T, r, sigma, "call"), label="BS Call Price", lw=2)
    ax.plot(spots, bs_price(spots, K, T, r, sigma, "put"), label="BS Put Price", lw=2)
    ax.plot(spots, np.maximum(spots - K, 0.0), "--", color="tab:blue", alpha=0.6, label="Call Intrinsic")
    ax.plot(spots, np.maximum(K - spots, 0.0), "--", color="tab:orange", alpha=0.6, label="Put Intrinsic")
    ax.set(title=f"European Option Prices vs. Spot (K={K}, T={T}, r={r}, σ={sigma})",
           xlabel="Spot Price S", ylabel="Option Price")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig1_prices_vs_spot.png")
    plt.close(fig)

    # Figure 2: Delta and Gamma vs Spot S across maturities
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for mat in (0.1, 0.5, 1.0, 2.0):
        g = bs_greeks(spots, K, mat, r, sigma, "call")
        ax1.plot(spots, g["delta"], label=f"T={mat}")
        ax2.plot(spots, g["gamma"], label=f"T={mat}")
    ax1.set(title="Call Delta vs. Spot", xlabel="Spot Price S", ylabel="Delta (Δ)")
    ax2.set(title="Gamma vs. Spot", xlabel="Spot Price S", ylabel="Gamma (Γ)")
    ax1.legend()
    ax2.legend()
    fig.tight_layout()
    fig.savefig(out / "fig2_greeks_vs_spot.png")
    plt.close(fig)

    # Figure 3: Option Price vs Volatility sigma
    vols = np.linspace(0.01, 0.80, 200)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(vols, bs_price(100.0, K, T, r, vols, "call"), label="ATM Call", lw=2)
    ax.plot(vols, bs_price(100.0, K, T, r, vols, "put"), label="ATM Put", lw=2)
    ax.set(title=f"Option Price vs. Volatility (S=100, K={K}, T={T}, r={r})",
           xlabel="Volatility (σ)", ylabel="Option Price")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig3_price_vs_volatility.png")
    plt.close(fig)

    # Figure 4: MC Convergence and 95% CI vs N
    S0 = 100.0
    bs_call = float(bs_price(S0, K, T, r, sigma, "call"))
    n_grid = np.unique(np.geomspace(500, 200_000, 20, dtype=int))
    n_grid = np.where(n_grid % 2 == 0, n_grid, n_grid + 1)

    mc_means, ci_lo, ci_hi = [], [], []
    for n in n_grid:
        res = mc_price(S0, K, T, r, sigma, "call", n_paths=int(n), antithetic=False, seed=42)
        mc_means.append(res.price)
        ci_lo.append(res.ci_lower)
        ci_hi.append(res.ci_upper)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogx(n_grid, mc_means, "o-", ms=4, label="Standard MC Estimate")
    ax.fill_between(n_grid, ci_lo, ci_hi, alpha=0.2, label="95% Confidence Interval")
    ax.axhline(bs_call, color="crimson", ls="--", lw=1.8, label=f"Analytical BS ({bs_call:.4f})")
    ax.set(title="Monte Carlo Convergence & 95% CI vs. Simulation Count N",
           xlabel="Number of Paths N (log scale)", ylabel="Call Price")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig4_mc_convergence.png")
    plt.close(fig)

    # Figure 5: RMSE Comparison — Standard MC vs Antithetic Variates MC
    rmse_grid = np.array([1_000, 2_500, 5_000, 10_000, 25_000, 50_000, 100_000])
    n_trials = 30
    rmse_std, rmse_anti = [], []

    for n in rmse_grid:
        err_std = [
            mc_price(S0, K, T, r, sigma, "call", int(n), antithetic=False, seed=1000 + i).price - bs_call
            for i in range(n_trials)
        ]
        err_anti = [
            mc_price(S0, K, T, r, sigma, "call", int(n), antithetic=True, seed=1000 + i).price - bs_call
            for i in range(n_trials)
        ]
        rmse_std.append(np.sqrt(np.mean(np.square(err_std))))
        rmse_anti.append(np.sqrt(np.mean(np.square(err_anti))))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.loglog(rmse_grid, rmse_std, "o-", lw=2, label="Standard MC RMSE")
    ax.loglog(rmse_grid, rmse_anti, "s-", lw=2, label="Antithetic Variates MC RMSE")
    ref = rmse_std[0] * np.sqrt(rmse_grid[0] / rmse_grid)
    ax.loglog(rmse_grid, ref, ":", color="gray", label=r"Reference $O(N^{-1/2})$")
    ax.set(title=f"Empirical RMSE ({n_trials} Seeds): Standard vs. Antithetic MC",
           xlabel="Number of Paths N (log scale)", ylabel="RMSE (log scale)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig5_rmse_variance_reduction.png")
    plt.close(fig)