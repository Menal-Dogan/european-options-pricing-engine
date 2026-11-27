import numpy as np
import pytest
from greeks import bs_greeks
from pricing import bs_price


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("S,K,T,r,sigma", [
    (100.0, 100.0, 1.0, 0.05, 0.20),
    (115.0, 95.0, 0.5, 0.03, 0.30),
    (85.0, 105.0, 1.5, 0.02, 0.25),
])
def test_greeks_match_central_finite_differences(option_type, S, K, T, r, sigma):
    g = bs_greeks(S, K, T, r, sigma, option_type)

    eps_s = 1e-4 * S
    eps_v = 1e-5
    eps_t = 1e-5
    eps_r = 1e-5

    c_up = bs_price(S + eps_s, K, T, r, sigma, option_type)
    c_dn = bs_price(S - eps_s, K, T, r, sigma, option_type)
    c_0 = bs_price(S, K, T, r, sigma, option_type)

    fd_delta = (c_up - c_dn) / (2.0 * eps_s)
    fd_gamma = (c_up - 2.0 * c_0 + c_dn) / (eps_s ** 2)
    fd_vega = (bs_price(S, K, T, r, sigma + eps_v, option_type)
               - bs_price(S, K, T, r, sigma - eps_v, option_type)) / (2.0 * eps_v)
    fd_theta = -(bs_price(S, K, T + eps_t, r, sigma, option_type)
                 - bs_price(S, K, T - eps_t, r, sigma, option_type)) / (2.0 * eps_t)
    fd_rho = (bs_price(S, K, T, r + eps_r, sigma, option_type)
              - bs_price(S, K, T, r - eps_r, sigma, option_type)) / (2.0 * eps_r)

    assert np.isclose(g["delta"], fd_delta, rtol=1e-6, atol=1e-6)
    assert np.isclose(g["gamma"], fd_gamma, rtol=1e-5, atol=1e-6)
    assert np.isclose(g["vega"], fd_vega, rtol=1e-6, atol=1e-6)
    assert np.isclose(g["theta"], fd_theta, rtol=1e-6, atol=1e-6)
    assert np.isclose(g["rho"], fd_rho, rtol=1e-6, atol=1e-6)


def test_greeks_put_call_parity_relations():
    S, K, T, r, sigma = 105.0, 100.0, 0.75, 0.04, 0.22
    gc = bs_greeks(S, K, T, r, sigma, "call")
    gp = bs_greeks(S, K, T, r, sigma, "put")
    df = np.exp(-r * T)

    assert np.isclose(gc["delta"] - gp["delta"], 1.0, atol=1e-12)
    assert np.isclose(gc["gamma"], gp["gamma"], atol=1e-12)
    assert np.isclose(gc["vega"], gp["vega"], atol=1e-12)
    assert np.isclose(gc["theta"] - gp["theta"], -r * K * df, atol=1e-12)
    assert np.isclose(gc["rho"] - gp["rho"], K * T * df, atol=1e-12)