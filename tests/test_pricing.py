import numpy as np
import pytest
from pricing import bs_price


@pytest.mark.parametrize("S,K,T,r,sigma", [
    (100.0, 100.0, 1.0, 0.05, 0.20),
    (120.0, 90.0, 0.5, 0.02, 0.35),
    (80.0, 110.0, 2.0, 0.00, 0.15),
    (100.0, 100.0, 0.25, -0.01, 0.40),
])
def test_put_call_parity(S, K, T, r, sigma):
    c = bs_price(S, K, T, r, sigma, "call")
    p = bs_price(S, K, T, r, sigma, "put")
    rhs = S - K * np.exp(-r * T)
    assert np.isclose(c - p, rhs, atol=1e-12)


@pytest.mark.parametrize("S,K,T,r,sigma", [
    (100.0, 100.0, 1.0, 0.05, 0.20),
    (150.0, 100.0, 0.5, 0.03, 0.25),
    (60.0, 100.0, 1.5, 0.04, 0.30),
])
def test_no_arbitrage_bounds_and_positivity(S, K, T, r, sigma):
    df = np.exp(-r * T)
    c = bs_price(S, K, T, r, sigma, "call")
    p = bs_price(S, K, T, r, sigma, "put")
    assert max(S - K * df, 0.0) < c < S
    assert max(K * df - S, 0.0) < p < K * df


def test_vectorized_pricing_matches_scalar():
    spots = np.array([80.0, 100.0, 120.0])
    vec = bs_price(spots, 100.0, 1.0, 0.05, 0.20, "call")
    scalar = np.array([bs_price(s, 100.0, 1.0, 0.05, 0.20, "call") for s in spots])
    assert np.allclose(vec, scalar, atol=1e-12)


@pytest.mark.parametrize("kwargs", [
    {"S": -10.0, "K": 100.0, "T": 1.0, "r": 0.05, "sigma": 0.2},
    {"S": 100.0, "K": 0.0, "T": 1.0, "r": 0.05, "sigma": 0.2},
    {"S": 100.0, "K": 100.0, "T": 0.0, "r": 0.05, "sigma": 0.2},
    {"S": 100.0, "K": 100.0, "T": 1.0, "r": 0.05, "sigma": -0.1},
    {"S": 100.0, "K": 100.0, "T": 1.0, "r": np.nan, "sigma": 0.2},
])
def test_invalid_inputs_raise(kwargs):
    with pytest.raises(ValueError):
        bs_price(**kwargs)


def test_invalid_option_type_raises():
    with pytest.raises(ValueError):
        bs_price(100.0, 100.0, 1.0, 0.05, 0.2, "straddle")  # type: ignore[arg-type]