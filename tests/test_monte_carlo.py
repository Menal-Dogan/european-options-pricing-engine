import pytest
from monte_carlo import empirical_variance_reduction, mc_price
from pricing import bs_price


@pytest.mark.parametrize("seed", [0, 7, 42, 123, 999])
@pytest.mark.parametrize("option_type", ["call", "put"])
def test_mc_within_confidence_tolerance(seed, option_type):
    S, K, T, r, sigma = 100.0, 105.0, 1.0, 0.05, 0.20
    analytical = bs_price(S, K, T, r, sigma, option_type)
    res = mc_price(S, K, T, r, sigma, option_type, n_paths=100_000, antithetic=False, seed=seed)
    # 3.5-sigma bound prevents flaky failures across arbitrary seeds while tightly testing unbiasedness
    assert abs(res.price - analytical) < 3.5 * res.std_error


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_antithetic_variance_reduction_and_unbiasedness(option_type):
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.25
    analytical = bs_price(S, K, T, r, sigma, option_type)
    std_res, anti_res, vrf = empirical_variance_reduction(
        S, K, T, r, sigma, option_type, n_paths=100_000, seed=42
    )
    assert vrf > 1.5
    assert abs(anti_res.price - analytical) < 3.5 * anti_res.std_error
    assert anti_res.std_error < std_res.std_error


def test_mc_invalid_paths_raise():
    with pytest.raises(ValueError):
        mc_price(100.0, 100.0, 1.0, 0.05, 0.2, n_paths=1)
    with pytest.raises(ValueError):
        mc_price(100.0, 100.0, 1.0, 0.05, 0.2, n_paths=101, antithetic=True)