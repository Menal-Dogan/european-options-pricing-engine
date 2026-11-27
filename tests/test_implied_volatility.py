import numpy as np
import pytest
from implied_volatility import implied_volatility, no_arbitrage_bounds
from pricing import bs_price


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("S,K,T,r,true_vol", [
    (100.0, 100.0, 1.0, 0.05, 0.20),
    (130.0, 100.0, 0.5, 0.03, 0.45),
    (75.0, 100.0, 2.0, 0.01, 0.12),
    (100.0, 100.0, 0.1, 0.05, 0.85),
])
def test_implied_volatility_recovery(option_type, S, K, T, r, true_vol):
    mkt_price = bs_price(S, K, T, r, true_vol, option_type)
    recovered = implied_volatility(float(mkt_price), S, K, T, r, option_type)
    assert np.isclose(recovered, true_vol, atol=1e-7)


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_arbitrage_violating_prices_raise(option_type):
    S, K, T, r = 100.0, 95.0, 1.0, 0.05
    lower, upper = no_arbitrage_bounds(S, K, T, r, option_type)

    with pytest.raises(ValueError):
        implied_volatility(lower, S, K, T, r, option_type)
    with pytest.raises(ValueError):
        implied_volatility(lower - 0.5, S, K, T, r, option_type)
    with pytest.raises(ValueError):
        implied_volatility(upper, S, K, T, r, option_type)
    with pytest.raises(ValueError):
        implied_volatility(upper + 1.0, S, K, T, r, option_type)