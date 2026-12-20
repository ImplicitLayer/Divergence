import math

import numpy as np
import pytest

from divergence.options.implied import (
    black76, black76_vega, implied_volatility, implied_volatility_bs,
)
from divergence.options.pricing import black_scholes


class TestBlack76:
    def test_equals_black_scholes_with_forward(self):
        S, K, T, r, q, sigma = 100, 95, 0.75, 0.04, 0.02, 0.3
        F = S * math.exp((r - q) * T)
        for kind in ("call", "put"):
            assert black76(F, K, T, sigma, kind, r) == pytest.approx(
                black_scholes(S, K, T, r, sigma, kind, q), abs=1e-10)

    def test_put_call_parity(self):
        F, K, T, r, s = 40000, 38000, 0.3, 0.03, 0.6
        diff = black76(F, K, T, s, "call", r) - black76(F, K, T, s, "put", r)
        assert diff == pytest.approx(math.exp(-r * T) * (F - K), rel=1e-12)

    def test_edges(self):
        assert black76(110, 100, 0, 0.3, "call") == 10
        assert black76(90, 100, 0, 0.3, "put") == 10
        assert black76(110, 100, 1, 0.0, "call", r=0.05) == pytest.approx(math.exp(-0.05) * 10)

    def test_vega_matches_finite_difference(self):
        F, K, T, s, r = 100, 105, 0.5, 0.4, 0.02
        h = 1e-5
        num = (black76(F, K, T, s + h, "call", r) - black76(F, K, T, s - h, "call", r)) / (2 * h)
        assert black76_vega(F, K, T, s, r) == pytest.approx(num, rel=1e-6)

    @pytest.mark.parametrize("kwargs", [dict(F=-1), dict(K=0), dict(T=-1), dict(sigma=-0.1)])
    def test_validation(self, kwargs):
        args = dict(F=100, K=100, T=1, sigma=0.2)
        args.update(kwargs)
        with pytest.raises(ValueError):
            black76(**args)


GRID = [(F, K, T, s, kind, r)
        for F in (100.0, 40000.0)
        for mny in (-0.8, -0.3, -0.05, 0.0, 0.05, 0.3, 0.8)
        for T in (0.02, 0.25, 2.0)
        for s in (0.1, 0.5, 1.5)
        for kind in ("call", "put")
        for r in (0.0, 0.04)
        for K in [F * math.exp(mny)]
        # keep only quotes whose price carries information about sigma
        if black76(F, K, T, s, "put" if K <= F else "call", r) > 1e-9 * F]


class TestImpliedVolatility:
    @pytest.mark.parametrize("F,K,T,s,kind,r", GRID)
    def test_round_trip(self, F, K, T, s, kind, r):
        price = black76(F, K, T, s, kind, r)
        assert implied_volatility(price, F, K, T, kind, r) == pytest.approx(s, rel=1e-6, abs=1e-8)

    def test_itm_and_otm_quotes_of_same_strike_agree(self):
        F, K, T, s, r = 100.0, 80.0, 0.5, 0.35, 0.03
        itm_call = black76(F, K, T, s, "call", r)
        otm_put = black76(F, K, T, s, "put", r)
        assert implied_volatility(itm_call, F, K, T, "call", r) == pytest.approx(
            implied_volatility(otm_put, F, K, T, "put", r), abs=1e-9)

    def test_black_scholes_wrapper_with_dividends(self):
        price = black_scholes(100, 95, 0.5, 0.03, 0.3, "put", q=0.02)
        assert implied_volatility_bs(price, 100, 95, 0.5, 0.03, "put", q=0.02) == pytest.approx(0.3, abs=1e-9)

    def test_deribit_example_from_ccxt_docs(self):
        """BTC-27SEP24-40000-C: mark 0.2168 BTC, forward 38992.71, exchange mark_iv 61.27%."""
        F, mark_btc, T = 38992.71, 0.2168, 0.8829734899
        iv = implied_volatility(mark_btc * F, F, 40000.0, T, "call")
        assert iv == pytest.approx(0.6127, abs=5e-4)

    def test_price_equal_to_intrinsic_gives_zero_vol(self):
        assert implied_volatility(20.0, 120.0, 100.0, 1.0, "call") == 0.0
        assert implied_volatility(0.0, 100.0, 120.0, 1.0, "call") == 0.0

    def test_no_arbitrage_violations(self):
        with pytest.raises(ValueError, match="intrinsic"):
            implied_volatility(15.0, 120.0, 100.0, 1.0, "call")
        with pytest.raises(ValueError, match="upper bound"):
            implied_volatility(120.0, 120.0, 100.0, 1.0, "call")
        with pytest.raises(ValueError):
            implied_volatility(100.0, 100.0, 100.0, 1.0, "put")      # put cannot be worth >= K

    def test_sigma_max(self):
        price = black76(100, 100, 1.0, 5.0, "call")
        assert implied_volatility(price, 100, 100, 1.0, "call") == pytest.approx(5.0, rel=1e-6)
        with pytest.raises(ValueError, match="sigma_max"):
            implied_volatility(price, 100, 100, 1.0, "call", sigma_max=2.0)

    def test_arrays_and_nan_mode(self):
        K = np.array([90.0, 100.0, 110.0])
        prices = np.array([black76(100, k, 1, 0.3, "call") for k in K])
        out = implied_volatility(prices, 100.0, K, 1.0, "call")
        assert out.shape == (3,) and np.allclose(out, 0.3, atol=1e-8)
        bad = implied_volatility(np.array([prices[0], 1000.0, prices[2]]), 100.0, K, 1.0, "call",
                                 errors="nan")
        assert np.isnan(bad[1]) and not np.isnan(bad[0]) and not np.isnan(bad[2])
        with pytest.raises(ValueError):
            implied_volatility(np.array([prices[0], 1000.0]), 100.0, K[:2], 1.0, "call")

    def test_mixed_option_types_in_one_call(self):
        price = [black76(100, 100, 1, 0.4, "call"), black76(100, 100, 1, 0.4, "put")]
        out = implied_volatility(price, 100, 100, 1, ["call", "put"])
        assert np.allclose(out, 0.4, atol=1e-9)

    def test_scalar_in_scalar_out(self):
        assert isinstance(implied_volatility(10.0, 100, 100, 1, "call"), float)

    @pytest.mark.parametrize("kwargs", [dict(T=0), dict(T=-1), dict(F=-5), dict(option_type="x")])
    def test_invalid_inputs(self, kwargs):
        args = dict(price=10.0, F=100.0, K=100.0, T=1.0, option_type="call")
        args.update(kwargs)
        with pytest.raises(ValueError):
            implied_volatility(**args)

    def test_errors_argument_validated(self):
        with pytest.raises(ValueError):
            implied_volatility(10.0, 100, 100, 1, "call", errors="ignore")
