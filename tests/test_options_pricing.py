import math

import numpy as np
import pytest

from divergence.options.pricing import (
    binomial_tree, black_scholes, local_volatility, monte_carlo,
    stochastic_volatility, surface_volatility_price,
)

# Textbook reference values for S=K=100, T=1, r=5%, sigma=20%.
BS_CALL, BS_PUT = 10.450583572185565, 5.573526022256971


class TestBlackScholes:
    def test_reference_values(self, base):
        assert black_scholes(**base, option_type="call") == pytest.approx(BS_CALL, abs=1e-9)
        assert black_scholes(**base, option_type="put") == pytest.approx(BS_PUT, abs=1e-9)
        assert BS_CALL == pytest.approx(10.4506, abs=1e-4)      # Hull / textbook value

    @pytest.mark.parametrize("S,K,T,r,sigma,q", [
        (100, 90, 0.5, 0.03, 0.25, 0.0), (80, 100, 2.0, 0.01, 0.4, 0.02),
        (100, 100, 0.1, 0.08, 0.1, 0.0), (120, 100, 1.5, -0.01, 0.3, 0.03),
    ])
    def test_put_call_parity(self, S, K, T, r, sigma, q):
        c = black_scholes(S, K, T, r, sigma, "call", q)
        p = black_scholes(S, K, T, r, sigma, "put", q)
        assert c - p == pytest.approx(S * math.exp(-q * T) - K * math.exp(-r * T), abs=1e-10)

    def test_option_type_case_insensitive_and_validated(self, base):
        assert black_scholes(**base, option_type="CALL") == pytest.approx(BS_CALL)
        with pytest.raises(ValueError):
            black_scholes(**base, option_type="straddle")

    def test_expiry_returns_intrinsic(self):
        assert black_scholes(110, 100, 0, 0.05, 0.2, "call") == 10
        assert black_scholes(90, 100, 0, 0.05, 0.2, "put") == 10
        assert black_scholes(90, 100, 0, 0.05, 0.2, "call") == 0

    def test_zero_vol_is_discounted_forward_intrinsic(self):
        expected = 100 - 90 * math.exp(-0.05)
        assert black_scholes(100, 90, 1, 0.05, 0.0, "call") == pytest.approx(expected)
        assert black_scholes(100, 90, 1, 0.05, 0.0, "put") == 0.0

    def test_monotonic_in_vol(self, base):
        prices = [black_scholes(**{**base, "sigma": s}) for s in (0.1, 0.2, 0.3, 0.4)]
        assert prices == sorted(prices)

    @pytest.mark.parametrize("kwargs", [
        dict(S=-1), dict(K=0), dict(T=-0.1), dict(sigma=-0.2), dict(S=float("nan")),
        dict(r=float("inf")),
    ])
    def test_invalid_inputs(self, base, kwargs):
        with pytest.raises(ValueError):
            black_scholes(**{**base, **kwargs})


class TestBinomialTree:
    def test_call_converges_to_black_scholes(self, base):
        assert binomial_tree(**base, N=1000, option_type="call") == pytest.approx(BS_CALL, abs=0.01)

    def test_put_converges_to_black_scholes(self, base):
        """Regression: the old implementation returned 89.55 for this put."""
        price = binomial_tree(**base, N=1000, option_type="put")
        assert price == pytest.approx(BS_PUT, abs=0.01)

    def test_put_call_parity_holds_in_tree(self, base):
        c = binomial_tree(**base, N=400, option_type="call")
        p = binomial_tree(**base, N=400, option_type="put")
        assert c - p == pytest.approx(100 - 100 * math.exp(-0.05), abs=1e-8)

    def test_error_shrinks_with_steps(self, base):
        errors = [abs(binomial_tree(**base, N=n, option_type="put") - BS_PUT) for n in (25, 100, 800)]
        assert errors[0] > errors[2]

    def test_dividends(self):
        bs = black_scholes(100, 95, 1, 0.04, 0.25, "call", q=0.03)
        assert binomial_tree(100, 95, 1, 0.04, 0.25, 1000, "call", q=0.03) == pytest.approx(bs, abs=0.02)

    def test_american_put_value_and_early_exercise_premium(self, base):
        american = binomial_tree(**base, N=1000, option_type="put", american=True)
        european = binomial_tree(**base, N=1000, option_type="put")
        assert american == pytest.approx(6.09, abs=0.02)        # well-known benchmark ~6.09
        assert american > european

    def test_american_call_without_dividends_equals_european(self, base):
        a = binomial_tree(**base, N=300, option_type="call", american=True)
        e = binomial_tree(**base, N=300, option_type="call")
        assert a == pytest.approx(e, abs=1e-9)

    def test_deep_itm_american_put_is_at_least_intrinsic(self):
        assert binomial_tree(50, 100, 1, 0.05, 0.2, 200, "put", american=True) >= 50 - 1e-9

    @pytest.mark.parametrize("N", [0, -5, 2.5])
    def test_invalid_steps(self, base, N):
        with pytest.raises(ValueError):
            binomial_tree(**base, N=N)

    def test_probability_out_of_range_raises(self):
        with pytest.raises(ValueError):
            binomial_tree(100, 100, 1, 2.0, 0.01, 2)

    def test_expiry(self):
        assert binomial_tree(90, 100, 0, 0.05, 0.2, 10, "put") == 10


class TestMonteCarlo:
    def test_within_statistical_error_of_black_scholes(self, base):
        price, se = monte_carlo(**base, num_simulations=200_000, seed=7, return_std_error=True)
        assert abs(price - BS_CALL) < 4 * se
        assert 0 < se < 0.05

    def test_put_within_statistical_error(self, base):
        price, se = monte_carlo(**base, num_simulations=200_000, seed=11,
                                option_type="put", return_std_error=True)
        assert abs(price - BS_PUT) < 4 * se

    def test_reproducible_with_seed_and_varies_without(self, base):
        a = monte_carlo(**base, seed=3)
        assert a == monte_carlo(**base, seed=3)
        assert a != monte_carlo(**base, seed=4)

    def test_does_not_touch_global_numpy_seed(self, base):
        np.random.seed(123)
        expected = np.random.random()
        np.random.seed(123)
        monte_carlo(**base, seed=1)
        assert np.random.random() == expected

    def test_antithetic_reduces_error(self, base):
        _, se_plain = monte_carlo(**base, num_simulations=100_000, seed=5,
                                  antithetic=False, return_std_error=True)
        _, se_anti = monte_carlo(**base, num_simulations=100_000, seed=5,
                                 antithetic=True, return_std_error=True)
        assert se_anti < se_plain

    def test_dividends(self):
        bs = black_scholes(100, 100, 1, 0.05, 0.2, "call", q=0.04)
        price, se = monte_carlo(100, 100, 1, 0.05, 0.2, 200_000, q=0.04, seed=2, return_std_error=True)
        assert abs(price - bs) < 4 * se

    def test_expiry_and_validation(self, base):
        assert monte_carlo(110, 100, 0, 0.05, 0.2, 10) == 10
        with pytest.raises(ValueError):
            monte_carlo(**base, num_simulations=1)


class TestHeston:
    P = dict(S=100, K=100, T=1.0, r=0.05, v0=0.04, kappa=2.0, theta=0.04)

    def test_reduces_to_black_scholes_when_vol_of_vol_vanishes(self):
        price = stochastic_volatility(**self.P, sigma=1e-3, rho=0.0)
        assert price == pytest.approx(BS_CALL, abs=1e-3)

    @pytest.mark.parametrize("rho", [-0.7, 0.0, 0.5])
    def test_put_call_parity(self, rho):
        c = stochastic_volatility(**self.P, sigma=0.5, rho=rho, option_type="call")
        p = stochastic_volatility(**self.P, sigma=0.5, rho=rho, option_type="put")
        assert c - p == pytest.approx(100 - 100 * math.exp(-0.05), abs=1e-6)

    def test_matches_monte_carlo(self):
        """Independent full-truncation Euler simulation of the Heston SDE."""
        rng = np.random.default_rng(42)
        n_paths, n_steps = 200_000, 200
        dt = self.P["T"] / n_steps
        kappa, theta, xi, rho, r = 2.0, 0.04, 0.5, -0.7, 0.05
        v = np.full(n_paths, 0.04)
        x = np.full(n_paths, math.log(100.0))
        for _ in range(n_steps):
            z1 = rng.standard_normal(n_paths)
            z2 = rho * z1 + math.sqrt(1 - rho ** 2) * rng.standard_normal(n_paths)
            vp = np.maximum(v, 0.0)
            x += (r - 0.5 * vp) * dt + np.sqrt(vp * dt) * z1
            v += kappa * (theta - vp) * dt + xi * np.sqrt(vp * dt) * z2
        payoff = np.maximum(np.exp(x) - 100.0, 0.0)
        mc = math.exp(-r * self.P["T"]) * payoff.mean()
        se = math.exp(-r * self.P["T"]) * payoff.std() / math.sqrt(n_paths)
        analytic = stochastic_volatility(**self.P, sigma=xi, rho=rho)
        assert abs(analytic - mc) < 4 * se + 0.05      # +0.05 for Euler discretisation bias

    def test_negative_correlation_skews_otm_put_up(self):
        flat = stochastic_volatility(**{**self.P, "K": 80}, sigma=0.5, rho=0.0, option_type="put")
        skew = stochastic_volatility(**{**self.P, "K": 80}, sigma=0.5, rho=-0.8, option_type="put")
        assert skew > flat

    def test_deterministic(self):
        a = stochastic_volatility(**self.P, sigma=0.4, rho=-0.5)
        assert a == stochastic_volatility(**self.P, sigma=0.4, rho=-0.5)

    @pytest.mark.parametrize("kwargs", [dict(rho=1.5), dict(sigma=0.0), dict(kappa=-1), dict(v0=-0.1)])
    def test_invalid(self, kwargs):
        args = {**self.P, "sigma": 0.5, "rho": 0.0, **kwargs}
        with pytest.raises(ValueError):
            stochastic_volatility(**args)

    def test_expiry(self):
        assert stochastic_volatility(**{**self.P, "T": 0}, sigma=0.5) == 0.0


class _Surface:
    def get_volatility(self, strike, expiry):
        return 0.1 + 0.001 * abs(strike - 100)


class TestSurfacePricing:
    def test_uses_strike_not_spot(self):
        surf = _Surface()
        price = surface_volatility_price(100, 120, 1, 0.05, surf, "call")
        assert price == pytest.approx(black_scholes(100, 120, 1, 0.05, 0.12, "call"))

    def test_deprecated_alias_warns_and_agrees(self):
        with pytest.warns(DeprecationWarning):
            old = local_volatility(100, 120, 1, 0.05, _Surface(), "call")
        assert old == pytest.approx(surface_volatility_price(100, 120, 1, 0.05, _Surface(), "call"))
