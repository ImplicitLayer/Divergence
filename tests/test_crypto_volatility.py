import math

import numpy as np
import pytest
from scipy.stats import norm

from divergence.crypto.volatility import (
    SVIFit, SVIParams, SVISurface, check_butterfly, delta_strike_on_smile,
    fit_svi, smile_quotes, strike_from_forward_delta, svi_butterfly_density,
)

TRUE = SVIParams(a=0.02, b=0.15, rho=-0.4, m=0.05, sigma=0.2)
K_GRID = np.linspace(-0.6, 0.6, 25)


def term_structure(T):
    """An arbitrage-free family: variance grows with T, smile flattens."""
    return SVIParams(a=0.20 * T, b=0.15 * math.sqrt(T), rho=-0.35, m=0.02, sigma=0.15 + 0.1 * math.sqrt(T))


class TestSVIParams:
    def test_total_variance_formula(self):
        x = 0.3 - TRUE.m
        expected = TRUE.a + TRUE.b * (TRUE.rho * x + math.sqrt(x * x + TRUE.sigma ** 2))
        assert float(TRUE.total_variance(0.3)) == pytest.approx(expected)

    def test_minimum_variance_is_the_true_minimum(self):
        k = np.linspace(-3, 3, 200001)
        assert TRUE.total_variance(k).min() == pytest.approx(TRUE.min_variance(), abs=1e-9)

    def test_implied_vol(self):
        T = 0.25
        assert float(TRUE.implied_vol(0.1, T)) == pytest.approx(math.sqrt(float(TRUE.total_variance(0.1)) / T))

    def test_derivatives_match_finite_differences(self):
        k, h = np.array([-0.4, 0.0, 0.3]), 1e-5
        w, w1, w2 = TRUE.derivatives(k)
        num1 = (TRUE.total_variance(k + h) - TRUE.total_variance(k - h)) / (2 * h)
        num2 = (TRUE.total_variance(k + h) - 2 * TRUE.total_variance(k) + TRUE.total_variance(k - h)) / h ** 2
        assert np.allclose(w1, num1, atol=1e-8) and np.allclose(w2, num2, atol=1e-4)
        assert np.allclose(w, TRUE.total_variance(k))

    @pytest.mark.parametrize("kwargs", [dict(b=-0.1), dict(rho=1.0), dict(rho=-1.0), dict(sigma=0.0)])
    def test_validation(self, kwargs):
        args = dict(a=0.02, b=0.15, rho=-0.4, m=0.0, sigma=0.2)
        args.update(kwargs)
        with pytest.raises(ValueError):
            SVIParams(**args)


class TestButterfly:
    def test_flat_smile_has_unit_density(self):
        flat = SVIParams(a=0.04, b=0.0, rho=0.0, m=0.0, sigma=0.1)
        assert np.allclose(svi_butterfly_density(flat, np.linspace(-1, 1, 11)), 1.0)

    def test_reasonable_smile_is_arbitrage_free(self):
        free, gmin = check_butterfly(TRUE)
        assert free and gmin > 0

    def test_steep_wing_slice_is_flagged(self):
        bad = SVIParams(a=0.0, b=2.0, rho=0.9, m=0.0, sigma=0.05)
        free, gmin = check_butterfly(bad)
        assert not free and gmin < -1

    def test_negative_variance_is_flagged(self):
        bad = SVIParams(a=-0.1, b=0.5, rho=0.95, m=0.0, sigma=0.02)
        free, gmin = check_butterfly(bad)
        assert not free and math.isnan(gmin)

    def test_density_is_the_second_strike_derivative_of_a_call(self):
        """g(k) >= 0 <=> positive risk-neutral density: check against numerical d2C/dK2."""
        from divergence.options.implied import black76
        T, F, h = 0.5, 100.0, 0.05
        def call(K):
            k = math.log(K / F)
            return black76(F, K, T, float(TRUE.implied_vol(k, T)), "call")
        for K in (80.0, 100.0, 125.0):
            density = (call(K + h) - 2 * call(K) + call(K - h)) / h ** 2
            assert density > 0
            assert svi_butterfly_density(TRUE, math.log(K / F)) > 0


class TestFit:
    def test_recovers_exact_parameters_from_clean_data(self):
        fit = fit_svi(K_GRID, TRUE.total_variance(K_GRID))
        assert isinstance(fit, SVIFit)
        for name in ("a", "b", "rho", "m", "sigma"):
            assert getattr(fit.params, name) == pytest.approx(getattr(TRUE, name), abs=1e-6)
        assert fit.rmse < 1e-10 and fit.butterfly_free and fit.n_points == 25

    def test_noisy_data_curve_is_recovered(self):
        rng = np.random.default_rng(1)
        w = TRUE.total_variance(K_GRID) * (1 + rng.normal(0, 0.01, K_GRID.size))
        fit = fit_svi(K_GRID, w)
        assert fit.rmse < 0.01 * float(w.mean())
        assert np.allclose(fit.params.total_variance(K_GRID), TRUE.total_variance(K_GRID), rtol=0.03)
        assert fit.butterfly_free

    def test_fit_never_has_negative_minimum_variance(self):
        rng = np.random.default_rng(5)
        for _ in range(5):
            w = TRUE.total_variance(K_GRID) * (1 + rng.normal(0, 0.05, K_GRID.size))
            assert fit_svi(K_GRID, w).params.min_variance() >= -1e-6

    def test_weights_pull_the_fit_towards_heavy_points(self):
        w = TRUE.total_variance(K_GRID).copy()
        w[12] *= 1.5                                           # one outlier at-the-money
        loose = fit_svi(K_GRID, w)
        heavy = np.ones_like(w)
        heavy[12] = 1000.0
        tight = fit_svi(K_GRID, w, weights=heavy)
        err = lambda f: abs(float(f.params.total_variance(K_GRID[12])) - w[12])
        assert err(tight) < err(loose)

    def test_robust_loss_resists_an_outlier(self):
        truth = TRUE.total_variance(K_GRID)
        w = truth.copy()
        w[20] *= 2.0                                           # one wild quote
        plain, robust = fit_svi(K_GRID, w), fit_svi(K_GRID, w, robust=True)
        away = lambda f: np.abs(np.delete(f.params.total_variance(K_GRID) - truth, 20)).max()
        assert away(robust) < away(plain) / 5
        assert away(robust) < 1e-3

    def test_robust_loss_does_not_change_a_clean_fit(self):
        w = TRUE.total_variance(K_GRID)
        a, b = fit_svi(K_GRID, w), fit_svi(K_GRID, w, robust=True)
        assert np.allclose(a.params.total_variance(K_GRID), b.params.total_variance(K_GRID), atol=1e-9)

    def test_deterministic_for_a_seed(self):
        w = TRUE.total_variance(K_GRID)
        assert fit_svi(K_GRID, w, seed=3).params == fit_svi(K_GRID, w, seed=3).params

    def test_nan_points_are_dropped(self):
        w = TRUE.total_variance(K_GRID).copy()
        w[3] = np.nan
        assert fit_svi(K_GRID, w).n_points == 24

    @pytest.mark.parametrize("k,w", [
        (np.linspace(-1, 1, 4), np.full(4, 0.1)),                   # too few points
        (np.linspace(-1, 1, 6), np.array([0.1, 0.1, 0.0, 0.1, 0.1, 0.1])),   # w must be positive
        (np.linspace(-1, 1, 6), np.full(5, 0.1)),                   # shape mismatch
    ])
    def test_invalid_input(self, k, w):
        with pytest.raises(ValueError):
            fit_svi(k, w)

    def test_non_positive_weights(self):
        with pytest.raises(ValueError):
            fit_svi(K_GRID, TRUE.total_variance(K_GRID), weights=np.zeros(25))


class TestSurface:
    def make(self):
        return SVISurface({T: term_structure(T) for T in (0.05, 0.15, 0.4, 1.0)})

    def test_nodes_are_reproduced_exactly(self):
        s = self.make()
        k = np.array([-0.3, 0.0, 0.3])
        assert np.allclose(s.total_variance(k, 0.4), term_structure(0.4).total_variance(k))

    def test_linear_in_total_variance_between_slices(self):
        s = self.make()
        k = np.array([-0.2, 0.1])
        lam = (0.25 - 0.15) / (0.4 - 0.15)
        expected = ((1 - lam) * term_structure(0.15).total_variance(k)
                    + lam * term_structure(0.4).total_variance(k))
        assert np.allclose(s.total_variance(k, 0.25), expected)

    def test_flat_vol_extrapolation(self):
        s = self.make()
        k = np.array([0.0, 0.2])
        assert np.allclose(s.implied_vol(k, 0.02), term_structure(0.05).implied_vol(k, 0.05))
        assert np.allclose(s.implied_vol(k, 3.0), term_structure(1.0).implied_vol(k, 1.0))

    def test_total_variance_increases_with_time(self):
        s = self.make()
        k = np.linspace(-1, 1, 21)
        ws = [s.total_variance(k, T) for T in np.linspace(0.02, 2.0, 40)]
        assert all(np.all(b >= a - 1e-12) for a, b in zip(ws, ws[1:]))

    def test_arbitrage_free_surface(self):
        s = self.make()
        assert s.calendar_violations() == [] and s.butterfly_violations() == []
        assert s.is_arbitrage_free()

    def test_calendar_violation_is_detected(self):
        low = SVIParams(0.01, 0.05, -0.2, 0.0, 0.2)
        high = SVIParams(0.05, 0.10, -0.2, 0.0, 0.2)
        s = SVISurface({0.25: high, 0.5: low})            # variance falls with maturity
        bad = s.calendar_violations()
        assert len(bad) == 1 and bad[0][0] == 0.25 and bad[0][1] == 0.5 and bad[0][4] < bad[0][3]
        assert not s.is_arbitrage_free()

    def test_butterfly_violation_is_detected(self):
        s = SVISurface({0.25: SVIParams(a=0.0, b=2.0, rho=0.9, m=0.0, sigma=0.05)})
        assert [t for t, _ in s.butterfly_violations()] == [0.25]

    def test_input_validation(self):
        with pytest.raises(ValueError):
            SVISurface({})
        with pytest.raises(ValueError):
            SVISurface({0.0: TRUE})
        with pytest.raises(ValueError):
            self.make().implied_vol(0.0, 0.0)

    def test_unsorted_input_is_sorted(self):
        s = SVISurface({1.0: term_structure(1.0), 0.1: term_structure(0.1)})
        assert list(s.times) == [0.1, 1.0]


class TestDeltaQuotes:
    @pytest.mark.parametrize("delta,kind", [(0.25, "call"), (0.5, "call"), (0.1, "call"),
                                            (-0.25, "put"), (-0.5, "put"), (-0.1, "put")])
    def test_strike_has_the_requested_delta(self, delta, kind):
        F, T, sigma = 40000.0, 0.25, 0.6
        K = strike_from_forward_delta(delta, F, T, sigma, kind)
        d1 = (math.log(F / K) + 0.5 * sigma ** 2 * T) / (sigma * math.sqrt(T))
        got = norm.cdf(d1) if kind == "call" else norm.cdf(d1) - 1
        assert got == pytest.approx(delta, abs=1e-12)

    def test_ordering_of_strikes(self):
        F = 100.0
        c25 = strike_from_forward_delta(0.25, F, 1, 0.5, "call")
        p25 = strike_from_forward_delta(-0.25, F, 1, 0.5, "put")
        assert p25 < F < c25
        assert strike_from_forward_delta(0.1, F, 1, 0.5, "call") > c25

    @pytest.mark.parametrize("delta,kind", [(1.2, "call"), (-0.2, "call"), (0.2, "put"), (0.0, "call")])
    def test_invalid_delta(self, delta, kind):
        with pytest.raises(ValueError):
            strike_from_forward_delta(delta, 100, 1, 0.3, kind)

    def test_smile_solver_reduces_to_closed_form_on_a_flat_smile(self):
        F, T, sigma = 100.0, 0.5, 0.45
        flat = lambda k: sigma
        assert delta_strike_on_smile(0.25, F, T, flat, "call") == pytest.approx(
            strike_from_forward_delta(0.25, F, T, sigma, "call"), rel=1e-9)
        assert delta_strike_on_smile(-0.25, F, T, flat, "put") == pytest.approx(
            strike_from_forward_delta(-0.25, F, T, sigma, "put"), rel=1e-9)

    def test_smile_solver_is_self_consistent_on_a_skewed_smile(self):
        F, T = 40000.0, 0.25
        vol = lambda k: float(TRUE.implied_vol(k, T))
        K = delta_strike_on_smile(0.25, F, T, vol, "call")
        s = vol(math.log(K / F))
        d1 = (math.log(F / K) + 0.5 * s * s * T) / (s * math.sqrt(T))
        assert norm.cdf(d1) == pytest.approx(0.25, abs=1e-9)

    def test_smile_quotes(self):
        F, T = 40000.0, 0.25
        q = smile_quotes(TRUE, F, T)
        assert q["risk_reversal"] < 0 < q["butterfly"]                 # rho < 0: puts richer
        assert q["put_strike"] < F < q["call_strike"]
        assert q["risk_reversal"] == pytest.approx(q["call_vol"] - q["put_vol"])
        assert q["butterfly"] == pytest.approx(0.5 * (q["call_vol"] + q["put_vol"]) - q["atm"])
        positive_skew = SVIParams(a=0.02, b=0.15, rho=0.4, m=0.05, sigma=0.2)
        assert smile_quotes(positive_skew, F, T)["risk_reversal"] > 0

    def test_flat_smile_has_no_risk_reversal_or_butterfly(self):
        q = smile_quotes(SVIParams(a=0.09, b=0.0, rho=0.0, m=0.0, sigma=0.1), 100.0, 1.0)
        assert q["risk_reversal"] == pytest.approx(0, abs=1e-12)
        assert q["butterfly"] == pytest.approx(0, abs=1e-12)
        assert q["atm"] == pytest.approx(0.3)


class TestCalendarCheckUsesQuotedRange:
    # The second slice is higher only within |k| < ~0.17 and has much flatter wings, so the slices cross there.
    STEEP = SVIParams(a=0.01, b=0.30, rho=0.0, m=0.0, sigma=0.2)
    FLAT = SVIParams(a=0.08, b=0.05, rho=0.0, m=0.0, sigma=0.2)

    def test_wing_only_crossing_is_found_on_a_wide_grid_but_not_inside_the_quoted_range(self):
        wide = SVISurface({0.1: self.STEEP, 0.2: self.FLAT})
        assert len(wide.calendar_violations()) == 1                       # default fixed grid: extrapolated wings
        quoted = SVISurface({0.1: self.STEEP, 0.2: self.FLAT},
                            k_ranges={0.1: (-0.1, 0.1), 0.2: (-0.1, 0.1)})
        assert quoted.calendar_violations() == []                         # market data never crosses
        assert len(quoted.calendar_violations(np.linspace(-1.5, 1.5, 301))) == 1     # explicit grid still honoured

    def test_crossing_inside_the_quoted_range_is_reported(self):
        s = SVISurface({0.1: self.STEEP, 0.2: self.FLAT}, k_ranges={0.1: (-0.8, 0.8), 0.2: (-0.8, 0.8)})
        (T1, T2, k, w1, w2), = s.calendar_violations()
        assert (T1, T2) == (0.1, 0.2) and abs(k) > 0.15 and w2 < w1

    def test_only_the_overlap_of_the_two_ranges_is_checked(self):
        s = SVISurface({0.1: self.STEEP, 0.2: self.FLAT}, k_ranges={0.1: (-0.8, -0.5), 0.2: (0.5, 0.8)})
        assert s.calendar_violations() == []                              # no common strikes: nothing to compare
