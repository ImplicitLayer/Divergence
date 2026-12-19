import warnings

import numpy as np
import pandas as pd
import pytest

from divergence.performance import PerformanceAnalyzer


def make(returns, bench=None, **kw):
    return PerformanceAnalyzer(returns, bench, **kw)


class TestReturns:
    def test_cumulative_and_annualized(self):
        a = make([0.1, -0.1, 0.05])
        cum = a.calculate_cumulative_return()
        assert cum.iloc[-1] == pytest.approx(1.1 * 0.9 * 1.05 - 1)
        years = 3 / 252
        assert a.calculate_annualized_return() == pytest.approx((1.1 * 0.9 * 1.05) ** (1 / years) - 1)

    def test_periods_per_year(self):
        monthly = make([0.01] * 12, periods_per_year=12)
        assert monthly.calculate_annualized_return() == pytest.approx(1.01 ** 12 - 1)
        assert monthly.calculate_volatility() == pytest.approx(0, abs=1e-12)

    def test_volatility(self):
        r = np.array([0.01, -0.02, 0.015, 0.0, 0.005])
        assert make(r).calculate_volatility() == pytest.approx(r.std(ddof=1) * np.sqrt(252))


class TestDrawdown:
    def test_max_drawdown_simple_path(self):
        """Regression: the old formula gave -2.2 for this path."""
        a = make([0.10, -0.20, 0.05, 0.10])
        assert a.calculate_max_drawdown() == pytest.approx(0.88 / 1.10 - 1)

    def test_max_drawdown_from_the_start(self):
        """Regression: the old code returned -0.0 for an all-losing start."""
        a = make([-0.1, -0.1, 0.02])
        assert a.calculate_max_drawdown() == pytest.approx(0.81 - 1)

    def test_always_in_valid_range(self):
        rng = np.random.default_rng(0)
        a = make(rng.normal(0, 0.05, 500))
        assert -1 <= a.calculate_max_drawdown() <= 0

    def test_no_drawdown(self):
        a = make([0.01, 0.02, 0.0, 0.03])
        assert a.calculate_max_drawdown() == 0
        assert np.isnan(a.calculate_average_drawdown())

    def test_average_drawdown(self):
        a = make([0.10, -0.20, 0.05, 0.10])
        wealth = np.array([1.1, 0.88, 0.924, 1.0164])
        peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
        dd = wealth / peak - 1
        assert a.calculate_average_drawdown() == pytest.approx(dd[dd < 0].mean())


class TestRatios:
    def test_sharpe(self):
        r = np.array([0.01, 0.02, -0.005, 0.015, 0.0, 0.012])
        excess = r - 0.03 / 252
        expected = excess.mean() / excess.std(ddof=1) * np.sqrt(252)
        assert make(r).calculate_sharpe_ratio(risk_free_rate=0.03) == pytest.approx(expected)

    def test_sharpe_of_constant_returns_is_nan(self):
        assert np.isnan(make([0.01] * 10).calculate_sharpe_ratio())

    def test_sortino_uses_full_sample_downside_deviation(self):
        r = np.array([0.02, -0.01, 0.03, -0.02, 0.01])
        downside = np.sqrt(np.mean(np.minimum(r, 0) ** 2))
        expected = r.mean() / downside * np.sqrt(252)
        assert make(r).calculate_sortino_ratio() == pytest.approx(expected)

    def test_sortino_target_is_annual(self):
        r = np.array([0.02, -0.01, 0.03, -0.02, 0.01])
        target = 0.10 / 252
        downside = np.sqrt(np.mean(np.minimum(r - target, 0) ** 2))
        expected = (r.mean() - target) / downside * np.sqrt(252)
        assert make(r).calculate_sortino_ratio(target_return=0.10) == pytest.approx(expected)

    def test_constant_benchmark_gives_nan_beta_and_alpha(self):
        a = make([0.01, 0.02, 0.03], [0.01, 0.01, 0.01])
        assert np.isnan(a.calculate_beta())
        assert np.isnan(a.calculate_alpha())

    def test_identical_to_benchmark_information_ratio_is_nan(self):
        b = [0.01, -0.02, 0.03]
        assert np.isnan(make(b, b).calculate_information_ratio())

    def test_sortino_without_downside_is_nan(self):
        assert np.isnan(make([0.01, 0.02]).calculate_sortino_ratio())

    def test_sortino_consistent_with_sharpe_scaling(self):
        """Symmetric tiny losses: the two ratios should be of similar magnitude."""
        rng = np.random.default_rng(1)
        a = make(rng.normal(0.001, 0.01, 2000))
        assert a.calculate_sortino_ratio() == pytest.approx(a.calculate_sharpe_ratio() * np.sqrt(2), rel=0.25)


class TestBenchmarkRelative:
    @pytest.fixture
    def series(self):
        rng = np.random.default_rng(7)
        bench = rng.normal(0.0005, 0.01, 500)
        rf_p = 0.02 / 252
        true_alpha_p = 0.0002
        strat = rf_p + true_alpha_p + 1.3 * (bench - rf_p)       # exact CAPM relationship
        return strat, bench, true_alpha_p * 252

    def test_beta_recovers_true_value(self, series):
        strat, bench, _ = series
        assert make(strat, bench).calculate_beta() == pytest.approx(1.3, abs=1e-10)

    def test_alpha_is_jensens_alpha(self, series):
        strat, bench, true_alpha = series
        assert make(strat, bench).calculate_alpha(risk_free_rate=0.02) == pytest.approx(true_alpha, abs=1e-10)

    def test_alpha_of_the_benchmark_against_itself_is_zero(self):
        b = np.random.default_rng(3).normal(0, 0.01, 100)
        assert make(b, b).calculate_alpha() == pytest.approx(0, abs=1e-12)
        assert make(b, b).calculate_beta() == pytest.approx(1.0)

    def test_information_ratio(self):
        r = np.array([0.02, 0.01, -0.01, 0.03])
        b = np.array([0.01, 0.01, 0.0, 0.01])
        active = r - b
        assert make(r, b).calculate_information_ratio() == pytest.approx(
            active.mean() / active.std(ddof=1) * np.sqrt(252))

    def test_benchmark_required(self):
        a = make([0.01, 0.02])
        for f in (a.calculate_information_ratio, a.calculate_alpha, a.calculate_beta):
            with pytest.raises(ValueError, match="Benchmark"):
                f()

    def test_length_mismatch_rejected(self):
        with pytest.raises(ValueError):
            make([0.01, 0.02, 0.03], [0.01, 0.02])

    def test_index_is_ignored_not_misaligned(self):
        r = pd.Series([0.01, 0.02, 0.03], index=[10, 11, 12])
        b = pd.Series([0.01, 0.02, 0.04], index=[0, 1, 2])
        assert make(r, b).calculate_beta() == pytest.approx(make(r.values, b.values).calculate_beta())


class TestInputsAndSummary:
    @pytest.mark.parametrize("bad", [[], [0.01, float("nan")], [0.01, -1.0], [0.01, float("inf")]])
    def test_invalid_returns(self, bad):
        with pytest.raises(ValueError):
            make(bad)

    def test_summary_returns_dict_and_prints(self, capsys):
        a = make([0.01, -0.02, 0.03, 0.0], [0.0, 0.01, 0.02, -0.01])
        res = a.summary()
        out = capsys.readouterr().out
        assert "Sharpe Ratio" in out and "Beta" in out
        assert {"Cumulative Return", "Maximum Drawdown", "Information Ratio", "Alpha", "Beta"} <= set(res)

    def test_summary_quiet_and_without_benchmark(self, capsys):
        res = make([0.01, -0.02, 0.03]).summary(verbose=False)
        assert capsys.readouterr().out == ""
        assert "Alpha" not in res


def test_misspelled_package_still_importable_but_warns():
    import importlib
    import sys
    sys.modules.pop("divergence.perfomance", None)
    with pytest.warns(DeprecationWarning):
        old = importlib.import_module("divergence.perfomance")
    assert old.PerformanceAnalyzer is PerformanceAnalyzer
    from divergence.perfomance.performance import PerformanceAnalyzer as P2
    assert P2 is PerformanceAnalyzer
