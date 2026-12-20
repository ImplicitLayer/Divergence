import math

import numpy as np
import pytest

from divergence.crypto.perps import (
    annualize_funding, annualized_futures_basis, basis, binance_funding_rate,
    breakeven_funding_periods, carry_trade_pnl, cross_exchange_funding_edge,
    funding_pnl, funding_statistics, implied_carry_rate, normalize_funding,
    perp_fair_price, premium_index,
)
from divergence.futures.pricing import calculate_forward_price


class TestFundingConversions:
    def test_normalize_is_linear_in_interval(self):
        assert normalize_funding(0.0001, 4, 8) == pytest.approx(0.0002)
        assert normalize_funding(0.0004, 8, 1) == pytest.approx(0.00005)
        assert normalize_funding(0.0003, 8) == pytest.approx(0.0003)

    def test_annualize_simple_and_compounded(self):
        assert annualize_funding(0.0001) == pytest.approx(0.0001 * 1095)
        assert annualize_funding(0.0001, 1.0) == pytest.approx(0.0001 * 8760)
        assert annualize_funding(0.0001, 8, compounded=True) == pytest.approx(1.0001 ** 1095 - 1)
        assert annualize_funding(0.0001, 8, compounded=True) > annualize_funding(0.0001, 8)

    def test_validation(self):
        with pytest.raises(ValueError):
            annualize_funding(0.0001, 0)
        with pytest.raises(ValueError):
            annualize_funding(-1.5, 8, compounded=True)


class TestBasis:
    def test_basis(self):
        assert basis(101, 100) == pytest.approx(0.01)
        assert basis(99, 100) == pytest.approx(-0.01)

    def test_annualized_basis(self):
        assert annualized_futures_basis(102, 100, 73) == pytest.approx(0.02 * 365 / 73)
        assert annualized_futures_basis(102, 100, 73, compounded=True) == pytest.approx(1.02 ** 5 - 1)

    def test_implied_carry_rate_inverts_the_forward_formula(self):
        F = calculate_forward_price(30000, 0.07, 0.5)
        assert implied_carry_rate(F, 30000, 0.5) == pytest.approx(0.07)

    @pytest.mark.parametrize("call", [lambda: basis(-1, 100), lambda: annualized_futures_basis(100, 100, 0),
                                      lambda: implied_carry_rate(100, 100, 0)])
    def test_validation(self, call):
        with pytest.raises(ValueError):
            call()


class TestFundingFormula:
    def test_premium_index(self):
        assert premium_index(100, 99.9, 100.1) == 0.0                    # index inside the book
        assert premium_index(100, 100.2, 100.4) == pytest.approx(0.002)  # bid above index
        assert premium_index(100, 99.5, 99.8) == pytest.approx(-0.002)   # ask below index

    def test_baseline_when_premium_is_small(self):
        assert binance_funding_rate(0.0002) == pytest.approx(0.0001)     # |I-P| < clamp -> F = I
        assert binance_funding_rate(0.0) == pytest.approx(0.0001)
        assert binance_funding_rate(-0.0003) == pytest.approx(0.0001)

    def test_clamped_when_premium_is_large(self):
        assert binance_funding_rate(0.002) == pytest.approx(0.002 - 0.0005)
        assert binance_funding_rate(-0.002) == pytest.approx(-0.002 + 0.0005)

    def test_custom_parameters(self):
        assert binance_funding_rate(0.01, interest_rate=0.0003, clamp=0.001) == pytest.approx(0.01 - 0.001)

    def test_perp_fair_price(self):
        assert perp_fair_price(100, 0.0001, 4, 8) == pytest.approx(100 * (1 + 0.00005))
        assert perp_fair_price(100, 0.0001, 0) == 100
        with pytest.raises(ValueError):
            perp_fair_price(100, 0.0001, 9, 8)


class TestCarry:
    def test_funding_pnl_signs(self):
        rates = [0.0001, 0.0002, -0.00005]
        assert funding_pnl(rates, 10_000, "short") == pytest.approx(0.00025 * 10_000)
        assert funding_pnl(rates, 10_000, "long") == pytest.approx(-0.00025 * 10_000)
        with pytest.raises(ValueError):
            funding_pnl(rates, 10_000, "flat")

    def test_carry_trade_hand_calculation(self):
        r = carry_trade_pnl(100, 101, 110, 111, [0.0001] * 3, 10_000, fee_spot=0.001, fee_perp=0.0005)
        assert r["spot_pnl"] == pytest.approx(1000)
        assert r["perp_pnl"] == pytest.approx(-1000)
        assert r["basis_pnl"] == pytest.approx(0, abs=1e-9)
        assert r["funding"] == pytest.approx(3 * 0.0001 * 100 * 101)
        assert r["fees"] == pytest.approx(0.001 * 100 * 210 + 0.0005 * 100 * 212)
        assert r["net"] == pytest.approx(r["funding"] - r["fees"])
        assert r["capital"] == pytest.approx(10_000 + 100 * 101)
        assert r["return_on_capital"] == pytest.approx(r["net"] / r["capital"])

    def test_position_is_delta_neutral_and_captures_convergence(self):
        """Long spot / short perp: P&L ignores the price level, only basis change matters."""
        a = carry_trade_pnl(100, 102, 150, 150, [], 10_000)
        b = carry_trade_pnl(100, 102, 60, 60, [], 10_000)
        assert a["net"] == pytest.approx(b["net"]) == pytest.approx(100 * (102 - 100))

    def test_leverage_reduces_capital(self):
        full = carry_trade_pnl(100, 100, 100, 100, [0.0001], 10_000, perp_leverage=1)
        lev = carry_trade_pnl(100, 100, 100, 100, [0.0001], 10_000, perp_leverage=5)
        assert lev["net"] == full["net"]
        assert lev["return_on_capital"] > full["return_on_capital"]

    def test_breakeven_periods(self):
        assert breakeven_funding_periods(0.0001, 0.002) == pytest.approx(20)
        assert breakeven_funding_periods(0.0001, 0.002, entry_basis=0.001) == pytest.approx(10)
        assert breakeven_funding_periods(0.0001, 0.002, entry_basis=0.003) == 0
        assert breakeven_funding_periods(-0.0001, 0.002) == math.inf
        assert breakeven_funding_periods(0.0, 0.002) == math.inf


class TestCrossExchange:
    def test_short_the_higher_funding_venue(self):
        r = cross_exchange_funding_edge(0.0003, 8, 0.0001, 8, round_trip_fee=0.0004, hold_hours=24)
        assert r["short_exchange"] == "a" and r["long_exchange"] == "b"
        assert r["spread_per_8h"] == pytest.approx(0.0002)
        assert r["gross_return"] == pytest.approx(0.0006)
        assert r["net_return"] == pytest.approx(0.0002)
        assert r["net_apr"] == pytest.approx(0.0002 * 365)

    def test_symmetric_in_direction(self):
        r = cross_exchange_funding_edge(0.0001, 8, 0.0003, 8)
        assert r["short_exchange"] == "b" and r["spread_per_8h"] == pytest.approx(0.0002)

    def test_different_intervals_are_normalised(self):
        r = cross_exchange_funding_edge(0.0001, 1, 0.0004, 8)          # 1h 0.01% == 8h 0.08%
        assert r["short_exchange"] == "a"
        assert r["spread_per_8h"] == pytest.approx(0.0004)

    def test_fees_can_make_it_negative(self):
        r = cross_exchange_funding_edge(0.0002, 8, 0.0001, 8, round_trip_fee=0.001, hold_hours=8)
        assert r["net_return"] < 0 and r["net_apr"] < 0


class TestStatistics:
    def test_values(self):
        rates = [0.0001, 0.0002, -0.0001, 0.0003]
        s = funding_statistics(rates)
        assert s["count"] == 4
        assert s["mean"] == pytest.approx(0.000125)
        assert s["median"] == pytest.approx(0.00015)
        assert s["std"] == pytest.approx(np.std(rates, ddof=1))
        assert s["positive_fraction"] == 0.75
        assert s["annualized_mean"] == pytest.approx(0.000125 * 1095)
        assert s["sharpe"] == pytest.approx(s["mean"] / s["std"] * math.sqrt(1095))

    def test_nan_filtered_and_constant_series(self):
        s = funding_statistics([0.0001, float("nan"), 0.0001])
        assert s["count"] == 2 and math.isnan(s["sharpe"])

    def test_single_observation_and_empty(self):
        assert math.isnan(funding_statistics([0.0001])["std"])
        with pytest.raises(ValueError):
            funding_statistics([float("nan")])
