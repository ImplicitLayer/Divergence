import math

import pytest
from scipy.integrate import quad
from scipy.stats import norm

import divergence.futures as futures
from divergence.futures.hedging import (
    annualized_basis, calculate_commission, cross_hedging, direct_hedging,
    full_hedging, hedge_contracts, indirect_hedging, long_term_hedging,
    minimum_variance_hedge_ratio, options_hedging, partial_hedging,
    short_term_hedging,
)
from divergence.futures.pricing import (
    calculate_cost_of_carry_price, calculate_forward_price,
    calculate_gaussian_price, calculate_hanna_price,
    calculate_kaplan_sharpe_price,
)
from divergence.futures.strategies import (
    arbitrage, basis_hedge_pnl, buy_and_hold, pairs_trading, short_selling,
    volatility_trading,
)


class TestPricing:
    def test_forward_price(self):
        assert calculate_forward_price(100, 0.05, 1) == pytest.approx(100 * math.exp(0.05))
        assert calculate_forward_price(100, 0.05, 2, dividend_yield=0.02) == pytest.approx(100 * math.exp(0.06))
        assert calculate_forward_price(100, 0.05, 0) == 100

    def test_cost_of_carry_matches_discounted_cash_flow_derivation(self):
        S, u, r, T, d = 75.0, 2.0, 0.01, 1.0, 1.0
        pv_storage, _ = quad(lambda t: u * math.exp(-r * t), 0, T)     # continuous storage payments
        expected = (S + pv_storage - d * math.exp(-r * T)) * math.exp(r * T)
        assert calculate_cost_of_carry_price(S, u, r, T, d) == pytest.approx(expected, rel=1e-9)

    def test_cost_of_carry_zero_rate_limit(self):
        assert calculate_cost_of_carry_price(75, 2, 0.0, 3, 1) == pytest.approx(75 + 2 * 3 - 1)

    def test_cost_of_carry_reduces_to_forward(self):
        assert calculate_cost_of_carry_price(100, 0, 0.05, 1) == pytest.approx(calculate_forward_price(100, 0.05, 1))

    def test_cost_of_carry_dividend_is_a_plain_deduction(self):
        """Regression: the old code discounted the dividend and ignored compounding of S."""
        base = calculate_cost_of_carry_price(100, 0, 0.05, 1)
        assert calculate_cost_of_carry_price(100, 0, 0.05, 1, dividends=3) == pytest.approx(base - 3)

    def test_gaussian_default_is_median_equals_spot(self):
        assert calculate_gaussian_price(75, 0.2, 1) == 75

    def test_gaussian_quantiles(self):
        hi = calculate_gaussian_price(100, 0.2, 1, quantile=0.95)
        lo = calculate_gaussian_price(100, 0.2, 1, quantile=0.05)
        assert hi == pytest.approx(100 * (1 + 0.2 * norm.ppf(0.95)))
        assert hi - 100 == pytest.approx(100 - lo)
        wider = calculate_gaussian_price(100, 0.2, 4, quantile=0.95)
        assert wider - 100 == pytest.approx(2 * (hi - 100))          # sqrt(T) scaling

    @pytest.mark.parametrize("q", [0, 1, -0.1, 1.5])
    def test_gaussian_quantile_validated(self, q):
        with pytest.raises(ValueError):
            calculate_gaussian_price(100, 0.2, 1, quantile=q)

    def test_deprecated_models_warn_and_keep_behaviour(self):
        with pytest.warns(DeprecationWarning):
            ks = calculate_kaplan_sharpe_price(75, 0, 0.01, 1)
        assert ks == pytest.approx(calculate_forward_price(75, 0.01, 1))
        with pytest.warns(DeprecationWarning):
            assert calculate_hanna_price(75, 0.1, 0.05) == pytest.approx(75 * 1.05)

    @pytest.mark.parametrize("call", [
        lambda: calculate_forward_price(-1, 0.05, 1),
        lambda: calculate_forward_price(100, 0.05, -1),
        lambda: calculate_cost_of_carry_price(100, 1, float("nan"), 1),
        lambda: calculate_gaussian_price(100, -0.2, 1),
    ])
    def test_validation(self, call):
        with pytest.raises(ValueError):
            call()


class TestHedging:
    def test_commission_is_on_traded_notional_not_on_profit(self):
        """Regression: it used to be charged on |P&L| (zero when P&L is zero)."""
        assert calculate_commission(100_000, 0.001) == pytest.approx(100)
        assert direct_hedging(100, 100, 1000, 0.001) == pytest.approx(-100)

    def test_direct_hedging_locks_in_the_basis(self):
        # long spot at 100, short futures at 102: locks +2/unit, pays 0.1% of 102*1000
        assert direct_hedging(100, 102, 1000, 0.001) == pytest.approx(2000 - 102)
        # backwardation: futures below spot locks a loss
        assert direct_hedging(100, 98, 1000, 0.0) == pytest.approx(-2000)

    def test_full_equals_direct_and_partial_scales(self):
        assert full_hedging(100, 102, 1000, 0.001) == direct_hedging(100, 102, 1000, 0.001)
        assert partial_hedging(100, 102, 1000, 0.5, 0.001) == pytest.approx(1000 - 51)
        assert partial_hedging(100, 102, 1000, 0.0, 0.001) == 0
        assert partial_hedging(100, 102, 1000, 1.0, 0.001) == pytest.approx(direct_hedging(100, 102, 1000, 0.001))

    def test_partial_hedge_ratio_range(self):
        with pytest.raises(ValueError):
            partial_hedging(100, 102, 1000, 1.5, 0.001)
        with pytest.raises(ValueError):
            partial_hedging(100, 102, 1000, -0.1, 0.001)

    def test_contract_rounding(self):
        assert hedge_contracts(1040, 100) == 10
        assert hedge_contracts(1040, 100, hedge_ratio=0.5) == 5
        # P&L uses the actually hedged quantity (10 contracts * 100)
        assert direct_hedging(100, 102, 1040, 0.0, contract_size=100) == pytest.approx(2000)

    def test_two_asset_hedges(self):
        a = direct_hedging(100, 102, 1000, 0.001)
        b = direct_hedging(90, 91, 500, 0.001)
        assert indirect_hedging(100, 102, 1000, 90, 91, 500, 0.001) == pytest.approx(a + b)
        assert cross_hedging(100, 102, 1000, 90, 91, 500, 0.001) == pytest.approx(a + b)

    def test_protective_put_worst_case(self):
        # spot 100, put strike 95 costing 3: worst case (95-100-3)*100 = -800, plus 0.1% on 300 premium
        assert options_hedging(100, 3, 100, 0.001, strike_price=95) == pytest.approx(-800 - 0.3)

    def test_options_hedging_requires_strike(self):
        with pytest.raises(ValueError):
            options_hedging(100, 3, 100, 0.001)

    def test_min_variance_hedge_ratio_and_basis(self):
        assert minimum_variance_hedge_ratio(0.9, 0.2, 0.25) == pytest.approx(0.72)
        assert annualized_basis(100, 102, 0.5) == pytest.approx(0.04)
        with pytest.raises(ValueError):
            minimum_variance_hedge_ratio(1.2, 0.2, 0.25)
        with pytest.raises(ValueError):
            minimum_variance_hedge_ratio(0.5, 0.2, 0.0)

    def test_deprecated_term_hedges_ignore_time_period(self):
        with pytest.warns(DeprecationWarning):
            lt = long_term_hedging(100, 102, 1000, 12, 0.001)
        with pytest.warns(DeprecationWarning):
            st = short_term_hedging(100, 102, 1000, 1, 0.001)
        assert lt == st == direct_hedging(100, 102, 1000, 0.001)

    def test_validation(self):
        with pytest.raises(ValueError):
            direct_hedging(-100, 102, 1000, 0.001)
        with pytest.raises(ValueError):
            direct_hedging(100, 102, 1000, -0.001)


class TestStrategies:
    def test_buy_and_hold(self):
        assert buy_and_hold([100, 105, 110, 120], 1000) == pytest.approx(1200)

    @pytest.mark.parametrize("prices", [[], [0, 1], [1, float("nan")], [[1, 2], [3, 4]]])
    def test_buy_and_hold_validation(self, prices):
        with pytest.raises(ValueError):
            buy_and_hold(prices, 1000)

    def test_arbitrage_works_in_both_directions(self):
        """Regression: it used to return 0 whenever price_a >= price_b."""
        assert arbitrage(50, 55, 10) == 50
        assert arbitrage(55, 50, 10) == 50
        assert arbitrage(50, 50, 10) == 0

    def test_arbitrage_fees_can_eliminate_the_opportunity(self):
        assert arbitrage(50, 55, 10, fee_rate=0.001) == pytest.approx(50 - 0.001 * 105 * 10)
        assert arbitrage(50, 50.05, 10, fee_rate=0.01) == 0

    def test_short_selling(self):
        assert short_selling(100, 90, 5) == 50
        assert short_selling(100, 110, 5) == -50

    def test_basis_hedge_pnl(self):
        assert basis_hedge_pnl(200, 190, 1.5, 10) == pytest.approx(150)

    def test_volatility_trading_pays_the_excess_over_threshold(self):
        assert volatility_trading(25, 100, 20) == 500
        assert volatility_trading(20, 100, 20) == 0
        assert volatility_trading(15, 100, 20) == 0

    def test_pairs_trading_is_symmetric(self):
        assert pairs_trading(120, 115, 10, 3) == 50
        assert pairs_trading(115, 120, 10, 3) == 50
        assert pairs_trading(120, 119, 10, 3) == 0


def test_cross_hedging_is_not_shadowed():
    """Regression: strategies.cross_hedging used to overwrite hedging.cross_hedging on star-import."""
    ns = {}
    exec("from divergence.futures import *", ns)
    assert ns["cross_hedging"] is cross_hedging
    assert "basis_hedge_pnl" in ns
    assert set(futures.__all__) >= {"pricing", "hedging", "strategies", "cross_hedging"}
