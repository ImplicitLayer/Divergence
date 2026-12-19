import pytest

from divergence.swaps.cash_flows import CashFlow, CashFlowSeries
from divergence.swaps.swap import CommoditySwap, CurrencySwap, InterestRateSwap, Swap
from divergence.swaps.valuation import (
    CommoditySwapValuation, CurrencySwapValuation, InterestRateSwapValuation,
)


def annuity_factor(rate, m, n):
    return sum((1 + rate / m) ** -i for i in range(1, n + 1))


class TestCashFlows:
    def test_present_value(self):
        assert CashFlow(1000, 2).present_value(0.05) == pytest.approx(1000 / 1.05 ** 2)

    def test_series(self):
        s = CashFlowSeries()
        for amt, t in [(1000, 1), (1500, 2), (2000, 3)]:
            s.add_cash_flow(CashFlow(amt, t))
        assert s.total_present_value(0.05) == pytest.approx(1000 / 1.05 + 1500 / 1.05 ** 2 + 2000 / 1.05 ** 3)
        assert str(s).splitlines()[0] == "Cash Flow: 1000.0 at time 1.0"

    def test_validation(self):
        with pytest.raises(ValueError):
            CashFlow(100, -1)
        with pytest.raises(ValueError):
            CashFlow(100, 1).present_value(-1.0)
        with pytest.raises(TypeError):
            CashFlowSeries().add_cash_flow((100, 1))


class TestSwapBase:
    def test_discounting_is_per_period_not_per_year(self):
        """Regression: semi-annual flows used to be discounted as if each period were a year."""
        swap = Swap(1000, 2, 1)
        pv = swap.present_value([100, 100], 0.06)
        assert pv == pytest.approx(100 / 1.03 + 100 / 1.03 ** 2)

    def test_cash_flow_count_must_match_periods(self):
        with pytest.raises(ValueError):
            Swap(1000, 2, 5).present_value([100] * 5, 0.03)       # needs 10

    @pytest.mark.parametrize("freq,maturity", [(2, 2.25), (0, 5), (2, 0), (2, -1)])
    def test_invalid_schedule(self, freq, maturity):
        with pytest.raises(ValueError):
            Swap(1000, freq, maturity)

    def test_fractional_years_allowed_when_periods_are_whole(self):
        assert Swap(1000, 2, 2.5).n_periods == 5


class TestInterestRateSwap:
    def test_fair_swap_is_worth_zero(self):
        swap = InterestRateSwap(1_000_000, 0.03, 2, 5)
        assert swap.swap_value([0.03] * 10, 0.02) == pytest.approx(0, abs=1e-9)

    def test_one_period_hand_calculation(self):
        swap = InterestRateSwap(100, 0.05, 1, 1)
        assert swap.swap_value([0.06], 0.04) == pytest.approx((6 - 5) / 1.04)

    def test_two_period_hand_calculation(self):
        swap = InterestRateSwap(1000, 0.04, 2, 1)
        expected = (25 - 20) / 1.03 + (15 - 20) / 1.03 ** 2
        assert swap.swap_value([0.05, 0.03], 0.06) == pytest.approx(expected)

    def test_sign_convention_floating_receiver(self):
        swap = InterestRateSwap(1e6, 0.03, 2, 5)
        assert swap.swap_value([0.04] * 10, 0.03) > 0
        assert swap.swap_value([0.02] * 10, 0.03) < 0

    def test_wrong_number_of_floating_rates_raises(self):
        """Regression: 5 rates for a 10-period swap used to be silently truncated."""
        swap = InterestRateSwap(1e6, 0.03, 2, 5)
        with pytest.raises(ValueError):
            swap.swap_value([0.025, 0.028, 0.032, 0.035, 0.03], 0.02)

    def test_cash_flow_helpers(self):
        swap = InterestRateSwap(1_000_000, 0.03, 2, 5)
        assert swap.calculate_fixed_cash_flows() == [15_000.0] * 10
        assert swap.calculate_floating_cash_flows([0.02] * 10) == [10_000.0] * 10


class TestCurrencySwap:
    def test_par_bonds_at_fair_fx_are_worth_zero(self):
        swap = CurrencySwap(1_200_000, 1_000_000, 0.03, 0.02, 2, 5)
        # each currency's coupon rate equals its own discount rate -> both legs are par bonds
        assert swap.swap_value(0.03, 0.02, fx_rate=1.2) == pytest.approx(0, abs=1e-6)

    def test_principal_exchange_matters(self):
        with_p = CurrencySwap(1000, 800, 0.03, 0.025, 2, 5)
        without = CurrencySwap(1000, 800, 0.03, 0.025, 2, 5, include_principal=False)
        assert with_p.swap_value(0.02) != without.swap_value(0.02)

    def test_without_principal_is_pv_of_coupons(self):
        swap = CurrencySwap(1000, 800, 0.03, 0.025, 2, 5, include_principal=False)
        a = 1000 * 0.03 / 2 * annuity_factor(0.02, 2, 10)
        b = 800 * 0.025 / 2 * annuity_factor(0.02, 2, 10)
        assert swap.swap_value(0.02) == pytest.approx(a - b)

    def test_fx_rate_converts_leg_b(self):
        swap = CurrencySwap(1000, 800, 0.03, 0.03, 2, 3)
        v1 = swap.swap_value(0.03, fx_rate=1.0)
        v2 = swap.swap_value(0.03, fx_rate=2.0)
        assert v1 - v2 == pytest.approx(800)               # PV_B of a par bond is its notional

    def test_invalid_fx(self):
        with pytest.raises(ValueError):
            CurrencySwap(1000, 800, 0.03, 0.025, 2, 5).swap_value(0.02, fx_rate=0)


class TestCommoditySwap:
    def test_fair_swap_zero(self):
        swap = CommoditySwap(1000, 50, 2, 5)
        assert swap.swap_value([50] * 10, 0.03) == pytest.approx(0, abs=1e-9)

    def test_value_by_hand(self):
        swap = CommoditySwap(1000, 50, 2, 1)
        annuity = 1 / 1.015 + 1 / 1.015 ** 2
        pv_float = 1000 * 52 / 2 * annuity
        pv_fixed = 1000 * 50 / 2 * annuity
        assert swap.swap_value([52, 52], 0.03) == pytest.approx(pv_float - pv_fixed)

    def test_price_count_must_match(self):
        with pytest.raises(ValueError):
            CommoditySwap(1000, 50, 2, 5).swap_value([48, 52, 49, 51, 50], 0.02)


class TestInterestRateSwapValuation:
    def test_fair_swap_zero(self):
        v = InterestRateSwapValuation(1e6, 0.03, 0.03, 2, 5)
        assert v.net_present_value(0.02) == pytest.approx(0, abs=1e-9)

    def test_leg_pv_closed_form(self):
        v = InterestRateSwapValuation(1e6, 0.03, 0.025, 2, 5)
        assert v.present_value_fixed_leg(0.02) == pytest.approx(15_000 * annuity_factor(0.02, 2, 10))
        assert v.net_present_value(0.02) == pytest.approx(2_500 * annuity_factor(0.02, 2, 10))

    def test_fractional_years(self):
        assert InterestRateSwapValuation(1e6, 0.03, 0.03, 2, 2.5).net_present_value(0.02) == pytest.approx(0)
        with pytest.raises(ValueError):
            InterestRateSwapValuation(1e6, 0.03, 0.03, 2, 2.25)

    def test_zero_rate_discounting(self):
        v = InterestRateSwapValuation(1e6, 0.03, 0.025, 2, 5)
        assert v.net_present_value(0.0) == pytest.approx(2_500 * 10)


class TestCurrencySwapValuation:
    def test_par_legs_equal_notional(self):
        v = CurrencySwapValuation(1_000_000, 800_000, 0.03, 0.02, 2, 5)
        assert v.present_value_fixed_leg_a(0.03) == pytest.approx(1_000_000)
        assert v.present_value_fixed_leg_b(0.02) == pytest.approx(800_000)
        assert v.net_present_value(0.03, 0.02, fx_rate=1.25) == pytest.approx(0, abs=1e-6)

    def test_legacy_coupon_only_mode(self):
        v = CurrencySwapValuation(1000, 800, 0.02, 0.025, 2, 5, include_principal=False)
        expected = 10 * annuity_factor(0.015, 2, 10) - 10 * annuity_factor(0.02, 2, 10)
        assert v.net_present_value(0.015, 0.02) == pytest.approx(expected)

    def test_fx_validation(self):
        with pytest.raises(ValueError):
            CurrencySwapValuation(1000, 800, 0.02, 0.025, 2, 5).net_present_value(0.01, 0.01, fx_rate=-1)


class TestCommoditySwapValuation:
    def make(self):
        return CommoditySwapValuation(notional=1000, fixed_price=50, floating_price=55,
                                      payment_frequency=2, years_to_maturity=5)

    def test_regression_discounts_with_rate_not_price(self):
        """Regression: the old code discounted at the commodity *price* (e.g. 5200%)."""
        v = self.make()
        expected = (50 - 55) * 1000 / 2 * annuity_factor(0.04, 2, 10)
        assert v.net_present_value(discount_rate=0.04) == pytest.approx(expected)
        assert v.net_present_value(52, discount_rate=0.04) == pytest.approx(
            (50 - 52) * 500 * annuity_factor(0.04, 2, 10))

    def test_market_price_equal_fixed_is_zero(self):
        assert self.make().net_present_value(50, discount_rate=0.04) == pytest.approx(0, abs=1e-9)

    def test_discount_rate_is_keyword_only(self):
        v = self.make()
        with pytest.raises(TypeError):
            v.net_present_value(52)
        with pytest.raises(TypeError):
            v.present_value_fixed_leg(0.04)

    def test_leg_values(self):
        v = self.make()
        assert v.present_value_fixed_leg(discount_rate=0.04) == pytest.approx(25_000 * annuity_factor(0.04, 2, 10))
        assert v.present_value_floating_leg(discount_rate=0.04) == pytest.approx(27_500 * annuity_factor(0.04, 2, 10))
