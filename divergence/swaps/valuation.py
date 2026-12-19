"""Flat-curve swap valuation (one constant rate/price for the whole life).

Discounting uses periodic compounding at the payment frequency. These
classes are deliberately simple; for term structures use
:mod:`divergence.swaps.swap` with explicit per-period flows.
"""
from divergence._validation import check_number, check_positive, check_rate, n_periods

__all__ = ["InterestRateSwapValuation", "CurrencySwapValuation", "CommoditySwapValuation"]


def _annuity(payment, rate, frequency, periods, final_extra=0.0):
    """PV of ``payment`` each period for ``periods`` periods (+ ``final_extra`` at the end)."""
    rate = check_rate("rate", rate)
    pv = 0.0
    for i in range(1, periods + 1):
        flow = payment + (final_extra if i == periods else 0.0)
        pv += flow / (1 + rate / frequency) ** i
    return pv


class InterestRateSwapValuation:
    def __init__(self, notional, fixed_rate, floating_rate, payment_frequency, years_to_maturity):
        """Plain-vanilla IRS with a flat expected floating rate.

        :param floating_rate: expected (flat) floating rate, annualised.
        """
        self.notional = check_number("notional", notional)
        self.fixed_rate = check_number("fixed_rate", fixed_rate)
        self.floating_rate = check_number("floating_rate", floating_rate)
        self.payment_frequency = check_positive("payment_frequency", payment_frequency)
        self.years_to_maturity = check_positive("years_to_maturity", years_to_maturity)
        self._n = n_periods(years_to_maturity, payment_frequency)

    def present_value_fixed_leg(self, market_rate):
        return _annuity(self.notional * self.fixed_rate / self.payment_frequency,
                        market_rate, self.payment_frequency, self._n)

    def present_value_floating_leg(self, market_rate):
        return _annuity(self.notional * self.floating_rate / self.payment_frequency,
                        market_rate, self.payment_frequency, self._n)

    def net_present_value(self, market_rate):
        """``PV_fixed - PV_floating``: value to the party **receiving fixed**."""
        return self.present_value_fixed_leg(market_rate) - self.present_value_floating_leg(market_rate)


class CurrencySwapValuation:
    def __init__(self, notional_a, notional_b, fixed_rate_a, fixed_rate_b,
                 payment_frequency, years_to_maturity, include_principal=True):
        """Fixed-for-fixed currency swap on a flat curve in each currency.

        :param include_principal: include the final re-exchange of notionals (default True).
        """
        self.notional_a = check_number("notional_a", notional_a)
        self.notional_b = check_number("notional_b", notional_b)
        self.fixed_rate_a = check_number("fixed_rate_a", fixed_rate_a)
        self.fixed_rate_b = check_number("fixed_rate_b", fixed_rate_b)
        self.payment_frequency = check_positive("payment_frequency", payment_frequency)
        self.years_to_maturity = check_positive("years_to_maturity", years_to_maturity)
        self.include_principal = include_principal
        self._n = n_periods(years_to_maturity, payment_frequency)

    def _pv(self, notional, fixed_rate, market_rate):
        return _annuity(notional * fixed_rate / self.payment_frequency, market_rate,
                        self.payment_frequency, self._n,
                        final_extra=notional if self.include_principal else 0.0)

    def present_value_fixed_leg_a(self, market_rate_a):
        return self._pv(self.notional_a, self.fixed_rate_a, market_rate_a)

    def present_value_fixed_leg_b(self, market_rate_b):
        return self._pv(self.notional_b, self.fixed_rate_b, market_rate_b)

    def net_present_value(self, market_rate_a, market_rate_b, fx_rate=1.0):
        """``PV_A - fx_rate * PV_B`` in currency A (``fx_rate`` = A per 1 B)."""
        fx_rate = check_positive("fx_rate", fx_rate)
        return (self.present_value_fixed_leg_a(market_rate_a)
                - fx_rate * self.present_value_fixed_leg_b(market_rate_b))


class CommoditySwapValuation:
    def __init__(self, notional, fixed_price, floating_price, payment_frequency, years_to_maturity):
        """Commodity swap with a flat expected floating price.

        :param notional: commodity quantity per year; each period settles
            ``notional / payment_frequency`` units.
        :param floating_price: default expected floating price per unit.
        """
        self.notional = check_number("notional", notional)
        self.fixed_price = check_number("fixed_price", fixed_price)
        self.floating_price = check_number("floating_price", floating_price)
        self.payment_frequency = check_positive("payment_frequency", payment_frequency)
        self.years_to_maturity = check_positive("years_to_maturity", years_to_maturity)
        self._n = n_periods(years_to_maturity, payment_frequency)

    def present_value_fixed_leg(self, *, discount_rate):
        return _annuity(self.notional * self.fixed_price / self.payment_frequency,
                        discount_rate, self.payment_frequency, self._n)

    def present_value_floating_leg(self, market_price=None, *, discount_rate):
        """PV of the floating leg at ``market_price`` (default: ``floating_price``)."""
        price = self.floating_price if market_price is None else check_number("market_price", market_price)
        return _annuity(self.notional * price / self.payment_frequency,
                        discount_rate, self.payment_frequency, self._n)

    def net_present_value(self, market_price=None, *, discount_rate):
        """``PV_fixed - PV_floating``: value to the party **paying floating / receiving fixed**.

        ``discount_rate`` is keyword-only on purpose: the previous version
        discounted with the commodity *price* by mistake.
        """
        return (self.present_value_fixed_leg(discount_rate=discount_rate)
                - self.present_value_floating_leg(market_price, discount_rate=discount_rate))
