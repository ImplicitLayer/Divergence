"""Swap cash-flow models.

Discounting convention: periodic compounding at the payment frequency,
``DF_i = (1 + rate / m) ** -i`` for the i-th payment (``m`` payments a year).
Every ``swap_value`` is from the point of view of the party that **receives
the floating / currency-A / market-price leg and pays the fixed one**.
"""
from divergence._validation import check_number, check_positive, check_rate, n_periods

__all__ = ["Swap", "InterestRateSwap", "CurrencySwap", "CommoditySwap"]


class Swap:
    def __init__(self, notional, payment_frequency, maturity):
        """
        :param notional: notional amount.
        :param payment_frequency: payments per year (1 annual, 2 semi-annual, ...).
        :param maturity: term in years (``maturity * payment_frequency`` must be whole).
        """
        self.notional = check_number("notional", notional)
        self.payment_frequency = check_positive("payment_frequency", payment_frequency)
        self.maturity = check_positive("maturity", maturity)
        self.n_periods = n_periods(self.maturity, self.payment_frequency)

    def discount_factors(self, discount_rate):
        """Discount factors of payments 1..n at the given annual rate."""
        rate = check_rate("discount_rate", discount_rate)
        m = self.payment_frequency
        return [(1 + rate / m) ** -i for i in range(1, self.n_periods + 1)]

    def present_value(self, cash_flows, discount_rate):
        """PV of per-period cash flows (one per payment date)."""
        cash_flows = list(cash_flows)
        if len(cash_flows) != self.n_periods:
            raise ValueError(
                f"expected {self.n_periods} cash flows (one per payment period), got {len(cash_flows)}")
        return sum(cf * df for cf, df in zip(cash_flows, self.discount_factors(discount_rate)))

    def _check_series(self, name, values):
        values = [check_number(name, v) for v in values]
        if len(values) != self.n_periods:
            raise ValueError(
                f"{name}: expected {self.n_periods} values (one per payment period), got {len(values)}")
        return values


class InterestRateSwap(Swap):
    def __init__(self, notional, fixed_rate, payment_frequency, maturity):
        super().__init__(notional, payment_frequency, maturity)
        self.fixed_rate = check_number("fixed_rate", fixed_rate)

    def calculate_fixed_cash_flows(self):
        """Fixed leg payments ``N * fixed_rate / m`` for each period."""
        return [self.notional * self.fixed_rate / self.payment_frequency] * self.n_periods

    def calculate_floating_cash_flows(self, floating_rates):
        """Floating leg payments from one annualised rate per period."""
        rates = self._check_series("floating_rates", floating_rates)
        return [self.notional * rate / self.payment_frequency for rate in rates]

    def swap_value(self, floating_rates, discount_rate):
        """NPV to the floating receiver / fixed payer: ``PV_floating - PV_fixed``."""
        pv_fixed = self.present_value(self.calculate_fixed_cash_flows(), discount_rate)
        pv_floating = self.present_value(self.calculate_floating_cash_flows(floating_rates), discount_rate)
        return pv_floating - pv_fixed


class CurrencySwap(Swap):
    def __init__(self, notional_a, notional_b, fixed_rate_a, fixed_rate_b,
                 payment_frequency, maturity, include_principal=True):
        """Fixed-for-fixed currency swap (valued after the initial exchange).

        :param include_principal: include the final re-exchange of the
            notionals (a defining feature of currency swaps; default True).
        """
        super().__init__(notional_a, payment_frequency, maturity)
        self.notional_a = check_number("notional_a", notional_a)
        self.notional_b = check_number("notional_b", notional_b)
        self.fixed_rate_a = check_number("fixed_rate_a", fixed_rate_a)
        self.fixed_rate_b = check_number("fixed_rate_b", fixed_rate_b)
        self.include_principal = include_principal

    def _flows(self, notional, rate):
        flows = [notional * rate / self.payment_frequency] * self.n_periods
        if self.include_principal:
            flows[-1] += notional
        return flows

    def calculate_fixed_cash_flows_a(self):
        """Currency-A cash flows (coupons, plus principal at maturity if included)."""
        return self._flows(self.notional_a, self.fixed_rate_a)

    def calculate_fixed_cash_flows_b(self):
        """Currency-B cash flows (coupons, plus principal at maturity if included)."""
        return self._flows(self.notional_b, self.fixed_rate_b)

    def swap_value(self, discount_rate, discount_rate_b=None, fx_rate=1.0):
        """NPV in currency A to the party receiving leg A and paying leg B.

        :param discount_rate: discount rate for currency A.
        :param discount_rate_b: discount rate for currency B (default: same).
        :param fx_rate: units of currency A per 1 unit of currency B.
        """
        fx_rate = check_positive("fx_rate", fx_rate)
        if discount_rate_b is None:
            discount_rate_b = discount_rate
        pv_a = self.present_value(self.calculate_fixed_cash_flows_a(), discount_rate)
        pv_b = self.present_value(self.calculate_fixed_cash_flows_b(), discount_rate_b)
        return pv_a - fx_rate * pv_b


class CommoditySwap(Swap):
    def __init__(self, notional, fixed_price, payment_frequency, maturity):
        """
        :param notional: commodity quantity per **year** (units/year); each
            period settles ``notional / payment_frequency`` units.
        :param fixed_price: fixed price per unit.
        """
        super().__init__(notional, payment_frequency, maturity)
        self.fixed_price = check_number("fixed_price", fixed_price)

    def calculate_fixed_cash_flows(self):
        return [self.notional * self.fixed_price / self.payment_frequency] * self.n_periods

    def calculate_floating_cash_flows(self, floating_prices):
        """Floating leg from one market price per period."""
        prices = self._check_series("floating_prices", floating_prices)
        return [self.notional * price / self.payment_frequency for price in prices]

    def swap_value(self, floating_prices, discount_rate):
        """NPV to the floating receiver / fixed payer: ``PV_floating - PV_fixed``."""
        pv_fixed = self.present_value(self.calculate_fixed_cash_flows(), discount_rate)
        pv_floating = self.present_value(self.calculate_floating_cash_flows(floating_prices), discount_rate)
        return pv_floating - pv_fixed
