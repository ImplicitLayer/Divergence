from divergence._validation import check_non_negative, check_number, check_rate

__all__ = ["CashFlow", "CashFlowSeries"]


class CashFlow:
    def __init__(self, amount, time_period):
        """A single cash flow.

        :param amount: the amount.
        :param time_period: when it occurs, in years (>= 0).
        """
        self.amount = check_number("amount", amount)
        self.time_period = check_non_negative("time_period", time_period)

    def present_value(self, discount_rate):
        """PV with annual compounding: ``amount / (1 + rate) ** years``."""
        return self.amount / (1 + check_rate("discount_rate", discount_rate)) ** self.time_period


class CashFlowSeries:
    def __init__(self):
        """A series of cash flows."""
        self.cash_flows = []

    def add_cash_flow(self, cash_flow):
        """Add a :class:`CashFlow`."""
        if not isinstance(cash_flow, CashFlow):
            raise TypeError("cash_flow must be a CashFlow")
        self.cash_flows.append(cash_flow)

    def total_present_value(self, discount_rate):
        """Sum of the present values of all cash flows."""
        return sum(cf.present_value(discount_rate) for cf in self.cash_flows)

    def __str__(self):
        return "\n".join(f"Cash Flow: {cf.amount} at time {cf.time_period}" for cf in self.cash_flows)
