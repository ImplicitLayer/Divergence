"""Swap cash flows and valuation."""
from divergence.swaps.cash_flows import CashFlow, CashFlowSeries
from divergence.swaps.swap import CommoditySwap, CurrencySwap, InterestRateSwap
from divergence.swaps.valuation import (
    CommoditySwapValuation, CurrencySwapValuation, InterestRateSwapValuation,
)

# Cash flows
series = CashFlowSeries()
for amount, year in [(1000, 1), (1500, 2), (2000, 3)]:
    series.add_cash_flow(CashFlow(amount, year))
print(series)
print(f"Total PV at 5%: {series.total_present_value(0.05):.2f}\n")

payment_frequency, maturity, discount_rate = 2, 5, 0.02
periods = payment_frequency * maturity          # one rate / price per payment period

# Interest rate swap: receive floating, pay fixed
floating_rates = [0.025, 0.028, 0.032, 0.035, 0.030, 0.029, 0.031, 0.033, 0.034, 0.030]
assert len(floating_rates) == periods
ir_swap = InterestRateSwap(1_000_000, 0.03, payment_frequency, maturity)
print("Interest rate swap value:", round(ir_swap.swap_value(floating_rates, discount_rate), 2))

# Currency swap: receive currency A (principal re-exchanged at maturity), pay currency B
currency_swap = CurrencySwap(1_000_000, 800_000, 0.03, 0.025, payment_frequency, maturity)
print("Currency swap value (A per B = 1.25):",
      round(currency_swap.swap_value(0.02, discount_rate_b=0.015, fx_rate=1.25), 2))

# Commodity swap: 1000 units/year, receive market price, pay fixed
floating_prices = [48, 52, 49, 51, 50, 50, 49, 53, 52, 48]
commodity_swap = CommoditySwap(1000, 50, payment_frequency, maturity)
print("Commodity swap value:", round(commodity_swap.swap_value(floating_prices, discount_rate), 2))

# Flat-curve valuation classes
irs = InterestRateSwapValuation(1_000_000, 0.03, 0.025, payment_frequency, maturity)
print("Flat IRS NPV (receive fixed):", round(irs.net_present_value(0.02), 2))

ccs = CurrencySwapValuation(1_000_000, 800_000, 0.02, 0.025, payment_frequency, maturity)
print("Flat currency swap NPV:", round(ccs.net_present_value(0.015, 0.02, fx_rate=1.25), 2))

cmd = CommoditySwapValuation(1000, 50, 55, payment_frequency, maturity)
print("Flat commodity swap NPV (pay floating):", round(cmd.net_present_value(52, discount_rate=0.04), 2))
