"""Futures pricing, hedging and simple strategies."""
import numpy as np

from divergence.futures.hedging import (
    annualized_basis, cross_hedging, direct_hedging, full_hedging, hedge_contracts,
    indirect_hedging, minimum_variance_hedge_ratio, options_hedging, partial_hedging,
)
from divergence.futures.pricing import (
    calculate_cost_of_carry_price, calculate_forward_price, calculate_gaussian_price,
)
from divergence.futures.strategies import (
    arbitrage, basis_hedge_pnl, buy_and_hold, pairs_trading, short_selling,
    volatility_trading,
)

# Two assets: long spot, short futures against it
spot_a, futures_a, qty_a = 100, 102, 1000
spot_b, futures_b, qty_b = 90, 91, 500
commission = 0.001                      # 0.1% of traded futures notional

print("Direct hedge (locked-in P&L):", direct_hedging(spot_a, futures_a, qty_a, commission))
print("Full hedge:", full_hedging(spot_a, futures_a, qty_a, commission))
print("Partial hedge (50%):", partial_hedging(spot_a, futures_a, qty_a, 0.5, commission))
print("Contracts for a 100-unit contract size:", hedge_contracts(qty_a, 100))
print("Two-asset hedge:", indirect_hedging(spot_a, futures_a, qty_a, spot_b, futures_b, qty_b, commission))
print("Cross hedge:", cross_hedging(spot_a, futures_a, qty_a, spot_b, futures_b, qty_b, commission))
print("Protective put worst case:", options_hedging(spot_a, 3, qty_a, commission, strike_price=95))
print("Min-variance hedge ratio:", minimum_variance_hedge_ratio(0.9, 0.2, 0.25))
print("Annualised basis (6 months):", annualized_basis(spot_a, futures_a, 0.5))

# Pricing
spot, rate, years = 75, 0.01, 1
print(f"Forward price: {calculate_forward_price(spot, rate, years):.2f}")
print(f"Cost-of-carry price (storage 2/yr, dividend 1): "
      f"{calculate_cost_of_carry_price(spot, 2, rate, years, dividends=1):.2f}")
print(f"Median terminal price: {calculate_gaussian_price(spot, 0.2, years):.2f}")
print(f"95th percentile terminal price: {calculate_gaussian_price(spot, 0.2, years, quantile=0.95):.2f}")

# Strategies
print("Buy and hold:", buy_and_hold(np.array([100, 105, 110, 120]), 1000))
print("Arbitrage:", arbitrage(50, 55, 10))
print("Short selling:", short_selling(100, 90, 5))
print("Basis hedge P&L:", basis_hedge_pnl(200, 190, 1.0, 10))
print("Volatility trading:", volatility_trading(25, 100, 20))
print("Pairs trading:", pairs_trading(120, 115, 10, 3))
