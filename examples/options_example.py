"""Option pricing, Greeks, hedging and strategies."""
from divergence.options.greeks import greeks_summary
from divergence.options.hedging import (
    HedgeOption, delta_hedging, gamma_hedging, portfolio_hedging, simulate_delta_hedge,
    vega_hedging,
)
from divergence.options.pricing import (
    binomial_tree, black_scholes, monte_carlo, stochastic_volatility,
)
from divergence.options.strategies import (
    bear_put_spread, bull_call_spread, covered_call, iron_condor, iron_condor_legs,
    straddle, strangle, strategy_profit,
)

S, K, T, r, sigma = 100, 100, 1, 0.05, 0.2

print("Greeks:")
for name, value in greeks_summary(S, K, T, r, sigma, "call").items():
    print(f"  {name}: {value:.4f}")

print("\nPricing")
print("  Black-Scholes call:", round(black_scholes(S, K, T, r, sigma, "call"), 4))
print("  Black-Scholes put: ", round(black_scholes(S, K, T, r, sigma, "put"), 4))
print("  Binomial put:      ", round(binomial_tree(S, K, T, r, sigma, 500, "put"), 4))
print("  American put:      ", round(binomial_tree(S, K, T, r, sigma, 500, "put", american=True), 4))
price, se = monte_carlo(S, K, T, r, sigma, 100_000, seed=42, return_std_error=True)
print(f"  Monte Carlo call:   {price:.4f} +/- {se:.4f}")
print("  Heston call:       ", round(stochastic_volatility(S, K, T, r, 0.04, 2.0, 0.04, 0.5, -0.7), 4))

print("\nHedging a long position of 100 calls (negative = sell)")
print("  Delta hedge, units of underlying:", round(delta_hedging(S, K, T, r, sigma, "call", num_options=100), 2))
hedge = HedgeOption(K=110, T=0.5, option_type="call")
print("  Gamma hedge, contracts of 110C/6m:", round(gamma_hedging(S, K, T, r, sigma, "call", num_options=100, hedge_option=hedge), 2))
print("  Vega hedge, contracts of 110C/6m: ", round(vega_hedging(S, K, T, r, sigma, "call", num_options=100, hedge_option=hedge), 2))
full = portfolio_hedging(S, K, T, r, sigma, "call", num_options=100,
                         hedge_options=(hedge, HedgeOption(K=90, T=1.5, option_type="put")))
print("  Delta+gamma+vega hedge:", {k: round(v, 2) for k, v in full.items()})
pnl = simulate_delta_hedge(S, K, T, r, sigma, "call", n_steps=252, n_paths=5000, seed=1)
print(f"  Simulated hedging error: mean {pnl.mean():.3f}, std {pnl.std():.3f}")

print("\nStrategies (net premium paid; negative = credit)")
print("  Bull call spread 95/105:", round(bull_call_spread(S, 95, 105, T, r, sigma), 4))
print("  Bear put spread 105/95: ", round(bear_put_spread(S, 105, 95, T, r, sigma), 4))
print("  Straddle:               ", round(straddle(S, K, T, r, sigma), 4))
print("  Strangle 105C/95P:      ", round(strangle(S, 105, 95, T, r, sigma), 4))
print("  Iron condor 90/95/105/110:", round(iron_condor(S, 90, 95, 105, 110, T, r, sigma), 4))
print("  Covered call 105:       ", round(covered_call(S, 105, T, r, sigma), 4))
premium = iron_condor(S, 90, 95, 105, 110, T, r, sigma)
print("  Iron condor profit at expiry at ST=100:", round(strategy_profit(iron_condor_legs(90, 95, 105, 110), 100.0, premium), 4))
