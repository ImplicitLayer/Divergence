# Divergence

A small Python toolkit for analysing derivatives: **futures**, **options**,
**swaps**, and **performance metrics** for the resulting strategies.

> It is an educational / research library. Every formula is covered by tests
> against reference values, finite differences or independent simulations,
> but it is not a replacement for production pricing libraries such as
> QuantLib, and nothing here is investment advice.

## Install

```bash
git clone https://github.com/ImplicitLayer/Divergence.git
cd Divergence
pip install -e ".[dev]"      # or: pip install -r requirements.txt
pytest                       # 250+ tests
```

Python >= 3.9, numpy, scipy, pandas.

## Conventions (read this once)

| Quantity | Convention |
|---|---|
| time `T` | years |
| rates `r`, `q` | continuously compounded, annual (`0.05` = 5%) |
| volatility `sigma` | annualised (`0.2` = 20%) |
| Greeks | vega per 1.00 of vol, theta per year, rho per 1.00 of rate (divide by 100 / 365 for "per 1%" / "per day") |
| hedges | positive = buy, negative = sell |
| strategy functions | return the **net premium paid** (positive = debit, negative = credit); use `strategy_payoff` / `strategy_profit` for expiry P&L |
| swaps | periodic compounding at the payment frequency; `swap_value` is for the party receiving floating / leg A / market price and paying fixed |
| returns (performance) | simple periodic returns, `periods_per_year=252` by default |

## Modules

### `divergence.futures`
* `pricing` - forward price, cost-of-carry price (storage costs + income), Gaussian price band.
* `hedging` - locked-in basis P&L of long spot / short futures (full, partial, two-asset), contract rounding, minimum-variance hedge ratio, protective put.
* `strategies` - buy-and-hold, arbitrage, short selling, basis hedge, volatility and pairs trading payoffs.

### `divergence.options`
* `pricing` - Black-Scholes-Merton (with dividend yield), Cox-Ross-Rubinstein tree (European and American), Monte Carlo (seeded, antithetic, standard error), Heston (semi-analytic), implied-vol-surface pricing.
* `greeks` - delta, gamma, theta, vega, rho (with dividend yield).
* `hedging` - delta hedging, gamma / vega hedging with a hedge option, joint delta-gamma-vega hedge, discrete delta-hedging simulation.
* `strategies` - bull call spread, bear put spread, straddle, strangle, iron condor, covered call, plus expiry payoff / profit.

### `divergence.swaps`
Interest-rate, currency (with principal exchange and FX) and commodity swaps; flat-curve valuation classes; cash-flow series.

### `divergence.performance`
`PerformanceAnalyzer`: cumulative / annualised return, volatility, Sharpe, Sortino, max / average drawdown, information ratio, Jensen's alpha, beta.

## Quick start

```python
from divergence.options.pricing import black_scholes, binomial_tree
from divergence.options.hedging import delta_hedging, gamma_hedging, HedgeOption

S, K, T, r, sigma = 100, 100, 1, 0.05, 0.2

black_scholes(S, K, T, r, sigma, "call")            # 10.4506
binomial_tree(S, K, T, r, sigma, 500, "put")         # 5.5695  (Black-Scholes: 5.5735)
binomial_tree(S, K, T, r, sigma, 500, "put", american=True)

# You hold 100 calls. Sell this many units of the underlying to be delta-neutral:
delta_hedging(S, K, T, r, sigma, "call", num_options=100)          # -63.68

# ...and this many 110-strike 6-month calls to be gamma-neutral:
gamma_hedging(S, K, T, r, sigma, "call", num_options=100,
              hedge_option=HedgeOption(K=110, T=0.5, option_type="call"))   # -72.84
```

```python
from divergence.futures.pricing import calculate_forward_price, calculate_gaussian_price

calculate_forward_price(75, 0.01, 1)                  # 75.7538  (S * e^(rT))
calculate_gaussian_price(75, 0.2, 1, quantile=0.95)   # 95th percentile of the terminal price
```

```python
from divergence.performance import PerformanceAnalyzer

PerformanceAnalyzer([0.10, -0.20, 0.05, 0.10]).calculate_max_drawdown()   # -0.2
```

Runnable scripts for every module are in [`examples/`](examples/).

## Tests

```bash
pytest --cov=divergence
```

The suite checks, among others: Black-Scholes reference values and put-call
parity; tree / Monte Carlo convergence; Heston against its Black-Scholes limit
and an independent SDE simulation; every Greek against finite differences;
that hedges really zero the targeted Greeks and that simulated discrete delta
hedging has zero mean error that shrinks with rebalancing frequency; hand-computed
swap values; drawdown / Sharpe / Sortino / alpha / beta on known series.

## Upgrading from 0.1

See [CHANGELOG.md](CHANGELOG.md): several functions returned wrong numbers
and were fixed, which changes results and, in places, signatures.

## License

Apache-2.0
