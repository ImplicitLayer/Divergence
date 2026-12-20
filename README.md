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
pytest                       # 800+ tests
```

Python >= 3.10, numpy, scipy, pandas. Exchange data needs `ccxt`: `pip install -e ".[crypto]"`.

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

### `divergence.crypto`
* `perps` - funding conversions and annualisation, basis, Binance-style premium index / funding formula, funding-adjusted fair price, cash-and-carry P&L, break-even holding time, cross-exchange funding edge, funding statistics.
* `volatility` - raw SVI fitting with butterfly check, `SVISurface` (interpolation, calendar and butterfly arbitrage checks), delta-to-strike, 25-delta risk reversal / butterfly.
* `data` - ccxt adapters (public endpoints, no keys): funding snapshots and history, Deribit-style option chains to USD quotes, implied vols, one SVI slice per expiry.
* `divergence.options.implied` - Black-76 and a robust implied-volatility solver (used by the above, usable on its own).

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

### Crypto: funding, carry and the volatility surface

```python
from divergence.crypto.perps import carry_trade_pnl, cross_exchange_funding_edge, annualize_funding
from divergence.crypto.data import make_exchange, fetch_option_quotes, add_implied_vols, fit_surface
from divergence.crypto.volatility import smile_quotes

annualize_funding(0.0001)                    # 0.01% per 8h = 10.95% a year

# Long spot / short perp, 30 days: funding + basis convergence - fees
carry_trade_pnl(60_000, 60_090, 63_000, 63_040, funding_rates, notional=50_000,
                fee_spot=0.0008, fee_perp=0.0004, perp_leverage=5)

# Short the venue with higher funding, long the other (rates normalised to 8h)
cross_exchange_funding_edge(0.00030, 8, 0.00005, 8, round_trip_fee=0.0008, hold_hours=72)

# Deribit option chain -> implied vols -> SVI surface
deribit = make_exchange("deribit")
quotes = add_implied_vols(fetch_option_quotes(deribit, "BTC"))
surface, diagnostics = fit_surface(quotes)         # one SVI slice per expiry
surface.is_arbitrage_free()                         # calendar + butterfly checks
```

Funding rates are **per funding interval** (positive = longs pay shorts) and the
interval differs by exchange and symbol, so functions take `interval_hours`.
Deribit options are quoted in BTC: price in USD = `price_btc * forward`, and
IVs are computed with Black-76 at `r = 0` (this reproduces the exchange's own
`mark_iv`). The exchange adapters are unit-tested against fake exchanges and
Deribit's documented payload; **live endpoints are not exercised by the test
suite**, so run `python examples/crypto_example.py --live` once against your
exchange before relying on them.

### Checking the crypto module against real exchanges

```bash
pip install -e ".[crypto]"
python scripts/live_check.py funding                     # Binance / Bybit / KuCoin funding + cross-exchange edges
python scripts/live_check.py history --symbol ETH/USDT:USDT --days 60
python scripts/live_check.py options --plot smiles.png   # Deribit chain -> IV -> SVI surface
python scripts/live_check.py all --offline               # same pipeline on synthetic exchanges, no network
```

Live runs (Deribit BTC, ~1000 quotes, 11-12 expiries): the module's implied vols matched Deribit's own
`mark_iv` to a median of 0.07-0.14 volatility points and call and put deltas to within 0.002 (the worst IV
difference, ~1 point, was a deep in-the-money call whose price is quantised to 1e-4 coin; calibration uses
out-of-the-money quotes only), which confirms the
Black-76 / `r = 0` / coin-to-USD-via-forward conventions. Cross-exchange funding tables are a
single-snapshot extrapolation: the top "edges" are typically transient, illiquid or basis-dislocated
tokens, so treat them as a screen, not as opportunities.

The `options` section compares the module's implied vols and call deltas with
the numbers Deribit itself reports (`fetch_greeks`) and prints PASS / WARN / FAIL
checks (exit code 1 on any FAIL), so a broken adapter assumption shows up
immediately instead of as a subtly wrong surface.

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
swap values; drawdown / Sharpe / Sortino / alpha / beta on known series; implied
volatility round-trips over a grid of strikes, maturities and rates; SVI
recovery of known parameters, butterfly / calendar arbitrage detection; and an
end-to-end option-chain -> SVI-surface reconstruction.

## Upgrading from 0.1

See [CHANGELOG.md](CHANGELOG.md): several functions returned wrong numbers
and were fixed, which changes results and, in places, signatures.

## License

Apache-2.0
