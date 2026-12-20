# Changelog

## 0.3.0

New: **crypto derivatives** (`divergence.crypto`) and an implied-volatility solver.

* `options.implied`: `black76`, `black76_vega`, `implied_volatility` (scalar or
  array, parity-based OTM conversion for stability, `errors="nan"` mode) and
  `implied_volatility_bs`. Reproduces Deribit's published `mark_iv` from its mark price.
* `crypto.perps`: funding normalisation/annualisation, basis, implied carry
  rate, premium index and Binance-style funding formula, funding-adjusted
  fair price, cash-and-carry P&L, break-even holding periods, cross-exchange
  funding edge, funding statistics.
* `crypto.volatility`: raw SVI fit (multi-start, bounded), butterfly density
  check, `SVISurface` with calendar/butterfly arbitrage checks, strike from
  forward delta (closed form and on a smile), 25-delta risk reversal / butterfly.
* `crypto.data`: ccxt adapters (injectable exchange object) for funding
  snapshots/history and coin-quoted option chains -> USD quotes -> IVs -> fitted surface.
* `scripts/live_check.py`: live smoke test (funding, history, options) that cross-checks IV and delta with the exchange; `--offline` mode is covered by the test suite.
* Found by the first live run against Deribit/Binance/Bybit/KuCoin and fixed in this release:
  `fit_surface` now ignores quotes priced below ~5 ticks and implied vols outside [5%, 500%]
  (a weekly expiry with floor-priced wings had produced a 95-vol-point fit and a butterfly
  violation), skips expiries under a day, weights by vega, uses a robust soft-L1 loss and trims
  outliers (never more than 30% of a slice); `fit_svi(..., robust=True)`; the live check throttles
  and retries `fetch_greeks` (Deribit returned `too_many_requests`), samples calls and puts, and
  warns that cross-exchange funding edges extrapolate a single snapshot.
* Second live run: the Bybit "FAIL" was a false alarm (a genuine -1.175% per 4h funding rate on one token
  tripped an arbitrary 1% cap); the check now fails only on unit errors (median |rate| > 0.2% or any
  rate above 10% per interval) and merely warns about extremes. `SVISurface` now remembers each slice's
  quoted strike range (`k_ranges`) and `calendar_violations()` checks only where both slices have market
  data; arbitrage that exists only in extrapolated wings is reported separately.
* Packaging: optional `crypto` extra (`ccxt`), ruff in CI, version 0.3.0.
* Test suite: 250 -> 800+ tests.

## 0.2.0

This release fixes a number of **incorrect results** in 0.1. If you used the
library, re-check any numbers you produced with the functions marked *(result
changed)*.

### Bug fixes - wrong numbers

* **options.pricing.binomial_tree** *(result changed)*: puts were wrong
  (S=K=100, T=1, r=5%, sigma=20% gave 89.55 instead of 5.57). Payoff is now
  computed per option type at the leaves. Added `q` and `american=`.
* **performance.calculate_max_drawdown / average_drawdown** *(result changed)*:
  drawdown was computed on cumulative *returns* instead of wealth (could be
  -220%, or 0 for a path that started with losses). Now on a wealth index
  starting at 1.0, always in `[-1, 0]`.
* **performance.calculate_alpha** *(result changed)*: was
  `annualised return - (rf + benchmark return)`. Now Jensen's alpha
  (CAPM regression intercept), annualised.
* **performance.calculate_sortino_ratio** *(result changed)*: numerator and
  denominator used different annualisation and the downside deviation used only
  the losing periods. Now the standard definition, annual target.
* **performance** Sharpe / Information ratio / Beta returned huge numbers
  (e.g. 8.7e16) instead of `NaN` for zero-dispersion series because of
  floating-point noise.
* **futures.pricing.calculate_gaussian_price** *(result changed)*: always
  returned the spot (`norm.ppf(0.5) == 0`) and the standard deviation was not
  scaled by the price. Now returns a quantile of the terminal price
  distribution (`quantile=0.5` -> spot, by construction).
* **futures.pricing.calculate_cost_of_carry_price** *(result changed)*: mixed
  compounding conventions and discounted dividends the wrong way. Now
  `(S + PV(storage) - PV(income)) * exp(rT)`.
* **futures.hedging** *(results changed)*: commission was charged on `|P&L|`
  instead of traded notional; sign of the basis was inverted for a long spot /
  short futures position; hard-coded contract size `/100`; `time_period`
  multiplied into P&L; `options_hedging` returned `(spot - premium) * qty`.
  All reworked, see docstrings. `options_hedging` now requires `strike_price`.
* **futures.strategies** : `arbitrage` ignored the reverse direction;
  `volatility_trading` returned `size * vol_index`; `pairs_trading` ignored
  negative spreads. `cross_hedging` here silently overwrote
  `hedging.cross_hedging` on star-import; it is now `basis_hedge_pnl`.
* **options.hedging** *(results and signatures changed)*: "gamma hedge" and
  "vega hedge" were just `greek * number_of_options`. Now they return the
  number of hedge-option contracts that neutralise the Greek (a
  `HedgeOption` is required); `portfolio_hedging` solves for gamma and vega
  with two hedge options and delta with the underlying. Sign convention: negative = sell.
* **options.strategies** *(results changed)*: `iron_condor` did not describe an
  iron condor. Now `K1<K2<K3<K4` = long put K1, short put K2, short call K3, long
  call K4. Spread strike orders are validated (the old example used a
  *bull* put spread as a "bear put spread"). Functions return net
  premium, not profit; added payoff / profit helpers.
* **options.pricing.stochastic_volatility** *(result changed)*: "Heston" was a
  placeholder Euler Monte Carlo with an unseeded global RNG and no error
  estimate. Now the semi-analytic Heston price.
* **options.pricing.monte_carlo**: no longer calls `np.random.seed(42)`
  (which reset the *global* RNG on every call). Added `seed`, antithetic
  variates, `q`, standard error.
* **options.pricing.local_volatility**: looked the volatility up at spot
  instead of strike and was not a local-vol model. Replaced by
  `surface_volatility_price` (the old name is a deprecated alias).
* **swaps** *(results changed)*: flows paid `m` times a year were discounted as
  if each period were a full year; floating-rate lists of the wrong length were
  silently truncated (now `ValueError`); currency swaps added cash flows in two
  currencies with no FX rate and no principal exchange (added `fx_rate`,
  `discount_rate_b`, `include_principal`); `CommoditySwapValuation` discounted
  at the commodity *price* (e.g. 5200%); fractional maturities crashed.
  `CommoditySwapValuation.net_present_value(market_price, *, discount_rate)`
  now requires a keyword `discount_rate`.

### Other

* Input validation everywhere (clear `ValueError` instead of `nan` / `ZeroDivisionError`).
* Black-Scholes and Greeks: dividend yield `q`, `T == 0` / `sigma == 0` handled in pricing.
* `PerformanceAnalyzer`: `periods_per_year`, length checks, `summary()` returns a dict.
* Package: `pyproject.toml`, `__init__` no longer flattens everything with
  conflicting `__all__`, fixed `__all__` typo (`'swap'`), CI workflow, 250+ tests.
* `divergence.perfomance` (typo) renamed to `divergence.performance`; the old
  import path still works and emits a `DeprecationWarning`.
* `examples/*_test.py` renamed `*_example.py` (they were not tests).
* Deprecated (still work, emit `DeprecationWarning`):
  `calculate_kaplan_sharpe_price` (just the forward price; no such model),
  `calculate_hanna_price` (ad-hoc heuristic), `long_term_hedging`,
  `short_term_hedging`, `local_volatility`.
