"""Crypto derivatives: perpetual carry / funding edges and an SVI volatility surface.

Runs offline on synthetic data. With ccxt installed and internet access:
    python examples/crypto_example.py --live
"""
import math
import sys

import numpy as np

from divergence.crypto.data import (
    add_implied_vols, fetch_funding_snapshots, fetch_option_quotes, fit_surface,
    make_exchange,
)
from divergence.crypto.perps import (
    annualize_funding, binance_funding_rate, breakeven_funding_periods, carry_trade_pnl,
    cross_exchange_funding_edge, funding_statistics, premium_index,
)
from divergence.crypto.volatility import SVIParams, smile_quotes
from divergence.options.implied import black76, implied_volatility

# --- Perpetuals ----------------------------------------------------------------------
print("== Perpetuals ==")
prem = premium_index(index_price=60_000, impact_bid=60_150, impact_ask=60_180)
print(f"Premium index {prem:.5f} -> funding per 8h {binance_funding_rate(prem):.5f}")
print(f"0.01% per 8h is {annualize_funding(0.0001):.2%} a year (simple), "
      f"{annualize_funding(0.0001, compounded=True):.2%} compounded")

rng = np.random.default_rng(7)
history = rng.normal(0.00008, 0.00006, 90)                    # 30 days of 8h funding
stats = funding_statistics(history)
print(f"Funding history: mean {stats['mean']:.5f}/8h, {stats['positive_fraction']:.0%} positive, "
      f"{stats['annualized_mean']:.1%} APR")

pnl = carry_trade_pnl(entry_spot=60_000, entry_perp=60_090, exit_spot=63_000, exit_perp=63_040,
                      funding_rates=history, notional=50_000, fee_spot=0.0008, fee_perp=0.0004,
                      perp_leverage=5)
print(f"Cash-and-carry over 30 days: funding {pnl['funding']:.0f}, basis {pnl['basis_pnl']:.0f}, "
      f"fees {pnl['fees']:.0f}, net {pnl['net']:.0f} ({pnl['return_on_capital']:.2%} on capital)")
print("Funding periods to repay round-trip fees:",
      round(breakeven_funding_periods(stats["mean"], 2 * (0.0008 + 0.0004), entry_basis=0.0015), 1))

edge = cross_exchange_funding_edge(0.00030, 8, 0.00005, 8, round_trip_fee=0.0008, hold_hours=72)
print(f"Cross-exchange: short {edge['short_exchange'].upper()}, net {edge['net_return']:.4%} over 72h "
      f"({edge['net_apr']:.1%} APR)")

# --- Options -------------------------------------------------------------------------
print("\n== Options ==")
F, T = 60_000.0, 30 / 365
truth = SVIParams(a=0.004, b=0.03, rho=-0.35, m=0.02, sigma=0.15)
vol = float(truth.implied_vol(math.log(65_000 / F), T))
price = black76(F, 65_000, T, vol, "call")
print(f"65k call at {vol:.1%} vol costs {price:,.0f} USD; implied vol back: "
      f"{implied_volatility(price, F, 65_000, T, 'call'):.1%}")
q = smile_quotes(truth, F, T)
print(f"ATM {q['atm']:.1%}, 25d risk reversal {q['risk_reversal']:+.1%}, 25d butterfly {q['butterfly']:+.1%}")

# --- Live data (optional) ------------------------------------------------------------
if "--live" in sys.argv:
    binance = make_exchange("binance", options={"defaultType": "swap"})
    top = sorted(fetch_funding_snapshots(binance), key=lambda s: -abs(s.annualized))[:5]
    for s in top:
        print(f"{s.symbol:<22} {s.funding_rate:+.5f}/{s.interval_hours:g}h  {s.annualized:+.1%} APR")

    deribit = make_exchange("deribit")
    quotes = add_implied_vols(fetch_option_quotes(deribit, "BTC"))
    surface, diagnostics = fit_surface(quotes)
    print(diagnostics)
    print("Arbitrage-free:", surface.is_arbitrage_free())
