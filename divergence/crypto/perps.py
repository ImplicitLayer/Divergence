"""Perpetual futures analytics: funding, basis, carry and cross-exchange edges.

Conventions
-----------
* A funding rate is the **decimal rate per funding interval** (``0.0001`` =
  0.01% per interval). Positive funding: **longs pay shorts**.
* ``interval_hours`` is the funding interval of the exchange (8 for
  Binance/Bybit/OKX defaults, but many symbols use 4h or 1h - always pass it).
* Annualisation uses 8760 hours per year. Funding is assumed constant over
  the holding period unless a series is given.
* Everything here is gross of slippage, borrow costs and liquidation risk.
"""
import math

import numpy as np

from divergence._validation import (
    check_non_negative, check_number, check_positive,
)

__all__ = [
    "HOURS_PER_YEAR", "normalize_funding", "annualize_funding", "basis",
    "annualized_futures_basis", "implied_carry_rate", "premium_index",
    "binance_funding_rate", "perp_fair_price", "funding_pnl", "carry_trade_pnl",
    "breakeven_funding_periods", "cross_exchange_funding_edge",
    "funding_statistics",
]

HOURS_PER_YEAR = 8760.0


def normalize_funding(rate, from_interval_hours, to_interval_hours=8.0):
    """Rescale a funding rate to another interval (linear: 4h 0.01% == 8h 0.02%)."""
    return (check_number("rate", rate) * check_positive("to_interval_hours", to_interval_hours)
            / check_positive("from_interval_hours", from_interval_hours))


def annualize_funding(rate, interval_hours=8.0, compounded=False):
    """Annualised funding rate: simple ``rate * periods`` or ``(1 + rate)**periods - 1``."""
    rate = check_number("rate", rate)
    periods = HOURS_PER_YEAR / check_positive("interval_hours", interval_hours)
    if compounded:
        if rate <= -1:
            raise ValueError("rate must be > -1 when compounded")
        return (1.0 + rate) ** periods - 1.0
    return rate * periods


def basis(perp_price, index_price):
    """Relative basis ``(perp - index) / index`` (positive = contango/premium)."""
    return (check_positive("perp_price", perp_price) / check_positive("index_price", index_price)) - 1.0


def annualized_futures_basis(futures_price, spot_price, days_to_expiry, compounded=False):
    """Annualised basis of a dated future.

    Simple: ``(F/S - 1) * 365 / days``. Compounded: ``(F/S) ** (365/days) - 1``.
    """
    days = check_positive("days_to_expiry", days_to_expiry)
    ratio = check_positive("futures_price", futures_price) / check_positive("spot_price", spot_price)
    if compounded:
        return ratio ** (365.0 / days) - 1.0
    return (ratio - 1.0) * 365.0 / days


def implied_carry_rate(futures_price, spot_price, years_to_expiry):
    """Continuously compounded rate implied by ``F = S * exp(c * T)``."""
    return math.log(check_positive("futures_price", futures_price)
                    / check_positive("spot_price", spot_price)) / check_positive("years_to_expiry", years_to_expiry)


def premium_index(index_price, impact_bid, impact_ask):
    """Binance-style premium index from impact bid/ask prices.

    ``(max(0, impact_bid - index) - max(0, index - impact_ask)) / index``
    """
    index = check_positive("index_price", index_price)
    bid, ask = check_positive("impact_bid", impact_bid), check_positive("impact_ask", impact_ask)
    return (max(0.0, bid - index) - max(0.0, index - ask)) / index


def binance_funding_rate(premium, interest_rate=0.0001, clamp=0.0005):
    """Funding rate of the Binance-style formula ``P + clamp(I - P, -c, +c)``.

    :param premium: (time-averaged) premium index ``P``.
    :param interest_rate: interest component ``I`` per interval (0.01% default).
    :param clamp: clamp half-width ``c`` (0.05% default).

    Parameters (and caps/floors per symbol) differ between exchanges and can
    change; treat the defaults as the commonly published baseline.
    """
    p = check_number("premium", premium)
    i = check_number("interest_rate", interest_rate)
    c = check_non_negative("clamp", clamp)
    return p + min(max(i - p, -c), c)


def perp_fair_price(index_price, funding_rate, hours_to_next_funding, interval_hours=8.0):
    """Funding-adjusted fair price ``index * (1 + f * t_next / interval)``.

    This is the "price 1" component of Binance-style mark prices: the index
    plus the funding accrued over the part of the interval that has
    elapsed. It is an exchange mark-price rule of thumb, not an
    arbitrage-free model.
    """
    index = check_positive("index_price", index_price)
    f = check_number("funding_rate", funding_rate)
    interval = check_positive("interval_hours", interval_hours)
    t = check_non_negative("hours_to_next_funding", hours_to_next_funding)
    if t > interval:
        raise ValueError("hours_to_next_funding cannot exceed interval_hours")
    return index * (1.0 + f * t / interval)


def funding_pnl(rates, notional, side="short"):
    """Funding cash flow over a series of settlements.

    ``side="short"`` receives positive funding; ``side="long"`` pays it.
    ``notional`` is the (constant) position value in quote currency.
    """
    if side not in ("short", "long"):
        raise ValueError("side must be 'short' or 'long'")
    total = float(np.sum(np.asarray(rates, dtype=float))) * check_positive("notional", notional)
    return total if side == "short" else -total


def carry_trade_pnl(entry_spot, entry_perp, exit_spot, exit_perp, funding_rates,
                    notional, fee_spot=0.0, fee_perp=0.0, perp_leverage=1.0):
    """P&L of a cash-and-carry: **long spot, short perp** of equal size.

    :param funding_rates: funding rates (per interval) settled while open.
    :param notional: spot notional at entry (quote currency).
    :param fee_spot, fee_perp: taker fee rates, charged on entry and exit of each leg.
    :param perp_leverage: leverage of the perp leg; capital =
        ``notional + perp_notional / perp_leverage``.
    :return: dict with the components, ``net`` and ``return_on_capital``.
    """
    es, ep = check_positive("entry_spot", entry_spot), check_positive("entry_perp", entry_perp)
    xs, xp = check_positive("exit_spot", exit_spot), check_positive("exit_perp", exit_perp)
    notional = check_positive("notional", notional)
    lev = check_positive("perp_leverage", perp_leverage)
    qty = notional / es
    spot_pnl = qty * (xs - es)
    perp_pnl = qty * (ep - xp)
    funding = float(np.sum(np.asarray(funding_rates, dtype=float))) * qty * ep
    fees = (check_non_negative("fee_spot", fee_spot) * qty * (es + xs)
            + check_non_negative("fee_perp", fee_perp) * qty * (ep + xp))
    net = spot_pnl + perp_pnl + funding - fees
    capital = notional + qty * ep / lev
    return {
        "spot_pnl": spot_pnl, "perp_pnl": perp_pnl, "basis_pnl": spot_pnl + perp_pnl,
        "funding": funding, "fees": fees, "net": net,
        "capital": capital, "return_on_capital": net / capital,
    }


def breakeven_funding_periods(avg_funding_rate, round_trip_fee, entry_basis=0.0):
    """Funding periods needed to pay back round-trip fees.

    ``(round_trip_fee - entry_basis) / avg_funding_rate`` where
    ``round_trip_fee`` is the total fee fraction of notional for opening and
    closing both legs and ``entry_basis`` the perp premium captured on
    convergence. Returns 0 if the entry basis already covers the fees and
    ``inf`` if funding is not positive.
    """
    rate = check_number("avg_funding_rate", avg_funding_rate)
    hurdle = check_non_negative("round_trip_fee", round_trip_fee) - check_number("entry_basis", entry_basis)
    if hurdle <= 0:
        return 0.0
    return hurdle / rate if rate > 0 else math.inf


def cross_exchange_funding_edge(rate_a, interval_a_hours, rate_b, interval_b_hours,
                                round_trip_fee=0.0, hold_hours=24.0):
    """Edge of holding opposite perp positions on two exchanges.

    Short the exchange with the higher normalised funding, long the other, and
    collect the spread. Assumes constant funding, equal notionals and no
    price divergence/slippage between the venues.

    :param round_trip_fee: total fee fraction of notional (open + close, both venues).
    :return: dict with ``short_exchange`` ("a" or "b"), spreads per 8h, the
        gross/net return over ``hold_hours`` and the annualised net edge.
    """
    hold = check_positive("hold_hours", hold_hours)
    a8 = normalize_funding(rate_a, interval_a_hours, 8.0)
    b8 = normalize_funding(rate_b, interval_b_hours, 8.0)
    short = "a" if a8 >= b8 else "b"
    spread8 = abs(a8 - b8)
    gross = spread8 * hold / 8.0
    net = gross - check_non_negative("round_trip_fee", round_trip_fee)
    return {
        "short_exchange": short, "long_exchange": "b" if short == "a" else "a",
        "spread_per_8h": spread8, "gross_return": gross, "net_return": net,
        "net_apr": net * HOURS_PER_YEAR / hold,
    }


def funding_statistics(rates, interval_hours=8.0):
    """Summary statistics of a funding series (per-interval decimals)."""
    arr = np.asarray(rates, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError("rates must contain at least one finite value")
    periods = HOURS_PER_YEAR / check_positive("interval_hours", interval_hours)
    std = float(arr.std(ddof=1)) if arr.size > 1 else float("nan")
    return {
        "count": int(arr.size), "mean": float(arr.mean()), "median": float(np.median(arr)),
        "std": std, "min": float(arr.min()), "max": float(arr.max()),
        "positive_fraction": float((arr > 0).mean()),
        "annualized_mean": float(arr.mean() * periods),
        "sharpe": float(arr.mean() / std * math.sqrt(periods)) if std and std > 1e-15 else float("nan"),
    }
