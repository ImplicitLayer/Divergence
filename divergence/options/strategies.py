"""Option strategies: net premium, expiry payoff and profit.

``bull_call_spread``, ``straddle`` ... return the **net premium paid today**
(positive = debit, negative = credit), *not* a profit. Use
:func:`strategy_payoff` / :func:`strategy_profit` with the matching
``*_legs`` helper to get the P&L at expiry.
"""
from dataclasses import dataclass

import numpy as np

from divergence._validation import check_number, check_option_type, check_positive
from divergence.options.pricing import black_scholes

__all__ = [
    "OptionLeg", "strategy_premium", "strategy_payoff", "strategy_profit",
    "bull_call_spread_legs", "bear_put_spread_legs", "straddle_legs",
    "strangle_legs", "iron_condor_legs", "covered_call_legs",
    "bull_call_spread", "bear_put_spread", "straddle", "strangle",
    "iron_condor", "covered_call",
]


@dataclass(frozen=True)
class OptionLeg:
    """One option position: ``quantity > 0`` long, ``< 0`` short."""
    strike: float
    option_type: str
    quantity: float = 1.0


def strategy_premium(legs, S, T, r, sigma, pricing_method=None):
    """Net premium of the legs (long legs cost, short legs pay)."""
    method = pricing_method or black_scholes
    return float(sum(leg.quantity * method(S, leg.strike, T, r, sigma, leg.option_type)
                     for leg in legs))


def strategy_payoff(legs, ST, stock=0.0):
    """Payoff at expiry (before premium) for terminal price(s) ``ST``.

    :param stock: units of the underlying held alongside the options.
    """
    ST = np.asarray(ST, dtype=float)
    total = stock * ST
    for leg in legs:
        k = check_positive("strike", leg.strike)
        kind = check_option_type(leg.option_type)
        intrinsic = np.maximum(ST - k, 0.0) if kind == "call" else np.maximum(k - ST, 0.0)
        total = total + leg.quantity * intrinsic
    return total if total.ndim else float(total)


def strategy_profit(legs, ST, premium, stock=0.0):
    """Profit at expiry = payoff - premium (ignores financing of the premium)."""
    return strategy_payoff(legs, ST, stock) - check_number("premium", premium)


def _ordered(name, *strikes, descending=False):
    pairs = zip(strikes, strikes[1:])
    ok = all((a > b) if descending else (a < b) for a, b in pairs)
    if not ok:
        order = "descending" if descending else "ascending"
        raise ValueError(f"{name}: strikes must be strictly {order}, got {strikes}")


def bull_call_spread_legs(K1, K2):
    """Long call ``K1``, short call ``K2`` (requires ``K1 < K2``)."""
    _ordered("bull_call_spread", K1, K2)
    return [OptionLeg(K1, "call", 1), OptionLeg(K2, "call", -1)]


def bear_put_spread_legs(K1, K2):
    """Long put ``K1`` (higher strike), short put ``K2`` (requires ``K1 > K2``)."""
    _ordered("bear_put_spread", K1, K2, descending=True)
    return [OptionLeg(K1, "put", 1), OptionLeg(K2, "put", -1)]


def straddle_legs(K):
    """Long call and long put at the same strike."""
    return [OptionLeg(K, "call", 1), OptionLeg(K, "put", 1)]


def strangle_legs(K1, K2):
    """Long call ``K1`` and long put ``K2`` (usually ``K2 < K1``)."""
    return [OptionLeg(K1, "call", 1), OptionLeg(K2, "put", 1)]


def iron_condor_legs(K1, K2, K3, K4):
    """Short iron condor, strikes ascending ``K1 < K2 < K3 < K4``.

    Long put ``K1``, short put ``K2``, short call ``K3``, long call ``K4``.
    """
    _ordered("iron_condor", K1, K2, K3, K4)
    return [OptionLeg(K1, "put", 1), OptionLeg(K2, "put", -1),
            OptionLeg(K3, "call", -1), OptionLeg(K4, "call", 1)]


def covered_call_legs(K):
    """Short call ``K``; pair with ``stock=1`` in :func:`strategy_payoff`."""
    return [OptionLeg(K, "call", -1)]


def bull_call_spread(S, K1, K2, T, r, sigma, pricing_method=None):
    """Net premium (debit) of a bull call spread (``K1 < K2``)."""
    return strategy_premium(bull_call_spread_legs(K1, K2), S, T, r, sigma, pricing_method)


def bear_put_spread(S, K1, K2, T, r, sigma, pricing_method=None):
    """Net premium (debit) of a bear put spread (``K1 > K2``)."""
    return strategy_premium(bear_put_spread_legs(K1, K2), S, T, r, sigma, pricing_method)


def straddle(S, K, T, r, sigma, pricing_method=None):
    """Net premium (debit) of a long straddle."""
    return strategy_premium(straddle_legs(K), S, T, r, sigma, pricing_method)


def strangle(S, K1, K2, T, r, sigma, pricing_method=None):
    """Net premium (debit) of a long strangle (call ``K1``, put ``K2``)."""
    return strategy_premium(strangle_legs(K1, K2), S, T, r, sigma, pricing_method)


def iron_condor(S, K1, K2, K3, K4, T, r, sigma, pricing_method=None):
    """Net premium of a short iron condor; negative = net credit received.

    Strikes must be ascending ``K1 < K2 < K3 < K4`` (see :func:`iron_condor_legs`).
    """
    return strategy_premium(iron_condor_legs(K1, K2, K3, K4), S, T, r, sigma, pricing_method)


def covered_call(S, K, T, r, sigma, pricing_method=None):
    """Net investment of a covered call: buy the stock, sell the call (``S - call``)."""
    return float(check_positive("S", S)
                 + strategy_premium(covered_call_legs(K), S, T, r, sigma, pricing_method))
