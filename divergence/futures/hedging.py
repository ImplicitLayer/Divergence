"""Futures hedging.

Position model: you are **long** ``quantity`` units of the spot asset and
**short** futures against it (a short hedge). Entering at spot ``S`` and
futures ``F`` with full convergence at expiry locks in ``(F - S)`` per hedged
unit (the *basis*, i.e. cash-and-carry profit when ``F > S``). Commission is
charged on the **notional traded** in futures (``F * hedged_quantity``),
not on profit.

If ``contract_size`` is given, the hedge is rounded to a whole number of
contracts (see :func:`hedge_contracts`) and P&L uses the actually hedged
quantity.
"""
import math

from divergence._validation import (
    check_non_negative, check_number, check_positive, deprecated,
)

__all__ = [
    "calculate_commission", "hedge_contracts", "minimum_variance_hedge_ratio",
    "annualized_basis", "direct_hedging", "partial_hedging", "full_hedging",
    "indirect_hedging", "cross_hedging", "options_hedging",
    "long_term_hedging", "short_term_hedging",
]


def calculate_commission(amount, commission_rate):
    """Commission on a traded notional ``amount`` (``|amount| * rate``)."""
    return abs(check_number("amount", amount)) * check_non_negative("commission_rate", commission_rate)


def hedge_contracts(quantity, contract_size, hedge_ratio=1.0):
    """Whole number of futures contracts needed (rounded to nearest)."""
    q = check_number("quantity", quantity)
    size = check_positive("contract_size", contract_size)
    h = check_number("hedge_ratio", hedge_ratio)
    return int(round(q * h / size))


def minimum_variance_hedge_ratio(correlation, sigma_spot, sigma_futures):
    """Minimum-variance hedge ratio ``h* = rho * sigma_S / sigma_F``."""
    rho = check_number("correlation", correlation)
    if not -1.0 <= rho <= 1.0:
        raise ValueError(f"correlation must be in [-1, 1], got {rho}")
    return rho * check_non_negative("sigma_spot", sigma_spot) / check_positive("sigma_futures", sigma_futures)


def annualized_basis(spot_price, futures_price, time_to_expiration):
    """Annualised simple basis return ``(F / S - 1) / T``."""
    S = check_positive("spot_price", spot_price)
    F = check_positive("futures_price", futures_price)
    T = check_positive("time_to_expiration", time_to_expiration)
    return (F / S - 1.0) / T


def _locked_pnl(spot_price, futures_price, quantity, hedge_ratio, commission_rate,
                contract_size):
    S = check_positive("spot_price", spot_price)
    F = check_positive("futures_price", futures_price)
    qty = check_number("quantity", quantity)
    h = check_number("hedge_ratio", hedge_ratio)
    if not 0.0 <= h <= 1.0:
        raise ValueError(f"hedge_ratio must be in [0, 1], got {h}")
    hedged = qty * h
    if contract_size is not None:
        hedged = hedge_contracts(qty, contract_size, h) * contract_size
    gross = (F - S) * hedged
    return gross - calculate_commission(F * hedged, commission_rate)


def direct_hedging(spot_price, futures_price, quantity, commission_rate, contract_size=None):
    """Locked-in P&L of a fully hedged long spot / short futures position, net of commission."""
    return _locked_pnl(spot_price, futures_price, quantity, 1.0, commission_rate, contract_size)


def full_hedging(spot_price, futures_price, quantity, commission_rate, contract_size=None):
    """Same as :func:`direct_hedging` (hedge ratio 1)."""
    return _locked_pnl(spot_price, futures_price, quantity, 1.0, commission_rate, contract_size)


def partial_hedging(spot_price, futures_price, quantity, hedge_ratio, commission_rate,
                    contract_size=None):
    """Locked-in P&L when only ``hedge_ratio`` (0..1) of the position is hedged.

    The unhedged remainder carries open price risk and contributes 0 at the
    current mark.
    """
    return _locked_pnl(spot_price, futures_price, quantity, hedge_ratio, commission_rate, contract_size)


def indirect_hedging(spot_price_a, futures_price_a, quantity_a,
                     spot_price_b, futures_price_b, quantity_b, commission_rate):
    """Sum of two independent fully hedged positions (A and B)."""
    return (_locked_pnl(spot_price_a, futures_price_a, quantity_a, 1.0, commission_rate, None)
            + _locked_pnl(spot_price_b, futures_price_b, quantity_b, 1.0, commission_rate, None))


def cross_hedging(spot_price_a, futures_price_a, quantity_a,
                  spot_price_b, futures_price_b, quantity_b, commission_rate):
    """Alias of :func:`indirect_hedging` (two assets, each hedged against its own futures)."""
    return indirect_hedging(spot_price_a, futures_price_a, quantity_a,
                            spot_price_b, futures_price_b, quantity_b, commission_rate)


def options_hedging(spot_price, option_price, quantity, commission_rate, strike_price=None):
    """Worst-case P&L of a protective put at expiry, net of commission.

    Long ``quantity`` of the asset bought at ``spot_price`` plus long puts with
    strike ``strike_price`` bought at premium ``option_price`` each: the loss is
    capped at ``(strike - spot - premium) * quantity``. Commission is charged
    on the premium paid.

    ``strike_price`` is required (the old version had no strike and returned
    ``(spot - premium) * quantity``, which is not a hedge result).
    """
    if strike_price is None:
        raise ValueError("options_hedging now requires strike_price (protective put strike)")
    S = check_positive("spot_price", spot_price)
    K = check_positive("strike_price", strike_price)
    premium = check_non_negative("option_price", option_price)
    qty = check_number("quantity", quantity)
    gross = (K - S - premium) * qty
    return gross - calculate_commission(premium * qty, commission_rate)


def long_term_hedging(spot_price, futures_price, quantity, time_period, commission_rate):
    """Deprecated: ``time_period`` had no financial meaning; equals :func:`direct_hedging`."""
    deprecated("long_term_hedging is deprecated: time_period was multiplied into the P&L "
               "without justification. Use direct_hedging / annualized_basis.")
    check_positive("time_period", time_period)
    return direct_hedging(spot_price, futures_price, quantity, commission_rate)


def short_term_hedging(spot_price, futures_price, quantity, time_period, commission_rate):
    """Deprecated: identical to :func:`long_term_hedging`."""
    deprecated("short_term_hedging is deprecated: time_period was multiplied into the P&L "
               "without justification. Use direct_hedging / annualized_basis.")
    check_positive("time_period", time_period)
    return direct_hedging(spot_price, futures_price, quantity, commission_rate)
