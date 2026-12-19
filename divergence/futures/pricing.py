"""Futures / forward pricing.

``T`` in years, rates continuously compounded.
"""
import math

from scipy.stats import norm

from divergence._validation import (
    check_non_negative, check_number, check_positive, deprecated,
)

__all__ = [
    "calculate_forward_price", "calculate_cost_of_carry_price",
    "calculate_kaplan_sharpe_price", "calculate_hanna_price",
    "calculate_gaussian_price",
]


def calculate_forward_price(spot_price, risk_free_rate, time_to_expiration,
                            dividend_yield=0.0):
    """No-arbitrage forward/futures price ``F = S * exp((r - q) * T)``."""
    S = check_positive("spot_price", spot_price)
    r = check_number("risk_free_rate", risk_free_rate)
    q = check_number("dividend_yield", dividend_yield)
    T = check_non_negative("time_to_expiration", time_to_expiration)
    return S * math.exp((r - q) * T)


def calculate_cost_of_carry_price(spot_price, storage_cost, risk_free_rate,
                                  time_to_expiration, dividends=0.0):
    """Cost-of-carry futures price with storage costs and income.

    ``F = (S + PV(storage) - PV(income)) * exp(r * T)`` which equals
    ``S * exp(rT) + u * (exp(rT) - 1) / r - d``.

    :param storage_cost: ``u`` - storage cost per year (currency units),
        paid continuously over the life of the contract.
    :param dividends: ``d`` - cash income (dividends) received on the
        expiry date, in currency units.
    """
    S = check_positive("spot_price", spot_price)
    u = check_number("storage_cost", storage_cost)
    r = check_number("risk_free_rate", risk_free_rate)
    T = check_non_negative("time_to_expiration", time_to_expiration)
    d = check_number("dividends", dividends)
    compounding = math.exp(r * T)
    storage_fv = u * T if abs(r) < 1e-12 else u * (compounding - 1.0) / r
    return S * compounding + storage_fv - d


def calculate_kaplan_sharpe_price(spot_price, strike_price, risk_free_rate,
                                  time_to_expiration):
    """Deprecated: plain ``S * exp(r * T)``; ``strike_price`` is ignored.

    There is no "Kaplan-Sharpe" futures model; use
    :func:`calculate_forward_price`.
    """
    deprecated("calculate_kaplan_sharpe_price is deprecated (it ignores strike_price "
               "and is just the forward price); use calculate_forward_price.")
    return calculate_forward_price(spot_price, risk_free_rate, time_to_expiration)


def calculate_hanna_price(spot_price, demand_factor, supply_factor):
    """Deprecated heuristic ``S * (1 + demand - supply)``.

    This is an ad-hoc rule of thumb, not an arbitrage-free pricing model.
    """
    deprecated("calculate_hanna_price is an ad-hoc heuristic, not a pricing model.")
    S = check_positive("spot_price", spot_price)
    return S * (1 + check_number("demand_factor", demand_factor)
                - check_number("supply_factor", supply_factor))


def calculate_gaussian_price(spot_price, volatility, time_to_expiration, quantile=0.5):
    """Quantile of the Gaussian approximation of the price at expiry.

    ``S * (1 + sigma * sqrt(T) * z_q)`` with ``z_q = norm.ppf(quantile)``,
    i.e. a driftless normal distribution of the terminal price whose standard
    deviation is ``S * sigma * sqrt(T)``. With the default ``quantile=0.5``
    this is the median (= ``spot_price``); use e.g. ``0.05``/``0.95`` for a
    90% price band. It is a *risk* estimate, not a fair-value futures price
    (see :func:`calculate_forward_price` for that).
    """
    S = check_positive("spot_price", spot_price)
    sigma = check_non_negative("volatility", volatility)
    T = check_non_negative("time_to_expiration", time_to_expiration)
    q = check_number("quantile", quantile)
    if not 0.0 < q < 1.0:
        raise ValueError(f"quantile must be in (0, 1), got {q}")
    return float(S * (1.0 + sigma * math.sqrt(T) * norm.ppf(q)))
