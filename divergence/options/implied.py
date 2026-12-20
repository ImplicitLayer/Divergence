"""Black-76 pricing and implied-volatility solvers.

Black-76 prices an option on a *forward* ``F``:
``df * (F * N(d1) - K * N(d2))`` with ``df = exp(-r * T)``. It is the natural
model for crypto options, which are quoted against the expiry-matched
forward (Deribit uses ``r = 0``), and it is identical to Black-Scholes with
``F = S * exp((r - q) * T)``.
"""
import math

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from divergence._validation import (
    check_non_negative, check_number, check_option_type, check_positive,
)

__all__ = ["black76", "black76_vega", "implied_volatility", "implied_volatility_bs"]


def black76(F, K, T, sigma, option_type="call", r=0.0):
    """Black-76 price of a European option on the forward ``F``.

    ``T == 0`` returns the intrinsic value; ``sigma == 0`` the discounted
    forward intrinsic value.
    """
    option_type = check_option_type(option_type)
    F, K = check_positive("F", F), check_positive("K", K)
    T, sigma = check_non_negative("T", T), check_non_negative("sigma", sigma)
    r = check_number("r", r)
    df = math.exp(-r * T)
    sign = 1.0 if option_type == "call" else -1.0
    if T == 0 or sigma == 0:
        return df * max(sign * (F - K), 0.0)
    sd = sigma * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sd * sd) / sd
    d2 = d1 - sd
    return float(df * sign * (F * norm.cdf(sign * d1) - K * norm.cdf(sign * d2)))


def black76_vega(F, K, T, sigma, r=0.0):
    """Black-76 vega per 1.00 of volatility (same for calls and puts)."""
    F, K = check_positive("F", F), check_positive("K", K)
    T, sigma = check_positive("T", T), check_positive("sigma", sigma)
    r = check_number("r", r)
    sd = sigma * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sd * sd) / sd
    return float(math.exp(-r * T) * F * norm.pdf(d1) * math.sqrt(T))


def _solve_scalar(price, F, K, T, option_type, r, sigma_max):
    option_type = check_option_type(option_type)
    price = check_non_negative("price", price)
    F, K = check_positive("F", F), check_positive("K", K)
    T = check_positive("T", T)
    r = check_number("r", r)
    df = math.exp(-r * T)

    intrinsic = df * max(F - K, 0.0) if option_type == "call" else df * max(K - F, 0.0)
    upper = df * F if option_type == "call" else df * K
    scale = max(upper, 1e-12)
    if price < intrinsic - 1e-10 * scale:
        raise ValueError(f"price {price} is below the intrinsic value {intrinsic:.10g} (arbitrage)")
    if price >= upper:
        raise ValueError(f"price {price} is not below the upper bound {upper:.10g} (no finite IV)")

    # Solve with the out-of-the-money option (put-call parity): far better
    # conditioned, because the in-the-money price barely depends on sigma.
    if option_type == "call" and F > K:
        target, kind = price - df * (F - K), "put"
    elif option_type == "put" and K > F:
        target, kind = price - df * (K - F), "call"
    else:
        target, kind = price, option_type
    if target <= 1e-14 * scale:
        return 0.0

    def objective(sigma):
        return black76(F, K, T, sigma, kind, r) - target

    lo, hi = 1e-8, float(sigma_max)
    if objective(hi) < 0:
        raise ValueError(f"implied volatility exceeds sigma_max={sigma_max}")
    if objective(lo) > 0:
        return 0.0
    return float(brentq(objective, lo, hi, xtol=1e-14, rtol=1e-13, maxiter=300))


def implied_volatility(price, F, K, T, option_type="call", r=0.0, *,
                       errors="raise", sigma_max=20.0):
    """Implied volatility of a European option on the forward ``F`` (Black-76).

    Accepts scalars or broadcastable arrays. In-the-money quotes are
    converted to the equivalent out-of-the-money price by put-call parity
    before solving.

    :param price: option price in the same currency as ``F`` and ``K``
        (convert coin-quoted prices first, e.g. ``price_btc * F`` on Deribit).
    :param errors: ``"raise"`` (default) raises ``ValueError`` for prices that
        violate no-arbitrage bounds; ``"nan"`` returns NaN for those entries.
    :param sigma_max: upper search bound for the volatility.
    :return: float for scalar input, ``numpy`` array otherwise. A price equal to
        the intrinsic value gives ``0.0``.
    """
    if errors not in ("raise", "nan"):
        raise ValueError("errors must be 'raise' or 'nan'")
    arrays = np.broadcast_arrays(*(np.asarray(x) for x in (price, F, K, T, option_type)))
    out = np.empty(arrays[0].shape, dtype=float)
    for idx in np.ndindex(out.shape):
        p, f, k, t, kind = (a[idx].item() if hasattr(a[idx], "item") else a[idx] for a in arrays)
        try:
            out[idx] = _solve_scalar(p, f, k, t, kind, r, sigma_max)
        except ValueError:
            if errors == "raise":
                raise
            out[idx] = np.nan
    return float(out) if out.ndim == 0 else out


def implied_volatility_bs(price, S, K, T, r, option_type="call", q=0.0, **kwargs):
    """Implied volatility for Black-Scholes-Merton inputs (spot ``S``, yield ``q``)."""
    S = np.asarray(S, dtype=float)
    F = S * np.exp((np.asarray(r, dtype=float) - np.asarray(q, dtype=float)) * np.asarray(T, dtype=float))
    return implied_volatility(price, F, K, T, option_type, r, **kwargs)
