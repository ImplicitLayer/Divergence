"""Black-Scholes-Merton Greeks for European options.

Unit conventions (the same as the underlying formulas, no rescaling):

* ``delta``  - per 1.0 change in the underlying price
* ``gamma``  - per 1.0 change in the underlying price (change of delta)
* ``vega``   - per 1.00 (= 100 volatility points) change in ``sigma``;
  divide by 100 for "per 1%"
* ``theta``  - per year (calendar); divide by 365 for "per day"
* ``rho``    - per 1.00 (= 100 percentage points) change in ``r``;
  divide by 100 for "per 1%"

All functions need ``T > 0`` and ``sigma > 0`` (Greeks are undefined at
expiry or with zero volatility) and support a dividend yield ``q``.
"""
import math

from scipy.stats import norm

from divergence._validation import (
    check_number, check_option_type, check_positive, d1_d2,
)

__all__ = ["delta", "gamma", "theta", "vega", "rho", "greeks_summary"]


def _prepare(S, K, T, r, sigma, q):
    S, K = check_positive("S", S), check_positive("K", K)
    T, sigma = check_positive("T", T), check_positive("sigma", sigma)
    r, q = check_number("r", r), check_number("q", q)
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    return S, K, T, r, sigma, q, d1, d2


def delta(S, K, T, r, sigma, option_type="call", q=0.0):
    """Delta of a European option."""
    option_type = check_option_type(option_type)
    S, K, T, r, sigma, q, d1, _ = _prepare(S, K, T, r, sigma, q)
    if option_type == "call":
        return float(math.exp(-q * T) * norm.cdf(d1))
    return float(-math.exp(-q * T) * norm.cdf(-d1))


def gamma(S, K, T, r, sigma, q=0.0):
    """Gamma of a European option (identical for calls and puts)."""
    S, K, T, r, sigma, q, d1, _ = _prepare(S, K, T, r, sigma, q)
    return float(math.exp(-q * T) * norm.pdf(d1) / (S * sigma * math.sqrt(T)))


def theta(S, K, T, r, sigma, option_type="call", q=0.0):
    """Theta of a European option, per year."""
    option_type = check_option_type(option_type)
    S, K, T, r, sigma, q, d1, d2 = _prepare(S, K, T, r, sigma, q)
    decay = -S * math.exp(-q * T) * norm.pdf(d1) * sigma / (2.0 * math.sqrt(T))
    if option_type == "call":
        return float(decay - r * K * math.exp(-r * T) * norm.cdf(d2)
                     + q * S * math.exp(-q * T) * norm.cdf(d1))
    return float(decay + r * K * math.exp(-r * T) * norm.cdf(-d2)
                 - q * S * math.exp(-q * T) * norm.cdf(-d1))


def vega(S, K, T, r, sigma, q=0.0):
    """Vega of a European option per 1.00 of volatility (identical for calls and puts)."""
    S, K, T, r, sigma, q, d1, _ = _prepare(S, K, T, r, sigma, q)
    return float(S * math.exp(-q * T) * norm.pdf(d1) * math.sqrt(T))


def rho(S, K, T, r, sigma, option_type="call", q=0.0):
    """Rho of a European option per 1.00 of the risk-free rate."""
    option_type = check_option_type(option_type)
    S, K, T, r, sigma, q, _, d2 = _prepare(S, K, T, r, sigma, q)
    if option_type == "call":
        return float(K * T * math.exp(-r * T) * norm.cdf(d2))
    return float(-K * T * math.exp(-r * T) * norm.cdf(-d2))


def greeks_summary(S, K, T, r, sigma, option_type="call", q=0.0):
    """Dictionary with Delta, Gamma, Theta, Vega and Rho."""
    return {
        "Delta": delta(S, K, T, r, sigma, option_type, q),
        "Gamma": gamma(S, K, T, r, sigma, q),
        "Theta": theta(S, K, T, r, sigma, option_type, q),
        "Vega": vega(S, K, T, r, sigma, q),
        "Rho": rho(S, K, T, r, sigma, option_type, q),
    }
