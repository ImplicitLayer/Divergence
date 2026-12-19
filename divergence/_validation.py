"""Internal helpers: argument validation and shared Black-Scholes algebra.

Nothing here is part of the public API.
"""
import math
import warnings

VALID_OPTION_TYPES = ("call", "put")


def check_option_type(option_type):
    """Return the normalised option type ("call" / "put") or raise ValueError."""
    if not isinstance(option_type, str) or option_type.lower() not in VALID_OPTION_TYPES:
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    return option_type.lower()


def _finite(name, value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}") from None
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def check_positive(name, value):
    value = _finite(name, value)
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return value


def check_non_negative(name, value):
    value = _finite(name, value)
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def check_number(name, value):
    return _finite(name, value)


def check_rate(name, value):
    """A discount / interest rate: any finite number strictly above -100%."""
    value = _finite(name, value)
    if value <= -1.0:
        raise ValueError(f"{name} must be > -1 (i.e. -100%), got {value}")
    return value


def n_periods(years, frequency):
    """Number of payment periods = years * frequency; must be a whole number."""
    years = check_positive("maturity", years)
    frequency = check_positive("payment_frequency", frequency)
    n = years * frequency
    if abs(n - round(n)) > 1e-9:
        raise ValueError(
            f"maturity * payment_frequency must be a whole number of periods, got {n}")
    return int(round(n))


def deprecated(message):
    warnings.warn(message, DeprecationWarning, stacklevel=3)


def d1_d2(S, K, T, r, sigma, q=0.0):
    """Black-Scholes d1 and d2 (requires T > 0 and sigma > 0)."""
    sqrt_t = math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqrt_t)
    return d1, d1 - sigma * sqrt_t
