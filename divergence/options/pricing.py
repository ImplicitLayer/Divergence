"""European / American option pricing models.

Conventions: ``T`` in years, ``r`` and ``q`` continuously compounded annual
rates (risk-free rate and dividend yield), ``sigma`` annualised volatility
(0.2 == 20%).
"""
import math

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

from divergence._validation import (
    check_non_negative, check_number, check_option_type, check_positive,
    d1_d2, deprecated,
)

__all__ = [
    "black_scholes", "binomial_tree", "monte_carlo",
    "surface_volatility_price", "local_volatility", "stochastic_volatility",
]


def _intrinsic(S, K, option_type):
    return max(S - K, 0.0) if option_type == "call" else max(K - S, 0.0)


def black_scholes(S, K, T, r, sigma, option_type="call", q=0.0):
    """Black-Scholes-Merton price of a European option.

    :param S: spot price of the underlying.
    :param K: strike.
    :param T: time to expiry in years (``T == 0`` returns the intrinsic value).
    :param r: continuously compounded risk-free rate.
    :param sigma: annualised volatility (``sigma == 0`` returns the
        discounted forward intrinsic value).
    :param option_type: ``"call"`` or ``"put"``.
    :param q: continuous dividend yield (default 0).
    :return: option price (float).
    """
    option_type = check_option_type(option_type)
    S, K = check_positive("S", S), check_positive("K", K)
    T, sigma = check_non_negative("T", T), check_non_negative("sigma", sigma)
    r, q = check_number("r", r), check_number("q", q)

    if T == 0:
        return _intrinsic(S, K, option_type)
    fwd_s, disc_k = S * math.exp(-q * T), K * math.exp(-r * T)
    if sigma == 0:
        return max(fwd_s - disc_k, 0.0) if option_type == "call" else max(disc_k - fwd_s, 0.0)

    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    if option_type == "call":
        return float(fwd_s * norm.cdf(d1) - disc_k * norm.cdf(d2))
    return float(disc_k * norm.cdf(-d2) - fwd_s * norm.cdf(-d1))


def binomial_tree(S, K, T, r, sigma, N, option_type="call", q=0.0, american=False):
    """Cox-Ross-Rubinstein binomial tree.

    :param N: number of time steps (>= 1).
    :param american: allow early exercise (default: European).
    :return: option price (float).
    """
    option_type = check_option_type(option_type)
    S, K = check_positive("S", S), check_positive("K", K)
    T, sigma = check_non_negative("T", T), check_non_negative("sigma", sigma)
    r, q = check_number("r", r), check_number("q", q)
    if int(N) != N or N < 1:
        raise ValueError(f"N must be a positive integer, got {N!r}")
    N = int(N)

    if T == 0:
        return _intrinsic(S, K, option_type)
    if sigma == 0:
        raise ValueError("binomial_tree requires sigma > 0; use black_scholes for sigma == 0")

    dt = T / N
    step = sigma * math.sqrt(dt)
    u = math.exp(step)
    d = 1.0 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    if not 0.0 <= p <= 1.0:
        raise ValueError(
            f"risk-neutral probability {p:.4f} outside [0, 1]; increase N or sigma")
    disc = math.exp(-r * dt)

    def payoff(prices):
        return np.maximum(prices - K, 0.0) if option_type == "call" else np.maximum(K - prices, 0.0)

    j = np.arange(N + 1)                       # number of down moves at maturity
    values = payoff(S * np.exp((N - 2 * j) * step))
    for i in range(N - 1, -1, -1):
        values = disc * (p * values[:-1] + (1.0 - p) * values[1:])
        if american:
            j = np.arange(i + 1)
            values = np.maximum(values, payoff(S * np.exp((i - 2 * j) * step)))
    return float(values[0])


def monte_carlo(S, K, T, r, sigma, num_simulations=10000, option_type="call",
                q=0.0, seed=None, antithetic=True, return_std_error=False):
    """Monte Carlo price of a European option under GBM.

    Uses a private random generator (the global NumPy seed is never touched).

    :param num_simulations: number of paths (>= 2).
    :param seed: seed for reproducibility (``None`` = fresh entropy).
    :param antithetic: use antithetic variates (variance reduction).
    :param return_std_error: if True return ``(price, standard_error)``.
    """
    option_type = check_option_type(option_type)
    S, K = check_positive("S", S), check_positive("K", K)
    T, sigma = check_non_negative("T", T), check_non_negative("sigma", sigma)
    r, q = check_number("r", r), check_number("q", q)
    if int(num_simulations) != num_simulations or num_simulations < 2:
        raise ValueError(f"num_simulations must be an integer >= 2, got {num_simulations!r}")
    n = int(num_simulations)

    if T == 0:
        price = _intrinsic(S, K, option_type)
        return (price, 0.0) if return_std_error else price

    rng = np.random.default_rng(seed)
    drift = (r - q - 0.5 * sigma ** 2) * T
    vol = sigma * math.sqrt(T)

    def payoff(z):
        st = S * np.exp(drift + vol * z)
        return np.maximum(st - K, 0.0) if option_type == "call" else np.maximum(K - st, 0.0)

    if antithetic:
        z = rng.standard_normal((n + 1) // 2)
        samples = 0.5 * (payoff(z) + payoff(-z))
    else:
        samples = payoff(rng.standard_normal(n))
    disc = math.exp(-r * T)
    price = float(disc * samples.mean())
    if return_std_error:
        return price, float(disc * samples.std(ddof=1) / math.sqrt(len(samples)))
    return price


def surface_volatility_price(S, K, T, r, sigma_surface, option_type="call", q=0.0):
    """Black-Scholes price using the implied volatility of ``(K, T)`` read off a surface.

    :param sigma_surface: object with ``get_volatility(strike, expiry)``.

    This is a *sticky-strike* implied-volatility pricer. It is **not** a
    Dupire local-volatility model.
    """
    sigma = sigma_surface.get_volatility(K, T)
    return black_scholes(S, K, T, r, sigma, option_type, q)


def local_volatility(S, K, T, r, sigma_surface, option_type="call"):
    """Deprecated alias of :func:`surface_volatility_price`.

    The old implementation looked the volatility up at ``(S, T)`` (spot)
    instead of ``(K, T)`` (strike); the alias now uses the strike.
    """
    deprecated("local_volatility is deprecated: it was never a local-volatility "
               "model. Use surface_volatility_price.")
    return surface_volatility_price(S, K, T, r, sigma_surface, option_type)


def stochastic_volatility(S, K, T, r, v0, kappa, theta, sigma, rho=0.0,
                          option_type="call", q=0.0):
    """Heston (1993) European option price, semi-analytic (Fourier inversion).

    Deterministic, no simulation noise. Uses the numerically stable
    "little Heston trap" formulation of the characteristic function.

    :param v0: initial variance (``sigma_0 ** 2``).
    :param kappa: mean-reversion speed of the variance.
    :param theta: long-run variance.
    :param sigma: volatility of variance ("vol of vol").
    :param rho: correlation between spot and variance shocks, in [-1, 1].
    """
    option_type = check_option_type(option_type)
    S, K = check_positive("S", S), check_positive("K", K)
    T = check_non_negative("T", T)
    r, q = check_number("r", r), check_number("q", q)
    v0, theta = check_non_negative("v0", v0), check_non_negative("theta", theta)
    kappa, sigma = check_positive("kappa", kappa), check_positive("sigma", sigma)
    rho = check_number("rho", rho)
    if not -1.0 <= rho <= 1.0:
        raise ValueError(f"rho must be in [-1, 1], got {rho}")
    if T == 0:
        return _intrinsic(S, K, option_type)

    x, ln_k = math.log(S), math.log(K)

    def probability(j):
        uj, b = (0.5, kappa - rho * sigma) if j == 1 else (-0.5, kappa)

        def integrand(u):
            iu = 1j * u
            rsi = rho * sigma * iu
            d = np.sqrt((rsi - b) ** 2 - sigma ** 2 * (2 * uj * iu - u ** 2))
            g = (b - rsi - d) / (b - rsi + d)
            e = np.exp(-d * T)
            c = (r - q) * iu * T + (kappa * theta / sigma ** 2) * (
                (b - rsi - d) * T - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
            dd = (b - rsi - d) / sigma ** 2 * (1.0 - e) / (1.0 - g * e)
            return (np.exp(-iu * ln_k + c + dd * v0 + iu * x) / iu).real

        integral, _ = quad(integrand, 1e-10, np.inf, limit=500, epsabs=1e-12, epsrel=1e-10)
        return 0.5 + integral / math.pi

    fwd_s, disc_k = S * math.exp(-q * T), K * math.exp(-r * T)
    call = fwd_s * probability(1) - disc_k * probability(2)
    price = call if option_type == "call" else call - fwd_s + disc_k
    return float(max(price, 0.0))
