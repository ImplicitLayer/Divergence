"""Option hedging.

Sign convention for every returned hedge: **positive = buy / go long,
negative = sell / go short.** A hedge is the trade that neutralises the
corresponding Greek of the position being hedged.

The position being hedged is ``num_options`` options (negative = short)
with ``contract_multiplier`` units of underlying per option. If
``num_options`` is omitted it is derived from ``portfolio_value`` as
``portfolio_value / option_price`` (i.e. a long portfolio made entirely of
this option), which matches the historical behaviour of this module.
"""
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.stats import norm

from divergence._validation import (
    check_non_negative, check_number, check_option_type, check_positive,
)
from divergence.options.greeks import delta, gamma, vega
from divergence.options.pricing import black_scholes

__all__ = [
    "HedgeOption", "delta_hedging", "gamma_hedging", "vega_hedging",
    "portfolio_hedging", "simulate_delta_hedge",
]


@dataclass(frozen=True)
class HedgeOption:
    """An option used as a hedging instrument.

    :param K: strike.
    :param T: time to expiry in years.
    :param option_type: ``"call"`` or ``"put"``.
    :param sigma: its volatility (defaults to the hedged option's sigma).
    """
    K: float
    T: float
    option_type: str = "call"
    sigma: Optional[float] = None


def _position_size(S, K, T, r, sigma, option_type, portfolio_value,
                   pricing_method, num_options, q):
    if num_options is not None:
        return check_number("num_options", num_options)
    portfolio_value = check_number("portfolio_value", portfolio_value)
    method = pricing_method or black_scholes
    price = method(S, K, T, r, sigma, option_type, q=q) if q else method(S, K, T, r, sigma, option_type)
    if price <= 0:
        raise ValueError("option price is zero; pass num_options explicitly")
    return portfolio_value / price


def _hedge_greeks(h, S, r, sigma, q):
    if not isinstance(h, HedgeOption):
        raise TypeError("hedge options must be HedgeOption instances")
    option_type = check_option_type(h.option_type)
    s = sigma if h.sigma is None else h.sigma
    return {
        "delta": delta(S, h.K, h.T, r, s, option_type, q),
        "gamma": gamma(S, h.K, h.T, r, s, q),
        "vega": vega(S, h.K, h.T, r, s, q),
    }


def delta_hedging(S, K, T, r, sigma, option_type="call", portfolio_value=100000,
                  pricing_method=None, *, num_options=None,
                  contract_multiplier=1.0, q=0.0):
    """Units of the underlying to hold so that the position is delta-neutral.

    ``-delta * num_options * contract_multiplier``: for a long call this is
    negative (short the underlying).
    """
    option_type = check_option_type(option_type)
    n = _position_size(S, K, T, r, sigma, option_type, portfolio_value,
                       pricing_method, num_options, q)
    m = check_positive("contract_multiplier", contract_multiplier)
    return -delta(S, K, T, r, sigma, option_type, q) * n * m


def _neutralise(position_greek, hedge_greek, name):
    if abs(hedge_greek) < 1e-14:
        raise ValueError(f"hedge option has (numerically) zero {name}; choose another strike/expiry")
    return -position_greek / hedge_greek


def gamma_hedging(S, K, T, r, sigma, option_type="call", portfolio_value=100000,
                  pricing_method=None, *, hedge_option=None, num_options=None,
                  contract_multiplier=1.0, q=0.0):
    """Number of ``hedge_option`` contracts that make the position gamma-neutral.

    Gamma cannot be hedged with the underlying (its gamma is zero), so a
    :class:`HedgeOption` is required. The result changes the position's delta;
    re-hedge delta afterwards (see :func:`portfolio_hedging`).
    """
    if hedge_option is None:
        raise ValueError("gamma hedging needs a hedge_option (an option with non-zero gamma)")
    option_type = check_option_type(option_type)
    n = _position_size(S, K, T, r, sigma, option_type, portfolio_value,
                       pricing_method, num_options, q)
    position = gamma(S, K, T, r, sigma, q) * n
    return _neutralise(position, _hedge_greeks(hedge_option, S, r, sigma, q)["gamma"], "gamma")


def vega_hedging(S, K, T, r, sigma, option_type="call", portfolio_value=100000,
                 pricing_method=None, *, hedge_option=None, num_options=None,
                 contract_multiplier=1.0, q=0.0):
    """Number of ``hedge_option`` contracts that make the position vega-neutral."""
    if hedge_option is None:
        raise ValueError("vega hedging needs a hedge_option (an option with non-zero vega)")
    option_type = check_option_type(option_type)
    n = _position_size(S, K, T, r, sigma, option_type, portfolio_value,
                       pricing_method, num_options, q)
    position = vega(S, K, T, r, sigma, q) * n
    return _neutralise(position, _hedge_greeks(hedge_option, S, r, sigma, q)["vega"], "vega")


def portfolio_hedging(S, K, T, r, sigma, option_type="call", portfolio_value=100000,
                      pricing_method=None, *, hedge_options=None, num_options=None,
                      contract_multiplier=1.0, q=0.0):
    """Delta-, gamma- and vega-neutralise the position.

    :param hedge_options: a pair of :class:`HedgeOption` (needs two
        instruments to neutralise both gamma and vega).
    :return: ``{"hedge_option_1": n1, "hedge_option_2": n2, "underlying": units}``
        - contracts of each hedge option and units of the underlying.
    """
    if hedge_options is None or len(hedge_options) != 2:
        raise ValueError("portfolio_hedging needs exactly two hedge options")
    option_type = check_option_type(option_type)
    n = _position_size(S, K, T, r, sigma, option_type, portfolio_value,
                       pricing_method, num_options, q)
    h1, h2 = (_hedge_greeks(h, S, r, sigma, q) for h in hedge_options)

    matrix = np.array([[h1["gamma"], h2["gamma"]], [h1["vega"], h2["vega"]]])
    if abs(np.linalg.det(matrix)) < 1e-12:
        raise ValueError("hedge options are (nearly) collinear in gamma/vega; choose different ones")
    target = -n * np.array([gamma(S, K, T, r, sigma, q), vega(S, K, T, r, sigma, q)])
    n1, n2 = np.linalg.solve(matrix, target)

    delta_total = (n * delta(S, K, T, r, sigma, option_type, q)
                   + n1 * h1["delta"] + n2 * h2["delta"])
    return {
        "hedge_option_1": float(n1),
        "hedge_option_2": float(n2),
        "underlying": float(-delta_total * contract_multiplier),
    }


def simulate_delta_hedge(S0, K, T, r, sigma, option_type="call", n_steps=252,
                         n_paths=10000, seed=None, transaction_cost=0.0, q=0.0,
                         drift=None):
    """Monte Carlo P&L of a *short* option that is delta-hedged discretely.

    The seller receives the Black-Scholes premium, holds ``delta`` units of the
    underlying and rebalances at ``n_steps`` equally spaced dates.

    :param transaction_cost: proportional cost per unit of traded notional.
    :param drift: real-world drift of the underlying (default ``r - q``).
    :return: array of terminal P&L per path, valued at time ``T`` (premium
        and cash are compounded at ``r``). Its mean is ~0 and its dispersion
        shrinks as ``n_steps`` grows when hedging is correct.
    """
    option_type = check_option_type(option_type)
    S0, K = check_positive("S0", S0), check_positive("K", K)
    T, sigma = check_positive("T", T), check_positive("sigma", sigma)
    r, q = check_number("r", r), check_number("q", q)
    transaction_cost = check_non_negative("transaction_cost", transaction_cost)
    n_steps, n_paths = int(n_steps), int(n_paths)
    if n_steps < 1 or n_paths < 1:
        raise ValueError("n_steps and n_paths must be >= 1")
    mu = (r - q) if drift is None else check_number("drift", drift)

    rng = np.random.default_rng(seed)
    dt = T / n_steps
    sign = 1.0 if option_type == "call" else -1.0

    def bs_delta(s, tau):
        d1 = (np.log(s / K) + (r - q + 0.5 * sigma ** 2) * tau) / (sigma * math.sqrt(tau))
        return sign * math.exp(-q * tau) * norm.cdf(sign * d1)

    S = np.full(n_paths, S0)
    shares = bs_delta(S, T)
    cash = black_scholes(S0, K, T, r, sigma, option_type, q) - shares * S0
    cash = cash - transaction_cost * np.abs(shares) * S
    for i in range(1, n_steps + 1):
        z = rng.standard_normal(n_paths)
        S_new = S * np.exp((mu - 0.5 * sigma ** 2) * dt + sigma * math.sqrt(dt) * z)
        cash = cash * math.exp(r * dt) + shares * S * (math.exp(q * dt) - 1.0)   # carry + dividends
        S = S_new
        if i < n_steps:
            new_shares = bs_delta(S, T - i * dt)
            trade = new_shares - shares
            cash = cash - trade * S - transaction_cost * np.abs(trade) * S
            shares = new_shares
    payoff = np.maximum(S - K, 0.0) if option_type == "call" else np.maximum(K - S, 0.0)
    return cash + shares * S - payoff
