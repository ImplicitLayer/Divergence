"""Simple futures / spot trading strategy calculations (gross, before financing)."""
import numpy as np

from divergence._validation import (
    check_non_negative, check_number, check_positive,
)

__all__ = [
    "buy_and_hold", "arbitrage", "short_selling", "basis_hedge_pnl",
    "volatility_trading", "pairs_trading",
]


def buy_and_hold(prices, initial_investment):
    """Final value of ``initial_investment`` held from the first to the last price."""
    prices = np.asarray(prices, dtype=float)
    if prices.ndim != 1 or prices.size < 1:
        raise ValueError("prices must be a non-empty 1-D sequence")
    if not np.all(np.isfinite(prices)) or np.any(prices <= 0):
        raise ValueError("prices must be finite and positive")
    investment = check_non_negative("initial_investment", initial_investment)
    return float(investment / prices[0] * prices[-1])


def arbitrage(price_a, price_b, quantity, fee_rate=0.0):
    """Profit of buying the cheaper and selling the dearer of two quotes.

    ``|price_a - price_b| * quantity`` minus ``fee_rate`` charged on the
    notional of both legs; 0 if that is not positive (no trade).
    """
    a, b = check_positive("price_a", price_a), check_positive("price_b", price_b)
    qty = check_non_negative("quantity", quantity)
    fee = check_non_negative("fee_rate", fee_rate) * (a + b) * qty
    return max(abs(a - b) * qty - fee, 0.0)


def short_selling(initial_price, final_price, quantity):
    """P&L of a short sale: ``(initial - final) * quantity``."""
    return (check_positive("initial_price", initial_price)
            - check_positive("final_price", final_price)) * check_number("quantity", quantity)


def basis_hedge_pnl(futures_price, spot_price, hedge_ratio, quantity):
    """Locked-in basis P&L ``(F - S) * hedge_ratio * quantity`` (long spot, short futures).

    Renamed from ``strategies.cross_hedging``, which silently shadowed
    ``hedging.cross_hedging`` when both were star-imported.
    """
    return ((check_positive("futures_price", futures_price)
             - check_positive("spot_price", spot_price))
            * check_number("hedge_ratio", hedge_ratio) * check_number("quantity", quantity))


def volatility_trading(volatility_index, position_size, threshold):
    """Payoff of a long-volatility position struck at ``threshold``.

    ``position_size * max(volatility_index - threshold, 0)`` (vega-notional
    times the vol excess, like a volatility-swap payoff floored at zero).
    """
    vol = check_non_negative("volatility_index", volatility_index)
    return max(vol - check_non_negative("threshold", threshold), 0.0) * check_number("position_size", position_size)


def pairs_trading(price_a, price_b, quantity, threshold):
    """Expected gross profit of a pairs trade if the spread fully converges.

    Trades only when ``|price_a - price_b| > threshold`` (short the dearer,
    long the cheaper); profit = ``|spread| * quantity``, else 0.
    """
    spread = abs(check_positive("price_a", price_a) - check_positive("price_b", price_b))
    if spread > check_non_negative("threshold", threshold):
        return spread * check_non_negative("quantity", quantity)
    return 0.0
