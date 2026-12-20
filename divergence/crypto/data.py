"""ccxt adapters: funding rates, funding history and option chains -> pandas.

Every function takes an *exchange object* (anything with the ccxt unified
interface), so you can pass a configured ``ccxt`` instance, a wrapper with
rate limiting, or a fake in tests. Nothing here needs API keys: all calls are
public market-data endpoints.

Which unified methods exist depends on the exchange: check
``exchange.has["fetchFundingRates"]``, ``["fetchFundingRateHistory"]`` and
``["fetchOptionChain"]``. The option-chain parsing is built around Deribit's
format (coin-quoted marks, ``underlyingPrice`` = expiry-matched forward); other
venues may need ``coin_quoted`` / their own adapter.
"""
import math
import re
import time
import warnings
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from divergence._validation import check_positive
from divergence.crypto.volatility import SVISurface, fit_svi
from divergence.options.implied import implied_volatility

__all__ = [
    "make_exchange", "FundingSnapshot", "fetch_funding_snapshots",
    "fetch_funding_history", "infer_interval_hours", "fetch_option_quotes",
    "add_implied_vols", "fit_surface",
]

SECONDS_PER_YEAR = 365.0 * 24 * 3600


def make_exchange(name, **options):
    """Instantiate a ccxt exchange by id (``"binance"``, ``"bybit"``, ``"deribit"``...).

    Needs the optional dependency: ``pip install ccxt`` (``pip install divergence[crypto]``).
    ``options`` are passed to the ccxt constructor (e.g. ``{"enableRateLimit": True}``).
    """
    try:
        import ccxt
    except ImportError as exc:                                        # pragma: no cover
        raise ImportError("ccxt is required: pip install ccxt") from exc
    if name not in ccxt.exchanges:
        raise ValueError(f"unknown ccxt exchange id {name!r}")
    options = {"enableRateLimit": True, **options}
    return getattr(ccxt, name)(options)


def _parse_interval_hours(value, default):
    """``'8h'`` -> 8.0, ``'30m'`` -> 0.5, numbers pass through; otherwise ``default``."""
    if value is None:
        return float(default)
    if isinstance(value, (int, float)):
        return float(value)
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([hm])\s*", str(value).lower())
    if not match:
        return float(default)
    number = float(match.group(1))
    return number if match.group(2) == "h" else number / 60.0


@dataclass(frozen=True)
class FundingSnapshot:
    """Current funding data for one perpetual."""
    exchange: str
    symbol: str
    funding_rate: float          # per interval, decimal
    interval_hours: float
    mark_price: Optional[float]
    index_price: Optional[float]
    next_funding_ms: Optional[int]
    timestamp_ms: Optional[int]

    @property
    def annualized(self):
        return self.funding_rate * 8760.0 / self.interval_hours

    @property
    def basis(self):
        if self.mark_price and self.index_price:
            return self.mark_price / self.index_price - 1.0
        return None


def _snapshot(exchange, data, default_interval_hours):
    rate = data.get("fundingRate")
    if rate is None:
        return None
    return FundingSnapshot(
        exchange=getattr(exchange, "id", "unknown"),
        symbol=data.get("symbol"),
        funding_rate=float(rate),
        interval_hours=_parse_interval_hours(data.get("interval"), default_interval_hours),
        mark_price=data.get("markPrice"),
        index_price=data.get("indexPrice"),
        next_funding_ms=data.get("fundingTimestamp"),
        timestamp_ms=data.get("timestamp"),
    )


def fetch_funding_snapshots(exchange, symbols=None, default_interval_hours=8.0,
                            skip_errors=True) -> List[FundingSnapshot]:
    """Current funding rates for ``symbols`` (all perpetuals if the exchange supports it).

    Uses the bulk ``fetch_funding_rates`` when the exchange natively supports it,
    otherwise one ``fetch_funding_rate`` call per symbol. The interval comes from the
    exchange response when present, else ``default_interval_hours`` (**check this
    for non-default intervals**). Symbols that error are skipped with a warning
    unless ``skip_errors=False``.
    """
    has = getattr(exchange, "has", {}) or {}
    results = []
    if has.get("fetchFundingRates") is True:
        raw = exchange.fetch_funding_rates(symbols) if symbols else exchange.fetch_funding_rates()
        items = list(raw.values()) if isinstance(raw, dict) else list(raw)
        for data in items:
            snap = _snapshot(exchange, data, default_interval_hours)
            if snap is not None:
                results.append(snap)
        return results
    if not symbols:
        raise ValueError("this exchange has no bulk funding endpoint: pass `symbols`")
    for symbol in symbols:
        try:
            snap = _snapshot(exchange, exchange.fetch_funding_rate(symbol), default_interval_hours)
        except Exception as exc:                                       # noqa: BLE001
            if not skip_errors:
                raise
            warnings.warn(f"funding rate for {symbol} failed: {exc}", RuntimeWarning, stacklevel=2)
            continue
        if snap is not None:
            results.append(snap)
    return results


def fetch_funding_history(exchange, symbol, since=None, limit=None, max_pages=50):
    """Funding-rate history as a DataFrame ``[timestamp (UTC), rate]``.

    Pages forward from ``since`` (ms) until the exchange stops returning new rows
    or ``max_pages`` is reached; sorted, de-duplicated.
    """
    if not (getattr(exchange, "has", {}) or {}).get("fetchFundingRateHistory"):
        raise NotImplementedError(f"{getattr(exchange, 'id', exchange)} has no fetchFundingRateHistory")
    rows, cursor, last_seen = [], since, None
    for _ in range(int(max_pages)):
        page = exchange.fetch_funding_rate_history(symbol, cursor, limit)
        if not page:
            break
        rows.extend(page)
        newest = max(r["timestamp"] for r in page)
        if last_seen is not None and newest <= last_seen:
            break
        last_seen = newest
        cursor = newest + 1
        if limit is None or len(page) < limit:
            break
    frame = pd.DataFrame(
        {"timestamp": [r["timestamp"] for r in rows], "rate": [r["fundingRate"] for r in rows]})
    if frame.empty:
        return pd.DataFrame({"timestamp": pd.to_datetime([], utc=True), "rate": pd.Series(dtype=float)})
    frame = frame.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="ms", utc=True)
    return frame


def infer_interval_hours(history, snap_to=(1, 2, 4, 8, 12, 24)):
    """Funding interval in hours from a history frame (median gap, snapped to a standard value)."""
    if len(history) < 2:
        raise ValueError("need at least two funding observations")
    gaps = history["timestamp"].diff().dropna().dt.total_seconds() / 3600.0
    median = float(gaps.median())
    return float(min(snap_to, key=lambda h: abs(h - median)))


def fetch_option_quotes(exchange, code="BTC", now_ms=None, coin_quoted=None):
    """Option chain for ``code`` as a DataFrame of quotes with USD prices.

    Columns: ``symbol, expiry (UTC), T (years), strike, option_type, forward,
    mark_usd, bid_usd, ask_usd, open_interest``.

    :param coin_quoted: True if prices are quoted in the underlying coin (Deribit):
        USD price = coin price * forward. Defaults to ``market["inverse"]``-style
        detection: ``True`` for Deribit, else ``False``.
    :param now_ms: valuation time in ms (default: current time).

    Validated format: Deribit via ccxt (``mark_price / underlying_price`` match
    Black-76 at the exchange's own ``mark_iv``). Time to expiry uses a 365-day year.
    """
    if not (getattr(exchange, "has", {}) or {}).get("fetchOptionChain"):
        raise NotImplementedError(f"{getattr(exchange, 'id', exchange)} has no fetchOptionChain")
    if coin_quoted is None:
        coin_quoted = getattr(exchange, "id", "") == "deribit"
    if not getattr(exchange, "markets", None):
        exchange.load_markets()
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)

    chain = exchange.fetch_option_chain(code)
    rows = []
    for symbol, q in chain.items():
        market = exchange.market(symbol)
        forward = q.get("underlyingPrice")
        mark = q.get("markPrice") if q.get("markPrice") is not None else q.get("midPrice")
        if not forward or mark is None or not market.get("strike") or not market.get("expiry"):
            continue
        mult = forward if coin_quoted else 1.0
        rows.append({
            "symbol": symbol,
            "expiry_ms": int(market["expiry"]),
            "strike": float(market["strike"]),
            "option_type": market["optionType"],
            "forward": float(forward),
            "mark_usd": float(mark) * mult,
            "bid_usd": float(q["bidPrice"]) * mult if q.get("bidPrice") else np.nan,
            "ask_usd": float(q["askPrice"]) * mult if q.get("askPrice") else np.nan,
            "open_interest": q.get("openInterest"),
        })
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["T"] = (frame["expiry_ms"] - now_ms) / 1000.0 / SECONDS_PER_YEAR
    frame = frame[frame["T"] > 0].copy()
    frame["expiry"] = pd.to_datetime(frame["expiry_ms"], unit="ms", utc=True)
    cols = ["symbol", "expiry", "T", "strike", "option_type", "forward",
            "mark_usd", "bid_usd", "ask_usd", "open_interest"]
    return frame.sort_values(["expiry", "strike", "option_type"])[cols].reset_index(drop=True)


def add_implied_vols(quotes, r=0.0):
    """Add ``k`` (log-moneyness), ``iv`` (from the mark price) and ``w`` (total variance).

    Rows whose price violates no-arbitrage bounds get ``NaN``. Deribit uses ``r = 0``.
    """
    out = quotes.copy()
    out["iv"] = implied_volatility(
        out["mark_usd"].to_numpy(), out["forward"].to_numpy(), out["strike"].to_numpy(),
        out["T"].to_numpy(), out["option_type"].to_numpy(), r, errors="nan")
    out["k"] = np.log(out["strike"] / out["forward"])
    out["w"] = out["iv"] ** 2 * out["T"]
    return out


def _vega_weights(k, iv, T):
    """Squared-residual weights that make a constant *price* error equal in every wing.

    A price error ``dp`` moves the implied variance by ``2 * sigma * T * dp / vega``, so
    ``weight = (vega / (2 * sigma * T)) ** 2``. Far wings (tiny vega, prices stuck at the
    minimum tick) get almost no influence.
    """
    d1 = (-k + 0.5 * iv ** 2 * T) / (iv * math.sqrt(T))
    vega = np.exp(-0.5 * d1 ** 2) / math.sqrt(2.0 * math.pi) * math.sqrt(T)        # per unit forward
    weights = (vega / (2.0 * iv * T)) ** 2
    return weights / weights.max()


def fit_surface(quotes_with_iv, min_points=6, min_iv=0.05, max_iv=5.0,
                min_price_fraction=5e-4, min_days_to_expiry=1.0, weighting="vega",
                trim_vol_pts=3.0, max_trim_passes=2):
    """Fit one SVI slice per expiry using out-of-the-money quotes.

    Real chains contain quotes that are useless for calibration, so by default:

    * quotes with an implied vol outside ``[min_iv, max_iv]`` are dropped;
    * quotes priced below ``min_price_fraction * forward`` (a few price ticks, whose implied
      vol is dominated by rounding / the minimum tick) are dropped;
    * expiries closer than ``min_days_to_expiry`` are skipped (microstructure noise);
    * residuals are weighted by vega (``weighting="vega"``; ``"uniform"`` for equal weights);
    * the fit uses a robust (soft-L1) loss and points further than ``trim_vol_pts`` volatility points
      from it are removed and the slice is refitted (up to ``max_trim_passes`` times; ``trim_vol_pts=None`` disables it). Trimming is
      skipped if it would remove more than 30% of a slice's points.

    Pass ``min_iv=1e-3, min_price_fraction=0, weighting="uniform", trim_vol_pts=None,
    min_days_to_expiry=0`` for the raw, unfiltered behaviour.

    :return: ``(SVISurface, diagnostics DataFrame)``; diagnostics has one row per expiry
        with ``T, n_points, n_dropped, rmse, butterfly_free``. Expiries with fewer than
        ``min_points`` usable quotes are skipped.
    """
    check_positive("min_points", min_points)
    if weighting not in ("vega", "uniform"):
        raise ValueError("weighting must be 'vega' or 'uniform'")
    df = quotes_with_iv.dropna(subset=["iv", "k"])
    df = df[(df["iv"] > min_iv) & (df["iv"] < max_iv)]
    df = df[df["mark_usd"] >= min_price_fraction * df["forward"]]
    df = df[df["T"] * 365.0 >= min_days_to_expiry]
    otm = df[((df["option_type"] == "call") & (df["k"] >= 0))
             | ((df["option_type"] == "put") & (df["k"] < 0))]
    slices, ranges, rows = {}, {}, []
    for expiry, grp in otm.groupby("expiry"):
        if len(grp) < min_points:
            continue
        T = float(grp["T"].iloc[0])
        k, iv = grp["k"].to_numpy(), grp["iv"].to_numpy()
        w = grp["w"].to_numpy()
        keep = np.ones(len(k), dtype=bool)
        for _ in range(int(max_trim_passes) + 1):
            wt = _vega_weights(k[keep], iv[keep], T) if weighting == "vega" else None
            fit = fit_svi(k[keep], w[keep], weights=wt, robust=trim_vol_pts is not None)
            if trim_vol_pts is None:
                break
            resid = np.abs(np.sqrt(np.maximum(fit.params.total_variance(k), 0.0) / T) - iv) * 100.0
            new_keep = resid <= trim_vol_pts
            if new_keep.all() or new_keep.sum() < min_points or (new_keep == keep).all():
                break
            if new_keep.mean() < 0.7:      # most points disagree with the fit: the fit is the problem, not the points
                break
            keep = new_keep
        slices[T] = fit.params
        ranges[T] = (float(k[keep].min()), float(k[keep].max()))
        rows.append({"expiry": expiry, "T": T, "n_points": fit.n_points,
                     "n_dropped": int(len(k) - keep.sum()), "rmse": fit.rmse,
                     "butterfly_free": fit.butterfly_free})
    if not slices:
        raise ValueError("no expiry had enough usable quotes to fit")
    return SVISurface(slices, ranges), pd.DataFrame(rows)
