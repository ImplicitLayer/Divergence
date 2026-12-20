"""Volatility smiles: raw SVI fitting, no-arbitrage checks, surfaces and delta quotes.

Notation: ``k = ln(K / F)`` is log-moneyness against the expiry-matched
forward, ``w = sigma_imp**2 * T`` the total implied variance.

Raw SVI (Gatheral 2004): ``w(k) = a + b * (rho * (k - m) + sqrt((k - m)**2 + sigma**2))``.
"""
import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.stats import norm

from divergence._validation import (
    check_number, check_option_type, check_positive,
)

__all__ = [
    "SVIParams", "SVIFit", "SVISurface", "fit_svi", "svi_butterfly_density",
    "check_butterfly", "strike_from_forward_delta", "delta_strike_on_smile",
    "smile_quotes",
]


@dataclass(frozen=True)
class SVIParams:
    """Raw SVI parameters of one expiry slice."""
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def __post_init__(self):
        if self.b < 0:
            raise ValueError(f"b must be >= 0, got {self.b}")
        if not -1.0 < self.rho < 1.0:
            raise ValueError(f"rho must be in (-1, 1), got {self.rho}")
        if self.sigma <= 0:
            raise ValueError(f"sigma must be > 0, got {self.sigma}")

    def total_variance(self, k):
        x = np.asarray(k, dtype=float) - self.m
        return self.a + self.b * (self.rho * x + np.sqrt(x * x + self.sigma ** 2))

    def implied_vol(self, k, T):
        """Implied volatility at log-moneyness ``k`` for expiry ``T`` (years)."""
        return np.sqrt(np.maximum(self.total_variance(k), 0.0) / check_positive("T", T))

    def min_variance(self):
        """Smallest total variance on the smile; must be >= 0."""
        return self.a + self.b * self.sigma * math.sqrt(1.0 - self.rho ** 2)

    def derivatives(self, k):
        """``(w, w', w'')`` at ``k``."""
        x = np.asarray(k, dtype=float) - self.m
        root = np.sqrt(x * x + self.sigma ** 2)
        w = self.a + self.b * (self.rho * x + root)
        w1 = self.b * (self.rho + x / root)
        w2 = self.b * self.sigma ** 2 / root ** 3
        return w, w1, w2


def svi_butterfly_density(params, k):
    """Gatheral's density function ``g(k)``; ``g >= 0`` everywhere means no butterfly arbitrage.

    ``g = (1 - k w'/(2w))**2 - (w'**2 / 4) * (1/w + 1/4) + w''/2``
    (undefined where ``w <= 0``, returned as NaN there).
    """
    k = np.asarray(k, dtype=float)
    w, w1, w2 = params.derivatives(k)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = (1.0 - k * w1 / (2.0 * w)) ** 2 - (w1 ** 2 / 4.0) * (1.0 / w + 0.25) + w2 / 2.0
    return np.where(w > 0, g, np.nan)


def check_butterfly(params, k_min=-2.0, k_max=2.0, n=801, tol=-1e-8):
    """``(is_free, min_density)`` of the slice on ``[k_min, k_max]``."""
    g = svi_butterfly_density(params, np.linspace(k_min, k_max, int(n)))
    if np.isnan(g).any():
        return False, float("nan")
    return bool(g.min() >= tol), float(g.min())


@dataclass(frozen=True)
class SVIFit:
    """Result of :func:`fit_svi`."""
    params: SVIParams
    rmse: float                 # root mean squared error of total variance
    max_abs_error: float
    butterfly_free: bool
    min_density: float
    n_points: int


def fit_svi(k, w, weights=None, n_starts=12, seed=0, k_range=None, robust=False):
    """Fit raw SVI to one expiry's ``(k, w)`` quotes by bounded least squares.

    Multi-start (``n_starts``) to avoid local minima; a soft penalty keeps the
    minimum variance non-negative. **No-arbitrage is checked, not enforced:**
    inspect ``fit.butterfly_free``.

    :param k: log-moneyness ``ln(K / F)``.
    :param w: total implied variance ``sigma**2 * T``.
    :param weights: optional positive weights (e.g. vega or 1/spread).
    :param k_range: ``(k_min, k_max)`` for the butterfly check (default: data range
        widened by 25%).
    :param robust: use a soft-L1 loss so that a few wild quotes cannot drag the fit
        (the scale is ~5% of the median total variance, i.e. a few volatility points).
    """
    k = np.asarray(k, dtype=float).ravel()
    w = np.asarray(w, dtype=float).ravel()
    if k.shape != w.shape:
        raise ValueError("k and w must have the same length")
    good = np.isfinite(k) & np.isfinite(w)
    k, w = k[good], w[good]
    if weights is None:
        wt = np.ones_like(w)
    else:
        wt = np.asarray(weights, dtype=float).ravel()[good]
        if np.any(wt <= 0):
            raise ValueError("weights must be positive")
    if k.size < 5:
        raise ValueError(f"need at least 5 valid points to fit SVI, got {k.size}")
    if np.any(w <= 0):
        raise ValueError("total variance must be positive")

    sw = np.sqrt(wt)
    spread = max(float(k.max() - k.min()), 1e-3)
    w_max, w_min = float(w.max()), float(w.min())
    k_at_min = float(k[np.argmin(w)])
    lower = [-w_max, 0.0, -0.999, float(k.min()) - spread, 1e-3]
    upper = [w_max, 100.0, 0.999, float(k.max()) + spread, 5.0]

    def residuals(x):
        a, b, rho, m, s = x
        model = a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + s * s))
        penalty = 1e3 * min(a + b * s * math.sqrt(1.0 - rho * rho), 0.0)
        return np.append(sw * (model - w), penalty)

    loss = "soft_l1" if robust else "linear"
    f_scale = 0.05 * float(np.median(w))
    rng = np.random.default_rng(seed)
    best = None
    for i in range(int(n_starts)):
        s0 = float(np.exp(rng.uniform(math.log(0.02), math.log(1.0))))
        rho0 = float(rng.uniform(-0.8, 0.8))
        m0 = k_at_min + float(rng.normal(0, 0.1 * spread))
        b0 = max((w_max - w_min) / (spread + 1e-9), 1e-3)
        a0 = max(w_min * 0.5, 1e-6)
        x0 = np.clip([a0, b0, rho0, m0, s0], np.array(lower) + 1e-9, np.array(upper) - 1e-9)
        try:
            res = least_squares(residuals, x0, bounds=(lower, upper), xtol=1e-14,
                                ftol=1e-14, gtol=1e-14, max_nfev=3000, loss=loss, f_scale=f_scale)
        except ValueError:
            continue
        if best is None or res.cost < best.cost:
            best = res
    if best is None:
        raise RuntimeError("SVI fit failed for every starting point")

    a, b, rho, m, s = best.x
    params = SVIParams(float(a), float(b), float(rho), float(m), float(s))
    err = params.total_variance(k) - w
    kr = k_range or (float(k.min()) - 0.25 * spread, float(k.max()) + 0.25 * spread)
    free, gmin = check_butterfly(params, kr[0], kr[1])
    return SVIFit(params, float(np.sqrt(np.mean(err ** 2))), float(np.abs(err).max()),
                  free, gmin, int(k.size))


class SVISurface:
    """Implied-volatility surface from SVI slices.

    Between two slices total variance is interpolated **linearly in T at
    fixed log-moneyness** (which preserves calendar monotonicity of
    well-ordered slices); outside the range the surface extrapolates with
    flat implied volatility (``w`` scales with ``T``).

    :param slices: mapping ``T (years) -> SVIParams``.
    :param k_ranges: optional mapping ``T -> (k_min, k_max)``, the log-moneyness range actually
        quoted for each slice. When given, :meth:`calendar_violations` checks each pair only where
        **both** slices have market data instead of on a fixed grid, because outside the quoted
        strikes an SVI wing is an extrapolation, not a market price.
    """

    def __init__(self, slices, k_ranges=None):
        if not slices:
            raise ValueError("at least one slice is required")
        items = sorted((check_positive("T", t), p) for t, p in slices.items())
        self.times = np.array([t for t, _ in items])
        self.slices = [p for _, p in items]
        if len(set(self.times)) != len(self.times):
            raise ValueError("duplicate expiries")
        self.k_ranges = None
        if k_ranges:
            self.k_ranges = [tuple(k_ranges[t]) if t in k_ranges else None for t in self.times]

    def total_variance(self, k, T):
        T = check_positive("T", T)
        k = np.asarray(k, dtype=float)
        ts = self.times
        if T <= ts[0]:
            return self.slices[0].total_variance(k) * T / ts[0]
        if T >= ts[-1]:
            return self.slices[-1].total_variance(k) * T / ts[-1]
        j = int(np.searchsorted(ts, T))
        t0, t1 = ts[j - 1], ts[j]
        lam = (T - t0) / (t1 - t0)
        return ((1 - lam) * self.slices[j - 1].total_variance(k)
                + lam * self.slices[j].total_variance(k))

    def implied_vol(self, k, T):
        return np.sqrt(np.maximum(self.total_variance(k, T), 0.0) / T)

    def calendar_violations(self, k_grid=None, tol=1e-10):
        """Pairs of consecutive slices where total variance decreases in ``T``.

        :param k_grid: explicit log-moneyness grid. Default: the overlap of the quoted ranges of the
            two slices if known (see ``k_ranges``), otherwise ``[-1.5, 1.5]``.
        :return: list of ``(T1, T2, k, w1, w2)`` for the worst ``k`` of each violating pair.
        """
        out = []
        for i in range(len(self.times) - 1):
            if k_grid is not None:
                k = np.asarray(k_grid, float)
            elif self.k_ranges and self.k_ranges[i] and self.k_ranges[i + 1]:
                lo = max(self.k_ranges[i][0], self.k_ranges[i + 1][0])
                hi = min(self.k_ranges[i][1], self.k_ranges[i + 1][1])
                if lo >= hi:
                    continue
                k = np.linspace(lo, hi, 121)
            else:
                k = np.linspace(-1.5, 1.5, 301)
            w1 = self.slices[i].total_variance(k)
            w2 = self.slices[i + 1].total_variance(k)
            diff = w2 - w1
            if diff.min() < -tol:
                j = int(np.argmin(diff))
                out.append((float(self.times[i]), float(self.times[i + 1]),
                            float(k[j]), float(w1[j]), float(w2[j])))
        return out

    def butterfly_violations(self, k_min=-2.0, k_max=2.0):
        """``[(T, min_density)]`` for slices that admit butterfly arbitrage."""
        out = []
        for t, p in zip(self.times, self.slices):
            free, gmin = check_butterfly(p, k_min, k_max)
            if not free:
                out.append((float(t), gmin))
        return out

    def is_arbitrage_free(self, k_grid=None):
        return not self.calendar_violations(k_grid) and not self.butterfly_violations()


def strike_from_forward_delta(delta, F, T, sigma, option_type="call"):
    """Strike with the given forward (undiscounted) delta under Black-76 at a fixed ``sigma``.

    Call delta ``N(d1)`` in (0, 1); put delta ``N(d1) - 1`` in (-1, 0).
    Closed form: ``K = F * exp(-d1 * sigma * sqrt(T) + sigma**2 * T / 2)``.
    """
    option_type = check_option_type(option_type)
    delta = check_number("delta", delta)
    F, T, sigma = check_positive("F", F), check_positive("T", T), check_positive("sigma", sigma)
    target = delta if option_type == "call" else 1.0 + delta
    if not 0.0 < target < 1.0:
        raise ValueError(f"delta {delta} is out of range for a {option_type}")
    d1 = float(norm.ppf(target))
    return F * math.exp(-d1 * sigma * math.sqrt(T) + 0.5 * sigma * sigma * T)


def delta_strike_on_smile(delta, F, T, vol_of_k, option_type="call"):
    """Strike whose forward delta equals ``delta`` when priced at the smile vol *at that strike*.

    :param vol_of_k: callable ``k -> implied vol`` with ``k = ln(K / F)``.
    """
    option_type = check_option_type(option_type)
    F, T = check_positive("F", F), check_positive("T", T)
    delta = check_number("delta", delta)

    def forward_delta(log_k):
        sigma = float(vol_of_k(log_k))
        d1 = (-log_k + 0.5 * sigma * sigma * T) / (sigma * math.sqrt(T))
        return norm.cdf(d1) if option_type == "call" else norm.cdf(d1) - 1.0

    try:
        log_k = brentq(lambda x: forward_delta(x) - delta, -4.0, 4.0, xtol=1e-12)
    except ValueError:
        raise ValueError(f"no strike with delta {delta} found for log-moneyness in [-4, 4]") from None
    return F * math.exp(log_k)


def smile_quotes(params, F, T, delta=0.25):
    """Market-style smile summary of an SVI slice.

    :return: dict with ``atm`` (vol at ``K = F``), ``call_vol`` / ``put_vol`` at
        ``+/- delta`` forward delta, ``risk_reversal`` (``call_vol - put_vol``)
        and ``butterfly`` (``(call_vol + put_vol) / 2 - atm``) plus the strikes.
        Note: the FX-style "ATM" is delta-neutral straddle; here ATM is at-the-forward.
    """
    vol = lambda x: float(params.implied_vol(x, T))
    kc = delta_strike_on_smile(delta, F, T, vol, "call")
    kp = delta_strike_on_smile(-delta, F, T, vol, "put")
    atm = vol(0.0)
    cv, pv = vol(math.log(kc / F)), vol(math.log(kp / F))
    return {"atm": atm, "call_vol": cv, "put_vol": pv, "risk_reversal": cv - pv,
            "butterfly": 0.5 * (cv + pv) - atm, "call_strike": kc, "put_strike": kp}
