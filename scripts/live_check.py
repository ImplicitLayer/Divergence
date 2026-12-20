#!/usr/bin/env python3
"""Live smoke test for ``divergence.crypto`` against real exchanges (public data, no API keys).

    pip install -e ".[crypto]"
    python scripts/live_check.py funding            # Binance / Bybit / KuCoin funding + cross-exchange edges
    python scripts/live_check.py history            # funding history, interval inference, statistics
    python scripts/live_check.py options            # Deribit chain -> IV -> SVI, cross-checked with the exchange
    python scripts/live_check.py all --plot smiles.png

Add ``--offline`` to run the same pipeline on built-in synthetic exchanges (no network),
which is how this script itself is tested.

Each section prints its tables and a list of PASS / WARN / FAIL checks. Exit code 1 if any
check FAILs. WARN means "worth a look" (market data is allowed to be messy); FAIL means the
module disagrees with the exchange or an adapter assumption is broken.
"""
import argparse
import math
import pathlib
import sys
import time

# Allow running straight from a checkout (``python scripts/live_check.py``) without ``pip install -e .``
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import norm

from divergence.crypto.data import (
    add_implied_vols, fetch_funding_history, fetch_funding_snapshots, fetch_option_quotes,
    fit_surface, infer_interval_hours, make_exchange,
)
from divergence.crypto.perps import (
    annualize_funding, cross_exchange_funding_edge, funding_pnl, funding_statistics,
)
from divergence.crypto.volatility import SVIParams, smile_quotes

MIN_PRICE_FRACTION = 5e-4          # same default as fit_surface: quotes below ~5 ticks carry no vol information

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)


# ----------------------------------------------------------------------------- reporting
class Checks:
    def __init__(self):
        self.results = []

    def _add(self, level, name, detail):
        self.results.append((level, name, detail))
        print(f"  [{level}] {name}" + (f": {detail}" if detail else ""))

    def ok(self, name, condition, detail="", fail_level="FAIL"):
        self._add("PASS" if condition else fail_level, name, detail)
        return bool(condition)

    def note(self, level, name, detail=""):
        self._add(level, name, detail)

    def summary(self):
        counts = {k: sum(1 for r in self.results if r[0] == k) for k in ("PASS", "WARN", "FAIL")}
        print(f"\n== {counts['PASS']} passed, {counts['WARN']} warnings, {counts['FAIL']} failed ==")
        return 1 if counts["FAIL"] else 0


def title(text):
    print(f"\n{'=' * 8} {text} {'=' * 8}")


# ----------------------------------------------------------------------------- offline fakes
def build_offline(corrupt_iv=False):
    """Synthetic stand-ins with the ccxt surface that the adapters use."""
    year_ms = 365 * 24 * 3600 * 1000

    class PerpExchange:
        def __init__(self, id, bias, interval):
            self.id, self.bias, self.interval = id, bias, interval
            self.has = {"fetchFundingRates": True, "fetchFundingRateHistory": True}
            self.rng = np.random.default_rng(sum(map(ord, id)))

        def fetch_funding_rates(self, symbols=None):
            out = {}
            for sym, (mark, base) in {"BTC/USDT:USDT": (60000.0, 0.0001), "ETH/USDT:USDT": (3000.0, 0.00012),
                                      "SOL/USDT:USDT": (150.0, 0.0002), "DOGE/USDT:USDT": (0.15, 0.0003)}.items():
                out[sym] = {"symbol": sym, "fundingRate": base + self.bias, "interval": f"{self.interval}h",
                            "markPrice": mark * 1.0004, "indexPrice": mark, "fundingTimestamp": None,
                            "timestamp": int(time.time() * 1000)}
            return out

        def fetch_funding_rate_history(self, symbol, since=None, limit=None):
            step = self.interval * 3600 * 1000
            now = int(time.time() * 1000)
            start = (since or now - 30 * 24 * 3600 * 1000)
            start += (-start) % step
            ts = list(range(start, now, step))[: limit or None]
            return [{"timestamp": t, "fundingRate": 0.0001 + self.bias + float(self.rng.normal(0, 0.00005))}
                    for t in ts]

    class OptionExchange:
        id = "deribit"
        has = {"fetchOptionChain": True, "fetchGreeks": True}
        markets = None

        def __init__(self):
            self.market_table, self.chain, self.greeks = {}, {}, {}
            now = int(time.time() * 1000)
            from divergence.options.implied import black76
            for days, F in ((7, 60100.0), (30, 60400.0), (90, 61200.0), (180, 62500.0)):
                T = days * 24 * 3600 * 1000 / year_ms
                p = SVIParams(a=0.20 * T, b=0.15 * math.sqrt(T), rho=-0.35, m=0.02,
                              sigma=0.15 + 0.1 * math.sqrt(T))
                for k in (np.linspace(-0.9, 0.9, 37) if days == 7 else np.linspace(-0.45, 0.45, 19)):
                    K = float(round(F * math.exp(k), -2))
                    vol = float(p.implied_vol(math.log(K / F), T))
                    d1 = (math.log(F / K) + 0.5 * vol * vol * T) / (vol * math.sqrt(T))
                    for kind in ("call", "put"):
                        sym = f"BTC/USD:BTC-{days}D-{int(K)}-{kind[0].upper()}"
                        self.market_table[sym] = {"strike": K, "expiry": now + days * 24 * 3600 * 1000,
                                                  "optionType": kind}
                        # like real marks: quoted to 1e-4 coin, never below one tick
                        self.chain[sym] = {"markPrice": max(round(black76(F, K, T, vol, kind) / F, 4), 1e-4),
                                           "underlyingPrice": F,
                                           "bidPrice": None, "askPrice": None, "midPrice": None,
                                           "openInterest": 100.0}
                        shown = vol * 100 + (10.0 if corrupt_iv else 0.0)
                        self.greeks[sym] = {"markImpliedVolatility": shown, "underlyingPrice": F,
                                            "delta": float(norm.cdf(d1) - (0.0 if kind == "call" else 1.0))}

        def load_markets(self):
            self.markets = self.market_table

        def market(self, symbol):
            return self.market_table[symbol]

        def fetch_option_chain(self, code):
            return self.chain

        def fetch_greeks(self, symbol):
            return self.greeks[symbol]

    return {"binance": PerpExchange("binance", 0.0, 8), "bybit": PerpExchange("bybit", 0.00008, 8),
            "kucoinfutures": PerpExchange("kucoinfutures", -0.00004, 4), "deribit": OptionExchange()}


def _call_with_retry(fn, *args, retries=3, base_delay=1.0):
    """Call ``fn``; retry with exponential backoff when the exchange says we are going too fast."""
    for attempt in range(retries + 1):
        try:
            return fn(*args)
        except Exception as exc:                                          # noqa: BLE001
            text = f"{type(exc).__name__} {exc}".lower()
            throttled = any(m in text for m in ("ddos", "ratelimit", "too_many_requests", "429"))
            if throttled and attempt < retries:
                time.sleep(base_delay * 2 ** attempt)
                continue
            raise


class _PerSymbol:
    """View of an exchange without the bulk funding endpoint (forces per-symbol calls)."""

    def __init__(self, ex):
        self._ex = ex
        self.id = ex.id
        self.has = {**ex.has, "fetchFundingRates": False}

    def __getattr__(self, name):
        return getattr(self._ex, name)


# ----------------------------------------------------------------------------- sections
def snapshots_for(ex, symbols):
    try:
        return fetch_funding_snapshots(ex)
    except Exception as exc:                                              # noqa: BLE001
        print(f"  bulk funding failed on {ex.id} ({type(exc).__name__}: {exc}); falling back to per-symbol calls")
        return fetch_funding_snapshots(_PerSymbol(ex), symbols)


def cmd_funding(args, exchanges, chk):
    title("Funding snapshots")
    names = [n for n in args.exchanges.split(",") if n]
    tables, by_symbol = {}, {}
    for name in names:
        try:
            snaps = snapshots_for(exchanges[name], args.symbols.split(","))
        except Exception as exc:                                          # noqa: BLE001
            chk.note("FAIL", f"{name}: fetch funding", f"{type(exc).__name__}: {exc}")
            continue
        chk.ok(f"{name}: got snapshots", len(snaps) > 0, f"{len(snaps)} symbols")
        if not snaps:
            continue
        rates = np.array([s.funding_rate for s in snaps])
        abs_rates = np.abs(rates)
        chk.ok(f"{name}: rates finite and in decimal units (median |rate| < 0.2%, max < 10% per interval)",
               bool(np.isfinite(rates).all() and np.median(abs_rates) < 0.002 and abs_rates.max() < 0.1),
               f"median {np.median(abs_rates):.5f}, max {abs_rates.max():.5f}")
        extreme = [s for s in snaps if abs(s.funding_rate) > 0.01]
        if extreme:
            worst = max(extreme, key=lambda s: abs(s.funding_rate))
            chk.note("WARN", f"{name}: {len(extreme)} symbol(s) above 1% funding per interval",
                     f"genuine market extremes, not an adapter error; largest {worst.symbol} "
                     f"{worst.funding_rate:+.5f}/{worst.interval_hours:g}h")
        intervals = sorted({s.interval_hours for s in snaps})
        chk.ok(f"{name}: funding intervals look standard", set(intervals) <= {1.0, 2.0, 4.0, 8.0},
               f"intervals seen: {intervals}", fail_level="WARN")
        tables[name] = pd.DataFrame([{"symbol": s.symbol, "rate": s.funding_rate, "interval_h": s.interval_hours,
                                      "APR": s.annualized, "basis": s.basis} for s in snaps])
        by_symbol[name] = {s.symbol: s for s in snaps}
        print(f"\n{name}: top {args.top} by |APR|")
        top = tables[name].reindex(tables[name]["APR"].abs().sort_values(ascending=False).index).head(args.top)
        print(top.to_string(index=False, formatters={"rate": "{:+.5f}".format, "APR": "{:+.1%}".format,
                                                     "basis": lambda v: "n/a" if pd.isna(v) else f"{v:+.3%}"}))

    title(f"Cross-exchange funding edges (fee {args.fee:.2%} round trip, hold {args.hold:g}h)")
    rows = []
    for sym in set.intersection(*[set(d) for d in by_symbol.values()]) if len(by_symbol) > 1 else []:
        venues = [(n, by_symbol[n][sym]) for n in by_symbol if sym in by_symbol[n]]
        for i in range(len(venues)):
            for j in range(i + 1, len(venues)):
                (na, a), (nb, b) = venues[i], venues[j]
                e = cross_exchange_funding_edge(a.funding_rate, a.interval_hours, b.funding_rate,
                                                b.interval_hours, args.fee, args.hold)
                short, long_ = (na, nb) if e["short_exchange"] == "a" else (nb, na)
                rows.append({"symbol": sym, "short": short, "long": long_,
                             "spread/8h": e["spread_per_8h"], "net": e["net_return"], "net_APR": e["net_apr"]})
    if rows:
        edges = pd.DataFrame(rows).sort_values("net_APR", ascending=False).head(args.top)
        print(edges.to_string(index=False, formatters={"spread/8h": "{:.5f}".format, "net": "{:+.3%}".format,
                                                       "net_APR": "{:+.1%}".format}))
        print("\n(Gross of slippage; liquidity and price divergence between venues are NOT checked.)")
        chk.ok("cross-exchange edges computed", True, f"{len(rows)} pairs")
        chk.ok("top edges are not extreme (net APR < 300%)", float(edges["net_APR"].max()) < 3.0,
               f"top net APR {edges['net_APR'].max():+.0%}: spikes like this are usually transient, illiquid "
               "or priced-in by a basis dislocation; this table extrapolates one snapshot", fail_level="WARN")
    else:
        chk.note("WARN", "cross-exchange edges", "fewer than two exchanges with overlapping symbols")


def cmd_history(args, exchanges, chk):
    title(f"Funding history: {args.exchange} {args.symbol}, {args.days} days")
    ex = exchanges[args.exchange]
    since = int((time.time() - args.days * 86400) * 1000)
    try:
        frame = fetch_funding_history(ex, args.symbol, since=since, limit=1000)
    except Exception as exc:                                              # noqa: BLE001
        chk.note("FAIL", "fetch history", f"{type(exc).__name__}: {exc}")
        return
    if not chk.ok("history returned rows", len(frame) > 0, f"{len(frame)} rows"):
        return
    interval = infer_interval_hours(frame)
    expected = args.days * 24 / interval
    chk.ok("sorted, unique timestamps", frame["timestamp"].is_monotonic_increasing and frame["timestamp"].is_unique)
    chk.ok("row count matches inferred interval", 0.8 * expected <= len(frame) <= 1.25 * expected,
           f"{len(frame)} rows vs ~{expected:.0f} expected at {interval:g}h", fail_level="WARN")
    stats = funding_statistics(frame["rate"], interval)
    print(f"  interval {interval:g}h | mean {stats['mean']:+.5f} | median {stats['median']:+.5f} | "
          f"std {stats['std']:.5f} | positive {stats['positive_fraction']:.0%}")
    print(f"  annualised mean {stats['annualized_mean']:+.1%} (simple), "
          f"{annualize_funding(stats['mean'], interval, compounded=True):+.1%} (compounded)")
    pnl = funding_pnl(frame["rate"], args.notional, "short")
    print(f"  short {args.notional:,.0f} notional over the window collects {pnl:+,.2f} "
          f"({pnl / args.notional:+.3%})")
    print("\n" + frame.tail(5).to_string(index=False))


def _compare_with_exchange(ex, quotes, n, chk, delay=0.5):
    """Compare our IV and call delta with the exchange's own numbers on a sample of quotes."""
    if not (getattr(ex, "has", {}) or {}).get("fetchGreeks"):
        chk.note("WARN", "exchange cross-check", f"{ex.id} has no fetchGreeks; skipped")
        return
    pool = quotes[(quotes["k"].abs() < 0.3) & quotes["iv"].notna() & (quotes["T"] > 3 / 365)
                  & (quotes["mark_usd"] >= MIN_PRICE_FRACTION * quotes["forward"])]
    if pool.empty:
        chk.note("WARN", "exchange cross-check", "no suitable quotes")
        return
    per_side = max(1, n // 2)                                   # compare calls and puts alike
    sample = pd.concat([g.sample(min(len(g), per_side), random_state=1) for _, g in pool.groupby("option_type")])
    rows = []
    for _, q in sample.iterrows():
        try:
            g = _call_with_retry(ex.fetch_greeks, q["symbol"])
            time.sleep(delay)
        except Exception as exc:                                          # noqa: BLE001
            chk.note("WARN", f"fetch_greeks {q['symbol']}", f"{type(exc).__name__}: {exc}")
            continue
        theirs = g.get("markImpliedVolatility")
        if theirs is None:
            continue
        d1 = (math.log(q["forward"] / q["strike"]) + 0.5 * q["iv"] ** 2 * q["T"]) / (q["iv"] * math.sqrt(q["T"]))
        mine_delta = norm.cdf(d1) - (0.0 if q["option_type"] == "call" else 1.0)
        rows.append({"symbol": q["symbol"], "my_iv": q["iv"], "exch_iv": theirs / 100.0,
                     "iv_diff_pts": (q["iv"] - theirs / 100.0) * 100, "my_delta": mine_delta,
                     "exch_delta": g.get("delta"), "type": q["option_type"]})
    if not rows:
        chk.note("WARN", "exchange cross-check", "no comparable rows")
        return
    cmp = pd.DataFrame(rows)
    print(cmp.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    median_abs = float(cmp["iv_diff_pts"].abs().median())
    max_abs = float(cmp["iv_diff_pts"].abs().max())
    chk.ok("IV matches exchange mark IV (median |diff| < 0.5 vol pts)", median_abs < 0.5,
           f"median {median_abs:.3f} pts, max {max_abs:.3f} pts")
    chk.ok("no sampled IV is off by more than 2 vol pts", max_abs < 2.0, fail_level="WARN")
    calls = cmp[(cmp["type"] == "call") & cmp["exch_delta"].notna()]
    if len(calls):
        d_err = float((calls["my_delta"] - calls["exch_delta"]).abs().max())
        chk.ok("call forward delta matches exchange delta (max |diff| < 0.01)", d_err < 0.01,
               f"max diff {d_err:.4f}", fail_level="WARN")


def cmd_options(args, exchanges, chk):
    title(f"Options: {args.options_exchange} {args.code}")
    ex = exchanges[args.options_exchange]
    try:
        quotes = fetch_option_quotes(ex, args.code)
    except Exception as exc:                                              # noqa: BLE001
        chk.note("FAIL", "fetch option chain", f"{type(exc).__name__}: {exc}")
        return
    if not chk.ok("chain returned quotes", len(quotes) > 0, f"{len(quotes)} quotes, "
                  f"{quotes['expiry'].nunique() if len(quotes) else 0} expiries"):
        return
    quotes = add_implied_vols(quotes)
    share = float(quotes["iv"].notna().mean())
    chk.ok("most marks give a valid implied vol (>= 80%)", share >= 0.8, f"{share:.0%} valid", fail_level="WARN")
    liquid = quotes["mark_usd"] >= MIN_PRICE_FRACTION * quotes["forward"]
    print(f"  {int((~liquid).sum())} of {len(quotes)} quotes are priced below ~5 ticks and are ignored for calibration")
    valid = quotes.loc[liquid, "iv"].dropna()
    chk.ok("IVs of tradable quotes in a plausible range (5%..500%)", bool(((valid > 0.05) & (valid < 5.0)).mean() > 0.99),
           f"median {valid.median():.1%}, min {valid.min():.1%}, max {valid.max():.1%}")

    print("\nCross-check against the exchange's own numbers:")
    _compare_with_exchange(ex, quotes, args.sample, chk, args.greeks_delay)

    print("\nSVI surface:")
    try:
        surface, diag = fit_surface(quotes)
    except ValueError as exc:
        chk.note("FAIL", "fit surface", str(exc))
        return
    otm = quotes.dropna(subset=["iv"])
    otm = otm[(otm["iv"] > 0.05) & (otm["iv"] < 5.0) & (otm["mark_usd"] >= MIN_PRICE_FRACTION * otm["forward"])]
    otm = otm[((otm["option_type"] == "call") & (otm["k"] >= 0)) | ((otm["option_type"] == "put") & (otm["k"] < 0))]
    vol_rmse = []
    for T in diag["T"]:
        g = otm[np.isclose(otm["T"], T)]
        fitted = surface.implied_vol(g["k"].to_numpy(), T)
        vol_rmse.append(float(np.sqrt(np.mean((fitted - g["iv"].to_numpy()) ** 2))) * 100)
    diag = diag.assign(vol_rmse_pts=vol_rmse)
    smiles = []
    for T, F in zip(diag["T"], quotes.groupby("T")["forward"].first().reindex(diag["T"]).to_numpy()):
        i = int(np.argmin(np.abs(surface.times - T)))
        try:
            q = smile_quotes(surface.slices[i], F, T)
            smiles.append({"ATM": q["atm"], "RR25": q["risk_reversal"], "BF25": q["butterfly"]})
        except ValueError:
            smiles.append({"ATM": np.nan, "RR25": np.nan, "BF25": np.nan})
    print(pd.concat([diag.reset_index(drop=True), pd.DataFrame(smiles)], axis=1).to_string(
        index=False, float_format=lambda v: f"{v:.4f}"))

    chk.ok("SVI slices fit within 1.5 vol points RMSE", max(vol_rmse) < 1.5,
           f"worst slice {max(vol_rmse):.2f} pts", fail_level="WARN")
    chk.ok("every fitted slice is butterfly-free", bool(diag["butterfly_free"].all()),
           f"{int((~diag['butterfly_free']).sum())} slices violate", fail_level="WARN")
    cal = surface.calendar_violations()
    wide = surface.calendar_violations(np.linspace(-1.5, 1.5, 301))
    for T1, T2, k, w1, w2 in cal:
        print(f"  calendar violation inside quoted strikes: {T1 * 365:.1f}d -> {T2 * 365:.1f}d at k={k:+.2f}: "
              f"w {w1:.5f} > {w2:.5f}")
    chk.ok("no calendar arbitrage between slices (within quoted strikes)", not cal,
           f"{len(cal)} violating pairs", fail_level="WARN")
    if len(wide) > len(cal):
        chk.note("WARN", "calendar arbitrage in extrapolated wings only",
                 f"{len(wide) - len(cal)} more pair(s) cross for |k| up to 1.5, outside quoted strikes "
                 "(SVI wings there are extrapolation, not market prices)")

    if args.plot:
        _plot(args.plot, surface, diag, otm)


def _plot(path, surface, diag, otm):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not installed; skipping --plot)")
        return
    n = len(diag)
    cols = min(3, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.6 * rows), squeeze=False)
    for ax, T in zip(axes.ravel(), diag["T"]):
        g = otm[np.isclose(otm["T"], T)]
        ks = np.linspace(g["k"].min() - 0.05, g["k"].max() + 0.05, 200)
        ax.scatter(g["k"], g["iv"] * 100, s=14, label="market (OTM)")
        ax.plot(ks, surface.implied_vol(ks, T) * 100, color="C1", label="SVI")
        ax.set_title(f"T = {T * 365:.0f}d")
        ax.set_xlabel("log-moneyness ln(K/F)")
        ax.set_ylabel("IV %")
        ax.legend()
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"  saved plot to {path}")


# ----------------------------------------------------------------------------- entry point
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["funding", "history", "options", "all"])
    p.add_argument("--offline", action="store_true", help="use built-in synthetic exchanges (no network)")
    p.add_argument("--offline-corrupt", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--exchanges", default="binance,bybit,kucoinfutures", help="comma-separated ccxt ids for funding")
    p.add_argument("--symbols", default="BTC/USDT:USDT,ETH/USDT:USDT,SOL/USDT:USDT",
                   help="fallback symbols if an exchange has no bulk funding endpoint")
    p.add_argument("--top", type=int, default=8)
    p.add_argument("--fee", type=float, default=0.0016, help="round-trip fee fraction of notional (both venues)")
    p.add_argument("--hold", type=float, default=72.0, help="holding period in hours")
    p.add_argument("--exchange", default="binance", help="exchange for the history section")
    p.add_argument("--symbol", default="BTC/USDT:USDT")
    p.add_argument("--days", type=int, default=30)
    p.add_argument("--notional", type=float, default=10_000.0)
    p.add_argument("--options-exchange", default="deribit")
    p.add_argument("--code", default="BTC")
    p.add_argument("--sample", type=int, default=10, help="options to cross-check via fetch_greeks")
    p.add_argument("--greeks-delay", type=float, default=None,
                   help="seconds between fetch_greeks calls (default 0.5, or 0 offline)")
    p.add_argument("--plot", metavar="PNG", help="save smile plots (needs matplotlib)")
    args = p.parse_args(argv)

    if args.greeks_delay is None:
        args.greeks_delay = 0.0 if (args.offline or args.offline_corrupt) else 0.5
    if args.offline or args.offline_corrupt:
        exchanges = build_offline(corrupt_iv=args.offline_corrupt)
    else:
        class Lazy(dict):
            def __missing__(self, name):
                self[name] = make_exchange(name)
                return self[name]
        exchanges = Lazy()

    chk = Checks()
    steps = {"funding": cmd_funding, "history": cmd_history, "options": cmd_options}
    for name in (["funding", "history", "options"] if args.command == "all" else [args.command]):
        try:
            steps[name](args, exchanges, chk)
        except Exception as exc:                                          # noqa: BLE001
            chk.note("FAIL", f"{name} crashed", f"{type(exc).__name__}: {exc}")
    return chk.summary()


if __name__ == "__main__":
    sys.exit(main())
