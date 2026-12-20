import datetime as dt
import math

import numpy as np
import pandas as pd
import pytest

from divergence.crypto.data import (
    FundingSnapshot, add_implied_vols, fetch_funding_history,
    fetch_funding_snapshots, fetch_option_quotes, fit_surface,
    infer_interval_hours, make_exchange,
)
from divergence.crypto.volatility import SVIParams
from divergence.options.implied import black76


def ms(*args):
    return int(dt.datetime(*args, tzinfo=dt.timezone.utc).timestamp() * 1000)


class FakeExchange:
    """Implements the slice of the ccxt unified API that the adapters use."""

    def __init__(self, id="fake", has=None, **data):
        self.id = id
        self.has = has or {}
        self.markets = data.pop("markets", None)
        self.__dict__.update(data)
        self.loaded = False

    def load_markets(self):
        self.loaded = True
        self.markets = self.market_table

    def market(self, symbol):
        return self.market_table[symbol]


# ---------------------------------------------------------------- funding
def funding_entry(symbol, rate, interval=None, mark=101.0, index=100.0):
    return {"symbol": symbol, "fundingRate": rate, "interval": interval, "markPrice": mark,
            "indexPrice": index, "fundingTimestamp": 1_700_000_000_000, "timestamp": 1_699_999_000_000}


class TestSnapshots:
    def test_bulk_endpoint(self):
        ex = FakeExchange("binance", has={"fetchFundingRates": True})
        calls = []
        ex.fetch_funding_rates = lambda *a: calls.append(a) or {
            "BTC/USDT:USDT": funding_entry("BTC/USDT:USDT", 0.0001, "8h"),
            "ETH/USDT:USDT": funding_entry("ETH/USDT:USDT", 0.0004, "4h", mark=99.0),
            "XYZ/USDT:USDT": funding_entry("XYZ/USDT:USDT", None),
        }
        snaps = fetch_funding_snapshots(ex)
        assert calls == [()]
        assert [s.symbol for s in snaps] == ["BTC/USDT:USDT", "ETH/USDT:USDT"]      # None rate dropped
        btc, eth = snaps
        assert isinstance(btc, FundingSnapshot) and btc.exchange == "binance"
        assert btc.interval_hours == 8.0 and eth.interval_hours == 4.0
        assert btc.annualized == pytest.approx(0.0001 * 1095)
        assert eth.annualized == pytest.approx(0.0004 * 2190)
        assert btc.basis == pytest.approx(0.01) and eth.basis == pytest.approx(-0.01)

    def test_bulk_endpoint_with_symbols(self):
        ex = FakeExchange(has={"fetchFundingRates": True})
        seen = []
        ex.fetch_funding_rates = lambda symbols=None: seen.append(symbols) or [funding_entry("A", 0.0001)]
        assert len(fetch_funding_snapshots(ex, ["A"])) == 1 and seen == [["A"]]

    def test_default_interval_used_when_missing(self):
        ex = FakeExchange(has={"fetchFundingRates": True})
        ex.fetch_funding_rates = lambda *a: [funding_entry("A", 0.0001, None)]
        assert fetch_funding_snapshots(ex, default_interval_hours=1)[0].interval_hours == 1.0

    def test_emulated_bulk_falls_back_to_per_symbol_calls(self):
        ex = FakeExchange(has={"fetchFundingRates": "emulated"})
        ex.fetch_funding_rate = lambda s: funding_entry(s, 0.0002)
        snaps = fetch_funding_snapshots(ex, ["A", "B"])
        assert [s.symbol for s in snaps] == ["A", "B"]

    def test_per_symbol_errors_are_skipped_with_a_warning(self):
        ex = FakeExchange(has={})

        def one(symbol):
            if symbol == "BAD":
                raise RuntimeError("boom")
            return funding_entry(symbol, 0.0001)
        ex.fetch_funding_rate = one
        with pytest.warns(RuntimeWarning, match="BAD"):
            snaps = fetch_funding_snapshots(ex, ["A", "BAD", "C"])
        assert [s.symbol for s in snaps] == ["A", "C"]
        with pytest.raises(RuntimeError):
            fetch_funding_snapshots(ex, ["BAD"], skip_errors=False)

    def test_requires_symbols_without_bulk_endpoint(self):
        with pytest.raises(ValueError):
            fetch_funding_snapshots(FakeExchange(has={}))

    def test_basis_is_none_without_prices(self):
        snap = FundingSnapshot("x", "A", 0.0001, 8.0, None, None, None, None)
        assert snap.basis is None


class TestHistory:
    @staticmethod
    def exchange(n=250, step_ms=8 * 3600 * 1000, start=1_600_000_000_000):
        rows = [{"timestamp": start + i * step_ms, "fundingRate": 0.0001 * (i % 3)} for i in range(n)]
        ex = FakeExchange(has={"fetchFundingRateHistory": True})
        ex.calls = []

        def fetch(symbol, since=None, limit=None):
            ex.calls.append((since, limit))
            data = [r for r in rows if since is None or r["timestamp"] >= since]
            return data[: limit or len(data)]
        ex.fetch_funding_rate_history = fetch
        return ex, rows

    def test_paginates_until_exhausted(self):
        ex, rows = self.exchange(250)
        frame = fetch_funding_history(ex, "BTC/USDT:USDT", since=rows[0]["timestamp"], limit=100)
        assert len(frame) == 250 and len(ex.calls) == 3
        assert frame["timestamp"].is_monotonic_increasing and frame["timestamp"].is_unique
        assert str(frame["timestamp"].dt.tz) == "UTC"
        assert frame["rate"].iloc[1] == pytest.approx(0.0001)

    def test_single_page_when_no_limit(self):
        ex, _ = self.exchange(30)
        assert len(fetch_funding_history(ex, "X")) == 30 and len(ex.calls) == 1

    def test_stops_when_exchange_repeats_the_same_page(self):
        ex = FakeExchange(has={"fetchFundingRateHistory": True})
        page = [{"timestamp": 1_000 + i, "fundingRate": 0.0001} for i in range(10)]
        ex.fetch_funding_rate_history = lambda s, since=None, limit=None: page
        assert len(fetch_funding_history(ex, "X", limit=10)) == 10

    def test_duplicates_are_removed(self):
        ex = FakeExchange(has={"fetchFundingRateHistory": True})
        row = {"timestamp": 5_000, "fundingRate": 0.0001}
        ex.fetch_funding_rate_history = lambda s, since=None, limit=None: [row, row, {"timestamp": 4_000, "fundingRate": 0.0002}]
        frame = fetch_funding_history(ex, "X")
        assert len(frame) == 2 and frame["rate"].iloc[0] == 0.0002

    def test_empty_history(self):
        ex = FakeExchange(has={"fetchFundingRateHistory": True})
        ex.fetch_funding_rate_history = lambda *a, **k: []
        frame = fetch_funding_history(ex, "X")
        assert frame.empty and list(frame.columns) == ["timestamp", "rate"]

    def test_unsupported_exchange(self):
        with pytest.raises(NotImplementedError):
            fetch_funding_history(FakeExchange(has={}), "X")

    @pytest.mark.parametrize("step_h,expected", [(8, 8.0), (4, 4.0), (1, 1.0)])
    def test_interval_inference(self, step_h, expected):
        ex, _ = self.exchange(20, step_ms=step_h * 3600 * 1000)
        assert infer_interval_hours(fetch_funding_history(ex, "X")) == expected

    def test_interval_inference_is_robust_to_a_missed_settlement(self):
        frame = pd.DataFrame({"timestamp": pd.to_datetime(
            [0, 8, 16, 32, 40, 48], unit="h", utc=True), "rate": 0.0001})
        assert infer_interval_hours(frame) == 8.0

    def test_interval_inference_needs_two_points(self):
        with pytest.raises(ValueError):
            infer_interval_hours(pd.DataFrame({"timestamp": pd.to_datetime([0], unit="h", utc=True), "rate": [0.1]}))


# ---------------------------------------------------------------- options
EXPIRY_2024_09_27 = ms(2024, 9, 27, 8)
NOW = 1699578548021


def option_entry(price, forward, bid=None, ask=None):
    return {"markPrice": price, "underlyingPrice": forward, "bidPrice": bid, "askPrice": ask,
            "midPrice": None, "openInterest": 368.8}


def deribit_like(entries, markets):
    ex = FakeExchange("deribit", has={"fetchOptionChain": True})
    ex.market_table = markets
    ex.fetch_option_chain = lambda code: entries
    return ex


def market(strike, expiry, kind):
    return {"strike": strike, "expiry": expiry, "optionType": kind}


class TestOptionQuotes:
    def test_converts_coin_prices_to_usd_and_computes_time_to_expiry(self):
        sym = "BTC/USD:BTC-240927-40000-C"
        ex = deribit_like({sym: option_entry(0.2168, 38992.71, 0.214, 0.219)},
                          {sym: market(40000.0, EXPIRY_2024_09_27, "call")})
        q = fetch_option_quotes(ex, "BTC", now_ms=NOW)
        assert ex.loaded
        row = q.iloc[0]
        assert row["mark_usd"] == pytest.approx(0.2168 * 38992.71)
        assert row["bid_usd"] == pytest.approx(0.214 * 38992.71)
        assert row["T"] == pytest.approx(0.88297, abs=1e-4)
        assert row["strike"] == 40000.0 and row["option_type"] == "call"
        assert row["expiry"] == pd.Timestamp("2024-09-27 08:00", tz="UTC")

    def test_deribit_example_gives_the_exchanges_own_iv(self):
        sym = "BTC/USD:BTC-240927-40000-C"
        ex = deribit_like({sym: option_entry(0.2168, 38992.71)},
                          {sym: market(40000.0, EXPIRY_2024_09_27, "call")})
        out = add_implied_vols(fetch_option_quotes(ex, "BTC", now_ms=NOW))
        assert out["iv"].iloc[0] == pytest.approx(0.6127, abs=5e-4)       # mark_iv = 61.27
        assert out["k"].iloc[0] == pytest.approx(math.log(40000 / 38992.71))
        assert out["w"].iloc[0] == pytest.approx(out["iv"].iloc[0] ** 2 * out["T"].iloc[0])

    def test_linear_quote_not_scaled_by_forward(self):
        sym = "BTC/USDT:USDT-240927-40000-C"
        ex = deribit_like({sym: option_entry(3500.0, 38992.71)},
                          {sym: market(40000.0, EXPIRY_2024_09_27, "call")})
        ex.id = "bybit"
        q = fetch_option_quotes(ex, "BTC", now_ms=NOW)
        assert q["mark_usd"].iloc[0] == 3500.0
        assert fetch_option_quotes(ex, "BTC", now_ms=NOW, coin_quoted=True)["mark_usd"].iloc[0] == \
            pytest.approx(3500.0 * 38992.71)

    def test_expired_and_incomplete_quotes_are_dropped(self):
        good, expired, no_fwd, no_mark = ("A-C", "B-C", "C-C", "D-C")
        ex = deribit_like(
            {good: option_entry(0.1, 40000.0), expired: option_entry(0.1, 40000.0),
             no_fwd: option_entry(0.1, None), no_mark: {"markPrice": None, "midPrice": None, "underlyingPrice": 40000.0}},
            {good: market(40000.0, EXPIRY_2024_09_27, "call"),
             expired: market(40000.0, NOW - 1000, "call"),
             no_fwd: market(41000.0, EXPIRY_2024_09_27, "call"),
             no_mark: market(42000.0, EXPIRY_2024_09_27, "call")})
        assert list(fetch_option_quotes(ex, "BTC", now_ms=NOW)["symbol"]) == [good]

    def test_mid_price_is_the_fallback_mark(self):
        sym = "A-C"
        entry = {"markPrice": None, "midPrice": 0.1, "underlyingPrice": 40000.0}
        ex = deribit_like({sym: entry}, {sym: market(40000.0, EXPIRY_2024_09_27, "call")})
        assert fetch_option_quotes(ex, "BTC", now_ms=NOW)["mark_usd"].iloc[0] == pytest.approx(4000.0)

    def test_markets_not_reloaded_when_present(self):
        sym = "A-C"
        ex = deribit_like({sym: option_entry(0.1, 40000.0)}, {sym: market(40000.0, EXPIRY_2024_09_27, "call")})
        ex.markets = ex.market_table
        fetch_option_quotes(ex, "BTC", now_ms=NOW)
        assert not ex.loaded

    def test_empty_chain(self):
        ex = deribit_like({}, {})
        assert fetch_option_quotes(ex, "BTC", now_ms=NOW).empty

    def test_unsupported_exchange(self):
        with pytest.raises(NotImplementedError):
            fetch_option_quotes(FakeExchange("kucoinfutures", has={}))


# ------------------------------------------------------ end-to-end surface
def synthetic_chain(now_ms):
    """A coin-quoted Deribit-style chain generated from known SVI slices."""
    truth, entries, markets = {}, {}, {}
    year_ms = 365 * 24 * 3600 * 1000
    for days, F in ((30, 40500.0), (90, 41500.0), (180, 43000.0)):
        T = days * 24 * 3600 * 1000 / year_ms
        params = SVIParams(a=0.20 * T, b=0.15 * math.sqrt(T), rho=-0.35, m=0.02,
                           sigma=0.15 + 0.1 * math.sqrt(T))
        truth[T] = params
        expiry = now_ms + days * 24 * 3600 * 1000
        for k in np.linspace(-0.5, 0.5, 21):
            K = round(F * math.exp(k), 0)
            kk = math.log(K / F)
            vol = float(params.implied_vol(kk, T))
            for kind in ("call", "put"):
                sym = f"BTC/USD:BTC-{days}D-{int(K)}-{kind[0].upper()}"
                usd = black76(F, K, T, vol, kind)
                entries[sym] = option_entry(usd / F, F)
                markets[sym] = market(float(K), expiry, kind)
    return truth, entries, markets


class TestEndToEnd:
    def test_recovers_the_surface_from_an_option_chain(self):
        truth, entries, markets = synthetic_chain(NOW)
        ex = deribit_like(entries, markets)
        quotes = add_implied_vols(fetch_option_quotes(ex, "BTC", now_ms=NOW))
        assert quotes["iv"].notna().all() and len(quotes) == 3 * 21 * 2
        surface, diag = fit_surface(quotes)

        assert len(diag) == 3 and diag["butterfly_free"].all()
        assert diag["n_points"].min() >= 15
        assert diag["rmse"].max() < 1e-6
        for T, params in truth.items():
            k = np.linspace(-0.4, 0.4, 9)
            assert np.allclose(surface.implied_vol(k, T), params.implied_vol(k, T), atol=2e-4)
        assert surface.is_arbitrage_free()

    def test_otm_selection_ignores_a_bad_itm_quote(self):
        """The ITM wing is dropped, so a garbage deep-ITM mark cannot corrupt the fit."""
        truth, entries, markets = synthetic_chain(NOW)
        itm_call = next(s for s in entries if s.endswith("-C") and "30D" in s and markets[s]["strike"] < 36000)
        entries[itm_call] = option_entry(entries[itm_call]["markPrice"] * 1.4, entries[itm_call]["underlyingPrice"])
        quotes = add_implied_vols(fetch_option_quotes(deribit_like(entries, markets), "BTC", now_ms=NOW))
        surface, diag = fit_surface(quotes)
        assert diag["rmse"].max() < 1e-6

    def test_arbitrage_violating_prices_become_nan_not_errors(self):
        truth, entries, markets = synthetic_chain(NOW)
        sym = next(iter(entries))
        entries[sym] = option_entry(5.0, entries[sym]["underlyingPrice"])      # 5 BTC > forward
        quotes = add_implied_vols(fetch_option_quotes(deribit_like(entries, markets), "BTC", now_ms=NOW))
        assert quotes["iv"].isna().sum() == 1
        fit_surface(quotes)

    def test_expiries_with_too_few_quotes_are_skipped(self):
        truth, entries, markets = synthetic_chain(NOW)
        quotes = add_implied_vols(fetch_option_quotes(deribit_like(entries, markets), "BTC", now_ms=NOW))
        first = quotes["expiry"].min()
        thin = pd.concat([quotes[quotes["expiry"] != first], quotes[quotes["expiry"] == first].head(3)])
        _, diag = fit_surface(thin)
        assert len(diag) == 2

    def test_nothing_to_fit_raises(self):
        truth, entries, markets = synthetic_chain(NOW)
        quotes = add_implied_vols(fetch_option_quotes(deribit_like(entries, markets), "BTC", now_ms=NOW))
        with pytest.raises(ValueError):
            fit_surface(quotes.head(3))


# ----------------------------------------------------------------- ccxt
class TestMakeExchange:
    def test_unknown_exchange(self):
        pytest.importorskip("ccxt")
        with pytest.raises(ValueError):
            make_exchange("definitely_not_an_exchange")

    def test_builds_a_real_ccxt_object_without_network(self):
        pytest.importorskip("ccxt")
        ex = make_exchange("deribit")
        assert ex.id == "deribit" and ex.enableRateLimit is True
        assert ex.has["fetchOptionChain"] and ex.has["fetchFundingRateHistory"]

    def test_options_override_defaults(self):
        pytest.importorskip("ccxt")
        assert make_exchange("binance", enableRateLimit=False).enableRateLimit is False


# ------------------------------------------------ robustness on real-world junk
def weekly_slice_with_price_floor(F=87000.0, days=5.0):
    """Reproduces a live Deribit failure: a weekly with wide strikes whose far-wing marks sit on the
    minimum tick (1e-4 coin), so their implied vols are meaningless."""
    T = days / 365
    truth = SVIParams(a=0.20 * T, b=0.15 * math.sqrt(T), rho=-0.35, m=0.02, sigma=0.15 + 0.1 * math.sqrt(T))
    rows = []
    for k in np.linspace(-0.9, 0.9, 61):
        K = F * math.exp(k)
        vol = float(truth.implied_vol(k, T))
        for kind in ("call", "put"):
            coin = max(round(black76(F, K, T, vol, kind) / F, 4), 1e-4)
            rows.append({"symbol": f"{kind}{k:.2f}", "expiry": pd.Timestamp("2026-12-25", tz="UTC"), "T": T,
                         "strike": K, "option_type": kind, "forward": F, "mark_usd": coin * F})
    return truth, add_implied_vols(pd.DataFrame(rows)), T


def vol_error_vs_truth(surface, truth, quotes, T, k_max=0.4):
    k = quotes["k"].to_numpy()
    k = k[np.abs(k) < k_max]
    return float(np.sqrt(np.mean((surface.implied_vol(k, T) - truth.implied_vol(k, T)) ** 2))) * 100


RAW = dict(min_iv=1e-3, min_price_fraction=0.0, weighting="uniform", trim_vol_pts=None, min_days_to_expiry=0)


class TestRobustFit:
    def test_unfiltered_fit_is_ruined_by_floor_priced_wings(self):
        truth, quotes, T = weekly_slice_with_price_floor()
        surface, diag = fit_surface(quotes, **RAW)
        assert diag["n_points"].iloc[0] > 50                      # the junk wings are all in
        assert not diag["butterfly_free"].iloc[0]                 # the symptom seen on the live run
        assert vol_error_vs_truth(surface, truth, quotes, T) > 10

    def test_default_filters_recover_the_true_smile(self):
        truth, quotes, T = weekly_slice_with_price_floor()
        surface, diag = fit_surface(quotes)
        assert diag["butterfly_free"].iloc[0]
        assert vol_error_vs_truth(surface, truth, quotes, T) < 1.0

    def test_price_filter_does_most_of_the_work(self):
        truth, quotes, T = weekly_slice_with_price_floor()
        surface, _ = fit_surface(quotes, **{**RAW, "min_price_fraction": 5e-4})
        assert vol_error_vs_truth(surface, truth, quotes, T) < 2.0

    def test_vega_weights_alone_help_but_do_not_replace_the_filter(self):
        truth, quotes, T = weekly_slice_with_price_floor()
        uniform, _ = fit_surface(quotes, **RAW)
        weighted, _ = fit_surface(quotes, **{**RAW, "weighting": "vega"})
        assert vol_error_vs_truth(weighted, truth, quotes, T) < vol_error_vs_truth(uniform, truth, quotes, T)

    def test_trimming_never_discards_most_of_a_slice(self):
        """Trimming a badly contaminated fit would remove the good points: it must back off."""
        truth, quotes, T = weekly_slice_with_price_floor()
        _, diag = fit_surface(quotes, **{**RAW, "trim_vol_pts": 3.0})
        assert diag["n_dropped"].iloc[0] <= 0.3 * (diag["n_points"].iloc[0] + diag["n_dropped"].iloc[0])

    def test_trimming_removes_an_isolated_bad_quote(self):
        truth, entries, markets = synthetic_chain(NOW)
        quotes = add_implied_vols(fetch_option_quotes(deribit_like(entries, markets), "BTC", now_ms=NOW))
        bad = quotes[(quotes["option_type"] == "call") & (quotes["k"] > 0.1)].index[3]
        quotes.loc[bad, ["iv", "w"]] = [quotes.loc[bad, "iv"] + 0.25,
                                        (quotes.loc[bad, "iv"] + 0.25) ** 2 * quotes.loc[bad, "T"]]
        _, plain = fit_surface(quotes, trim_vol_pts=None)
        _, trimmed = fit_surface(quotes)
        assert trimmed["n_dropped"].sum() >= 1
        assert trimmed["rmse"].max() < plain["rmse"].max() / 10

    def test_surface_remembers_the_quoted_strike_range_of_each_slice(self):
        truth, entries, markets = synthetic_chain(NOW)
        quotes = add_implied_vols(fetch_option_quotes(deribit_like(entries, markets), "BTC", now_ms=NOW))
        surface, diag = fit_surface(quotes)
        assert surface.k_ranges is not None and len(surface.k_ranges) == 3
        for (lo, hi), T in zip(surface.k_ranges, surface.times):
            used = quotes[(np.isclose(quotes["T"], T))]
            assert -0.5 - 1e-3 <= lo < 0 < hi <= 0.5 + 1e-3        # strikes are rounded to whole dollars
            assert lo >= used["k"].min() - 1e-9 and hi <= used["k"].max() + 1e-9

    def test_clean_chain_loses_nothing(self):
        truth, entries, markets = synthetic_chain(NOW)
        quotes = add_implied_vols(fetch_option_quotes(deribit_like(entries, markets), "BTC", now_ms=NOW))
        _, diag = fit_surface(quotes)
        assert (diag["n_dropped"] == 0).all()

    def test_expiries_closer_than_a_day_are_skipped(self):
        truth, quotes, T = weekly_slice_with_price_floor(days=0.5)
        with pytest.raises(ValueError):
            fit_surface(quotes)
        _, diag = fit_surface(quotes, min_days_to_expiry=0.0, min_price_fraction=0.0)
        assert len(diag) == 1

    def test_iv_bounds(self):
        truth, quotes, T = weekly_slice_with_price_floor()
        with pytest.raises(ValueError):
            fit_surface(quotes, min_iv=5.0)

    def test_weighting_validated(self):
        truth, quotes, T = weekly_slice_with_price_floor()
        with pytest.raises(ValueError):
            fit_surface(quotes, weighting="magic")
