"""The live-check script must keep working: it is the user's way to verify the module on real exchanges."""
import importlib.util
import pathlib

import pytest

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "live_check.py"


@pytest.fixture(scope="module")
def live():
    spec = importlib.util.spec_from_file_location("live_check", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_everything_passes_on_consistent_offline_exchanges(live, capsys):
    assert live.main(["all", "--offline"]) == 0
    out = capsys.readouterr().out
    assert "0 failed" in out and "[FAIL]" not in out
    for section in ("Funding snapshots", "Cross-exchange funding edges", "Funding history", "Options: deribit"):
        assert section in out


def test_disagreement_with_the_exchange_is_reported_as_failure(live, capsys):
    """If the exchange shows IVs 10 vol points higher than we compute, the check must FAIL."""
    assert live.main(["options", "--offline-corrupt"]) == 1
    out = capsys.readouterr().out
    assert "[FAIL] IV matches exchange mark IV" in out


@pytest.mark.parametrize("command", ["funding", "history", "options"])
def test_each_section_runs_alone(live, command, capsys):
    assert live.main([command, "--offline"]) == 0
    assert "[PASS]" in capsys.readouterr().out


def test_unknown_exchange_is_a_failed_check_not_a_crash(live, capsys):
    assert live.main(["funding", "--offline", "--exchanges", "binance,nonexistent"]) == 1
    assert "nonexistent: fetch funding" in capsys.readouterr().out


def test_plot_is_written(live, tmp_path, capsys):
    pytest.importorskip("matplotlib")
    png = tmp_path / "smiles.png"
    assert live.main(["options", "--offline", "--plot", str(png)]) == 0
    assert png.exists() and png.stat().st_size > 5_000


def test_falls_back_to_per_symbol_calls_when_bulk_endpoint_fails(live, capsys):
    class Flaky:
        id = "flaky"
        has = {"fetchFundingRates": True}

        def fetch_funding_rates(self, symbols=None):
            raise RuntimeError("bulk endpoint needs params")

        def fetch_funding_rate(self, symbol):
            return {"symbol": symbol, "fundingRate": 0.0001, "interval": "8h", "markPrice": 100.0,
                    "indexPrice": 100.0}

    snaps = live.snapshots_for(Flaky(), ["BTC/USDT:USDT", "ETH/USDT:USDT"])
    assert [s.symbol for s in snaps] == ["BTC/USDT:USDT", "ETH/USDT:USDT"]
    assert "falling back" in capsys.readouterr().out


def test_exchange_without_greeks_only_warns(live, capsys):
    exchanges = live.build_offline()
    exchanges["deribit"].has = {"fetchOptionChain": True}
    chk = live.Checks()
    args = live.argparse.Namespace(options_exchange="deribit", code="BTC", sample=5, plot=None, greeks_delay=0.0)
    live.cmd_options(args, exchanges, chk)
    assert not any(level == "FAIL" for level, _, _ in chk.results)
    assert any("no fetchGreeks" in detail for _, _, detail in chk.results)


class _Throttled(Exception):
    """Stands in for ccxt.DDoSProtection (the live run hit Deribit's request limit)."""


def _options_args(live, **kw):
    base = dict(options_exchange="deribit", code="BTC", sample=6, plot=None, greeks_delay=0.0)
    return live.argparse.Namespace(**{**base, **kw})


def test_throttled_greeks_calls_are_retried(live, monkeypatch, capsys):
    monkeypatch.setattr(live.time, "sleep", lambda s: None)
    exchanges = live.build_offline()
    ex = exchanges["deribit"]
    original, failures = ex.fetch_greeks, {"n": 0}

    def flaky(symbol):
        if failures["n"] < 2:
            failures["n"] += 1
            raise _Throttled('deribit {"error":{"code":10028,"message":"too_many_requests"}}')
        return original(symbol)
    ex.fetch_greeks = flaky
    chk = live.Checks()
    live.cmd_options(_options_args(live), exchanges, chk)
    assert failures["n"] == 2
    assert not any(level in ("FAIL", "WARN") for level, *_ in chk.results)
    assert any("IV matches exchange" in name for _, name, _ in chk.results)


def test_persistent_throttling_is_a_warning_not_a_failure(live, monkeypatch):
    sleeps = []
    monkeypatch.setattr(live.time, "sleep", sleeps.append)
    exchanges = live.build_offline()
    exchanges["deribit"].fetch_greeks = lambda s: (_ for _ in ()).throw(_Throttled("too_many_requests"))
    chk = live.Checks()
    live.cmd_options(_options_args(live), exchanges, chk)
    assert not any(level == "FAIL" for level, *_ in chk.results)
    assert any(level == "WARN" and "fetch_greeks" in name for level, name, _ in chk.results)
    assert sleeps[:3] == [1.0, 2.0, 4.0]                      # exponential backoff


def test_non_throttling_errors_are_not_retried(live, monkeypatch):
    monkeypatch.setattr(live.time, "sleep", lambda s: None)
    calls = []

    def broken():
        calls.append(1)
        raise ValueError("bad symbol")
    with pytest.raises(ValueError):
        live._call_with_retry(broken)
    assert len(calls) == 1


def test_cross_check_samples_both_calls_and_puts(live, capsys):
    assert live.main(["options", "--offline", "--sample", "8"]) == 0
    out = capsys.readouterr().out
    assert " call" in out and " put" in out


def test_dirty_weekly_chain_does_not_trip_the_surface_checks(live, capsys):
    """The offline fixture has a weekly with floor-priced wings (the live failure): no warnings allowed."""
    assert live.main(["options", "--offline"]) == 0
    out = capsys.readouterr().out
    assert "[WARN]" not in out and "ignored for calibration" in out


def test_extreme_funding_edges_are_flagged(live, capsys):
    exchanges = live.build_offline()
    exchanges["bybit"].bias = 0.03                      # absurd, transient-looking funding
    args = live.argparse.Namespace(exchanges="binance,bybit", symbols="BTC/USDT:USDT", top=3, fee=0.0016, hold=72.0)
    chk = live.Checks()
    live.cmd_funding(args, exchanges, chk)
    assert any(level == "WARN" and "not extreme" in name for level, name, _ in chk.results)


def _patch_rates(exchange, mutate):
    original = exchange.fetch_funding_rates

    def patched(symbols=None):
        data = original(symbols)
        mutate(data)
        return data
    exchange.fetch_funding_rates = patched


def _funding_args(live):
    return live.argparse.Namespace(exchanges="binance,bybit", symbols="BTC/USDT:USDT", top=3, fee=0.0016, hold=72.0)


def test_one_genuinely_extreme_funding_rate_is_a_warning_not_a_failure(live):
    """Live run: Bybit PHA at -1.175% per 4h tripped a hard 1% limit. Market extremes are not adapter bugs."""
    exchanges = live.build_offline()

    def spike(data):
        data["DOGE/USDT:USDT"]["fundingRate"] = -0.01175
    _patch_rates(exchanges["bybit"], spike)
    chk = live.Checks()
    live.cmd_funding(_funding_args(live), exchanges, chk)
    assert not any(level == "FAIL" for level, *_ in chk.results)
    assert any(level == "WARN" and "above 1% funding" in name and "DOGE" in detail
               for level, name, detail in chk.results)


def test_rates_in_percent_instead_of_decimals_fail_the_unit_check(live):
    exchanges = live.build_offline()

    def percent_units(data):
        for entry in data.values():
            entry["fundingRate"] *= 100              # 0.01% reported as 1.0
    _patch_rates(exchanges["bybit"], percent_units)
    chk = live.Checks()
    live.cmd_funding(_funding_args(live), exchanges, chk)
    assert any(level == "FAIL" and "bybit: rates finite and in decimal units" in name for level, name, _ in chk.results)


def test_wing_only_calendar_crossing_is_reported_separately(live, monkeypatch, capsys):
    exchanges = live.build_offline()
    from divergence.crypto import volatility
    original = volatility.SVISurface.calendar_violations

    def fake(self, k_grid=None, tol=1e-10):
        return [] if k_grid is None else [(0.1, 0.2, 1.4, 0.5, 0.4)]
    monkeypatch.setattr(volatility.SVISurface, "calendar_violations", fake)
    chk = live.Checks()
    live.cmd_options(_options_args(live), exchanges, chk)
    monkeypatch.setattr(volatility.SVISurface, "calendar_violations", original)
    assert any(level == "PASS" and "within quoted strikes" in name for level, name, _ in chk.results)
    assert any(level == "WARN" and "extrapolated wings only" in name for level, name, _ in chk.results)
