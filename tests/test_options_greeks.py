import math

import pytest

from divergence.options.greeks import delta, gamma, greeks_summary, rho, theta, vega
from divergence.options.pricing import black_scholes

CASES = [
    (100, 100, 1.0, 0.05, 0.2, 0.0), (100, 90, 0.5, 0.03, 0.3, 0.02),
    (80, 100, 2.0, 0.01, 0.25, 0.0), (120, 100, 0.25, 0.04, 0.35, 0.03),
]


def fd(f, x, h):
    return (f(x + h) - f(x - h)) / (2 * h)


@pytest.mark.parametrize("S,K,T,r,sigma,q", CASES)
@pytest.mark.parametrize("kind", ["call", "put"])
class TestFiniteDifferences:
    def test_delta(self, S, K, T, r, sigma, q, kind):
        num = fd(lambda s: black_scholes(s, K, T, r, sigma, kind, q), S, 1e-3)
        assert delta(S, K, T, r, sigma, kind, q) == pytest.approx(num, abs=1e-6)

    def test_gamma(self, S, K, T, r, sigma, q, kind):
        h = 1e-2
        num = (black_scholes(S + h, K, T, r, sigma, kind, q) - 2 * black_scholes(S, K, T, r, sigma, kind, q)
               + black_scholes(S - h, K, T, r, sigma, kind, q)) / h ** 2
        assert gamma(S, K, T, r, sigma, q) == pytest.approx(num, abs=1e-5)

    def test_vega(self, S, K, T, r, sigma, q, kind):
        num = fd(lambda v: black_scholes(S, K, T, r, v, kind, q), sigma, 1e-5)
        assert vega(S, K, T, r, sigma, q) == pytest.approx(num, rel=1e-6)

    def test_theta(self, S, K, T, r, sigma, q, kind):
        num = -fd(lambda t: black_scholes(S, K, t, r, sigma, kind, q), T, 1e-5)
        assert theta(S, K, T, r, sigma, kind, q) == pytest.approx(num, rel=1e-5, abs=1e-6)

    def test_rho(self, S, K, T, r, sigma, q, kind):
        num = fd(lambda rr: black_scholes(S, K, T, rr, sigma, kind, q), r, 1e-6)
        assert rho(S, K, T, r, sigma, kind, q) == pytest.approx(num, rel=1e-5, abs=1e-6)


@pytest.mark.parametrize("S,K,T,r,sigma,q", CASES)
def test_call_put_relations(S, K, T, r, sigma, q):
    assert delta(S, K, T, r, sigma, "call", q) - delta(S, K, T, r, sigma, "put", q) == pytest.approx(math.exp(-q * T))
    assert -1 <= delta(S, K, T, r, sigma, "put", q) <= 0 <= delta(S, K, T, r, sigma, "call", q) <= 1
    assert gamma(S, K, T, r, sigma, q) > 0 and vega(S, K, T, r, sigma, q) > 0


def test_reference_values():
    assert delta(100, 100, 1, 0.05, 0.2, "call") == pytest.approx(0.6368306511756191)
    assert gamma(100, 100, 1, 0.05, 0.2) == pytest.approx(0.018762017345846895)
    assert vega(100, 100, 1, 0.05, 0.2) == pytest.approx(37.52403469169379)


def test_summary_keys_and_values():
    g = greeks_summary(100, 100, 1, 0.05, 0.2, "put")
    assert set(g) == {"Delta", "Gamma", "Theta", "Vega", "Rho"}
    assert g["Delta"] == delta(100, 100, 1, 0.05, 0.2, "put")


@pytest.mark.parametrize("kwargs", [dict(T=0), dict(sigma=0), dict(S=-1), dict(K=0)])
def test_invalid_inputs(kwargs):
    args = dict(S=100, K=100, T=1, r=0.05, sigma=0.2)
    args.update(kwargs)
    with pytest.raises(ValueError):
        delta(**args)
    with pytest.raises(ValueError):
        gamma(**args)


def test_invalid_option_type():
    with pytest.raises(ValueError):
        delta(100, 100, 1, 0.05, 0.2, "forward")
