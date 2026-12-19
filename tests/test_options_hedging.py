import numpy as np
import pytest

from divergence.options.greeks import delta, gamma, vega
from divergence.options.hedging import (
    HedgeOption, delta_hedging, gamma_hedging, portfolio_hedging,
    simulate_delta_hedge, vega_hedging,
)
from divergence.options.pricing import black_scholes

ARGS = dict(S=100, K=100, T=1.0, r=0.05, sigma=0.2)
H1 = HedgeOption(K=110, T=0.5, option_type="call")
H2 = HedgeOption(K=90, T=1.5, option_type="put")


class TestDelta:
    def test_long_call_is_hedged_by_short_underlying(self):
        units = delta_hedging(**ARGS, option_type="call", num_options=10)
        assert units == pytest.approx(-10 * delta(**ARGS, option_type="call"))
        assert units < 0

    def test_long_put_is_hedged_by_long_underlying(self):
        assert delta_hedging(**ARGS, option_type="put", num_options=10) > 0

    def test_short_option_flips_sign(self):
        long_ = delta_hedging(**ARGS, num_options=5)
        short = delta_hedging(**ARGS, num_options=-5)
        assert short == pytest.approx(-long_)

    def test_contract_multiplier(self):
        assert delta_hedging(**ARGS, num_options=3, contract_multiplier=100) == \
            pytest.approx(100 * delta_hedging(**ARGS, num_options=3))

    def test_portfolio_value_derives_number_of_options(self):
        price = black_scholes(**ARGS, option_type="call")
        by_value = delta_hedging(**ARGS, portfolio_value=100_000, pricing_method=black_scholes)
        by_count = delta_hedging(**ARGS, num_options=100_000 / price)
        assert by_value == pytest.approx(by_count)

    def test_readme_example_is_stable(self):
        assert delta_hedging(100, 100, 1, 0.05, 0.2, "call", 100000, black_scholes) == \
            pytest.approx(-6093.732917179444)

    def test_default_pricing_method(self):
        assert delta_hedging(**ARGS) == pytest.approx(
            delta_hedging(**ARGS, pricing_method=black_scholes))

    def test_hedged_position_has_zero_delta(self):
        n = 25
        total = n * delta(**ARGS, option_type="call") + delta_hedging(**ARGS, num_options=n)
        assert total == pytest.approx(0, abs=1e-12)


class TestGammaVega:
    def test_gamma_hedge_neutralises_gamma(self):
        n = 40
        n_h = gamma_hedging(**ARGS, num_options=n, hedge_option=H1)
        g_total = n * gamma(**ARGS) + n_h * gamma(100, H1.K, H1.T, 0.05, 0.2)
        assert g_total == pytest.approx(0, abs=1e-10)

    def test_vega_hedge_neutralises_vega(self):
        n = 40
        n_h = vega_hedging(**ARGS, num_options=n, hedge_option=H2)
        v_total = n * vega(**ARGS) + n_h * vega(100, H2.K, H2.T, 0.05, 0.2)
        assert v_total == pytest.approx(0, abs=1e-8)

    def test_long_position_is_hedged_by_short_hedge_option(self):
        assert gamma_hedging(**ARGS, num_options=10, hedge_option=H1) < 0

    def test_hedge_option_required(self):
        with pytest.raises(ValueError):
            gamma_hedging(**ARGS, num_options=1)
        with pytest.raises(ValueError):
            vega_hedging(**ARGS, num_options=1)

    def test_hedge_option_sigma_override(self):
        h = HedgeOption(K=110, T=0.5, option_type="call", sigma=0.3)
        n_h = gamma_hedging(**ARGS, num_options=10, hedge_option=h)
        expected = -10 * gamma(**ARGS) / gamma(100, 110, 0.5, 0.05, 0.3)
        assert n_h == pytest.approx(expected)


class TestPortfolioHedging:
    def test_all_greeks_neutral(self):
        n = 50
        res = portfolio_hedging(**ARGS, option_type="call", num_options=n, hedge_options=(H1, H2))
        n1, n2, und = res["hedge_option_1"], res["hedge_option_2"], res["underlying"]
        g = lambda f, h, **kw: f(100, h.K, h.T, 0.05, 0.2, **kw)
        total_gamma = n * gamma(**ARGS) + n1 * g(gamma, H1) + n2 * g(gamma, H2)
        total_vega = n * vega(**ARGS) + n1 * g(vega, H1) + n2 * g(vega, H2)
        total_delta = (n * delta(**ARGS, option_type="call")
                       + n1 * g(delta, H1, option_type="call")
                       + n2 * g(delta, H2, option_type="put") + und)
        assert total_gamma == pytest.approx(0, abs=1e-9)
        assert total_vega == pytest.approx(0, abs=1e-7)
        assert total_delta == pytest.approx(0, abs=1e-9)

    def test_requires_two_hedge_options(self):
        with pytest.raises(ValueError):
            portfolio_hedging(**ARGS, num_options=1, hedge_options=(H1,))
        with pytest.raises(ValueError):
            portfolio_hedging(**ARGS, num_options=1)

    def test_collinear_hedges_rejected(self):
        with pytest.raises(ValueError):
            portfolio_hedging(**ARGS, num_options=1, hedge_options=(H1, H1))

    def test_hedge_option_type_checked(self):
        with pytest.raises(TypeError):
            portfolio_hedging(**ARGS, num_options=1, hedge_options=((110, 0.5), (90, 1.0)))


class TestSimulation:
    @pytest.mark.parametrize("kind", ["call", "put"])
    def test_hedged_pnl_centred_at_zero(self, kind):
        pnl = simulate_delta_hedge(100, 100, 1, 0.05, 0.2, kind, n_steps=252, n_paths=20_000, seed=1)
        assert abs(pnl.mean()) < 4 * pnl.std() / np.sqrt(len(pnl))
        assert pnl.std() < 1.0          # an unhedged short call has std ~ 14

    def test_error_decreases_with_rebalancing_frequency(self):
        stds = [simulate_delta_hedge(100, 100, 1, 0.05, 0.2, "call", n, 10_000, seed=2).std()
                for n in (4, 16, 64, 256)]
        assert stds == sorted(stds, reverse=True)
        assert stds[0] / stds[-1] > 4

    def test_hedge_is_drift_independent(self):
        pnl = simulate_delta_hedge(100, 100, 1, 0.05, 0.2, "call", 252, 20_000, seed=3, drift=0.20)
        assert abs(pnl.mean()) < 4 * pnl.std() / np.sqrt(len(pnl))

    def test_transaction_costs_hurt(self):
        free = simulate_delta_hedge(100, 100, 1, 0.05, 0.2, "call", 52, 5000, seed=4)
        costly = simulate_delta_hedge(100, 100, 1, 0.05, 0.2, "call", 52, 5000, seed=4,
                                      transaction_cost=0.002)
        assert costly.mean() < free.mean() - 0.1

    def test_dividends(self):
        pnl = simulate_delta_hedge(100, 100, 1, 0.05, 0.2, "call", 252, 20_000, seed=5, q=0.03)
        assert abs(pnl.mean()) < 4 * pnl.std() / np.sqrt(len(pnl))

    def test_validation(self):
        with pytest.raises(ValueError):
            simulate_delta_hedge(100, 100, 0, 0.05, 0.2)
        with pytest.raises(ValueError):
            simulate_delta_hedge(100, 100, 1, 0.05, 0.2, n_steps=0)
