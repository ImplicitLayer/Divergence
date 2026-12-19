import numpy as np
import pytest

from divergence.options.pricing import black_scholes
from divergence.options.strategies import (
    OptionLeg, bear_put_spread, bear_put_spread_legs, bull_call_spread,
    bull_call_spread_legs, covered_call, covered_call_legs, iron_condor,
    iron_condor_legs, straddle, straddle_legs, strangle, strangle_legs,
    strategy_payoff, strategy_premium, strategy_profit,
)

A = dict(S=100, T=1.0, r=0.05, sigma=0.2)
c = lambda k: black_scholes(100, k, 1, 0.05, 0.2, "call")
p = lambda k: black_scholes(100, k, 1, 0.05, 0.2, "put")


class TestPremiums:
    def test_bull_call_spread_is_a_debit(self):
        assert bull_call_spread(**A, K1=95, K2=105) == pytest.approx(c(95) - c(105))
        assert bull_call_spread(**A, K1=95, K2=105) > 0

    def test_bear_put_spread_is_a_debit(self):
        assert bear_put_spread(**A, K1=105, K2=95) == pytest.approx(p(105) - p(95))
        assert bear_put_spread(**A, K1=105, K2=95) > 0

    def test_straddle_and_strangle(self):
        assert straddle(**A, K=100) == pytest.approx(c(100) + p(100))
        assert strangle(**A, K1=105, K2=95) == pytest.approx(c(105) + p(95))
        assert strangle(**A, K1=105, K2=95) < straddle(**A, K=100)

    def test_iron_condor_is_a_net_credit(self):
        value = iron_condor(**A, K1=90, K2=95, K3=105, K4=110)
        assert value == pytest.approx(p(90) - p(95) - c(105) + c(110))
        assert value < 0

    def test_covered_call_net_investment(self):
        assert covered_call(**A, K=105) == pytest.approx(100 - c(105))

    def test_custom_pricing_method(self):
        flat = lambda S, K, T, r, sigma, option_type: 1.0
        assert bull_call_spread(**A, K1=95, K2=105, pricing_method=flat) == 0.0
        assert straddle(**A, K=100, pricing_method=flat) == 2.0


class TestStrikeValidation:
    def test_bull_call_spread_order(self):
        with pytest.raises(ValueError):
            bull_call_spread(**A, K1=105, K2=95)

    def test_bear_put_spread_order(self):
        """Regression: the old example used (95, 105), which is a *bull* put spread."""
        with pytest.raises(ValueError):
            bear_put_spread(**A, K1=95, K2=105)

    def test_iron_condor_order(self):
        with pytest.raises(ValueError):
            iron_condor(**A, K1=90, K2=95, K3=110, K4=105)
        with pytest.raises(ValueError):
            iron_condor(**A, K1=90, K2=90, K3=105, K4=110)


class TestExpiryPayoffs:
    ST = np.array([50, 90, 95, 100, 105, 110, 150], dtype=float)

    def test_bull_call_spread_profile(self):
        legs = bull_call_spread_legs(95, 105)
        payoff = strategy_payoff(legs, self.ST)
        assert payoff.min() == 0 and payoff.max() == 10
        assert list(payoff) == [0, 0, 0, 5, 10, 10, 10]

    def test_bear_put_spread_profile(self):
        payoff = strategy_payoff(bear_put_spread_legs(105, 95), self.ST)
        assert list(payoff) == [10, 10, 10, 5, 0, 0, 0]

    def test_iron_condor_max_loss_and_profit(self):
        legs = iron_condor_legs(90, 95, 105, 110)
        premium = strategy_premium(legs, **A)
        profit = strategy_profit(legs, self.ST, premium)
        assert profit.max() == pytest.approx(-premium)            # keep the whole credit
        assert profit.min() == pytest.approx(-5 - premium)         # wing width minus credit
        assert profit[3] == pytest.approx(-premium)                # ST = 100, inside the body

    def test_straddle_breakevens(self):
        legs = straddle_legs(100)
        prem = strategy_premium(legs, **A)
        for ST in (100 - prem, 100 + prem):
            assert strategy_profit(legs, ST, prem) == pytest.approx(0, abs=1e-9)

    def test_strangle_payoff(self):
        legs = strangle_legs(105, 95)
        assert list(strategy_payoff(legs, self.ST)) == [45, 5, 0, 0, 0, 5, 45]

    def test_covered_call_profit_capped_at_strike(self):
        legs = covered_call_legs(105)
        premium = covered_call(**A, K=105)
        high = strategy_profit(legs, 200.0, premium, stock=1.0)
        assert high == pytest.approx(105 - premium)
        assert strategy_profit(legs, 100.0, premium, stock=1.0) == pytest.approx(100 - premium)

    def test_scalar_in_scalar_out(self):
        assert isinstance(strategy_payoff(straddle_legs(100), 120.0), float)

    def test_put_call_parity_of_synthetic_position(self):
        legs = [OptionLeg(100, "call", 1), OptionLeg(100, "put", -1)]
        ST = np.linspace(50, 150, 11)
        assert np.allclose(strategy_payoff(legs, ST), ST - 100)
