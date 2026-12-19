"""Performance / risk metrics for a series of periodic simple returns."""
import numpy as np
import pandas as pd

from divergence._validation import check_number, check_positive

__all__ = ["PerformanceAnalyzer"]


_EPS = 1e-12          # dispersion below this is floating-point noise, i.e. "zero"


def _is_zero(x):
    return not x > _EPS


def _as_series(name, values):
    series = pd.Series(np.asarray(values, dtype=float).ravel())
    if series.empty:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(series)):
        raise ValueError(f"{name} contains NaN or infinite values")
    if (series <= -1).any():
        raise ValueError(f"{name} contains returns <= -100%")
    return series


class PerformanceAnalyzer:
    """Performance metrics of simple periodic returns.

    :param returns: periodic simple returns (0.01 == +1%).
    :param benchmark_returns: optional benchmark returns of the same length
        (aligned by position, not by index).
    :param periods_per_year: 252 for daily, 12 for monthly, 365 for crypto, ...
    """

    def __init__(self, returns, benchmark_returns=None, periods_per_year=252):
        self.periods_per_year = check_positive("periods_per_year", periods_per_year)
        self.returns = _as_series("returns", returns)
        self.benchmark_returns = None
        if benchmark_returns is not None:
            self.benchmark_returns = _as_series("benchmark_returns", benchmark_returns)
            if len(self.benchmark_returns) != len(self.returns):
                raise ValueError("returns and benchmark_returns must have the same length")

    # -- helpers ---------------------------------------------------------
    def _need_benchmark(self, what):
        if self.benchmark_returns is None:
            raise ValueError(f"Benchmark returns must be provided to calculate {what}.")
        return self.benchmark_returns

    def _wealth(self):
        """Wealth index starting at 1.0 *before* the first period."""
        return pd.concat([pd.Series([1.0]), (1 + self.returns).cumprod()], ignore_index=True)

    def _drawdowns(self):
        wealth = self._wealth()
        return wealth / wealth.cummax() - 1.0

    # -- returns / risk --------------------------------------------------
    def calculate_cumulative_return(self):
        """Cumulative return series ``prod(1 + r) - 1``."""
        return (1 + self.returns).cumprod() - 1

    def calculate_annualized_return(self):
        """Geometric annualised return."""
        total = (1 + self.returns).prod()
        years = len(self.returns) / self.periods_per_year
        return float(total ** (1 / years) - 1)

    def calculate_volatility(self):
        """Annualised standard deviation of returns (sample, ddof=1)."""
        return float(self.returns.std() * np.sqrt(self.periods_per_year))

    def calculate_sharpe_ratio(self, risk_free_rate=0.0):
        """Annualised Sharpe ratio; ``risk_free_rate`` is annual. NaN if volatility is 0."""
        excess = self.returns - check_number("risk_free_rate", risk_free_rate) / self.periods_per_year
        std = excess.std()
        if _is_zero(std):
            return float("nan")
        return float(excess.mean() / std * np.sqrt(self.periods_per_year))

    def calculate_sortino_ratio(self, target_return=0.0):
        """Annualised Sortino ratio; ``target_return`` is an annual minimum acceptable return.

        Downside deviation is ``sqrt(mean(min(r - target, 0) ** 2))`` over *all*
        periods. NaN if there is no downside.
        """
        target = check_number("target_return", target_return) / self.periods_per_year
        shortfall = np.minimum(self.returns - target, 0.0)
        downside = np.sqrt((shortfall ** 2).mean())
        if _is_zero(downside):
            return float("nan")
        return float((self.returns.mean() - target) / downside * np.sqrt(self.periods_per_year))

    def calculate_max_drawdown(self):
        """Maximum peak-to-trough decline of wealth (a number in ``[-1, 0]``)."""
        return float(self._drawdowns().min())

    def calculate_average_drawdown(self):
        """Mean drawdown over the periods spent below a previous peak (NaN if never)."""
        dd = self._drawdowns()
        below = dd[dd < 0]
        return float(below.mean()) if len(below) else float("nan")

    # -- benchmark-relative ----------------------------------------------
    def calculate_information_ratio(self):
        """Annualised mean active return divided by tracking error."""
        active = self.returns - self._need_benchmark("Information Ratio")
        std = active.std()
        if _is_zero(std):
            return float("nan")
        return float(active.mean() / std * np.sqrt(self.periods_per_year))

    def calculate_beta(self):
        """OLS beta ``cov(r, b) / var(b)`` (NaN for a constant benchmark)."""
        bench = self._need_benchmark("Beta")
        if _is_zero(bench.std()):
            return float("nan")
        var = bench.var()
        return float(self.returns.cov(bench) / var)

    def calculate_alpha(self, risk_free_rate=0.0):
        """Annualised Jensen's alpha from the CAPM regression of excess returns.

        ``alpha = mean(r - rf) - beta * mean(b - rf)`` per period, times
        ``periods_per_year``; ``risk_free_rate`` is annual.
        """
        bench = self._need_benchmark("Alpha")
        rf = check_number("risk_free_rate", risk_free_rate) / self.periods_per_year
        beta = self.calculate_beta()
        alpha = (self.returns - rf).mean() - beta * (bench - rf).mean()
        return float(alpha * self.periods_per_year)

    def summary(self, verbose=True):
        """Dictionary of all metrics; printed too unless ``verbose=False``."""
        result = {
            "Cumulative Return": float(self.calculate_cumulative_return().iloc[-1]),
            "Annualized Return": self.calculate_annualized_return(),
            "Volatility": self.calculate_volatility(),
            "Sharpe Ratio": self.calculate_sharpe_ratio(),
            "Sortino Ratio": self.calculate_sortino_ratio(),
            "Maximum Drawdown": self.calculate_max_drawdown(),
            "Average Drawdown": self.calculate_average_drawdown(),
        }
        if self.benchmark_returns is not None:
            result["Information Ratio"] = self.calculate_information_ratio()
            result["Alpha"] = self.calculate_alpha()
            result["Beta"] = self.calculate_beta()
        if verbose:
            for name, value in result.items():
                print(f"{name}: {value}")
        return result
