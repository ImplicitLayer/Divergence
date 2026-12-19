"""Performance analysis of a return series versus a benchmark."""
import numpy as np
import pandas as pd

from divergence.performance import PerformanceAnalyzer

rng = np.random.default_rng(42)
returns = pd.Series(rng.normal(0.001, 0.02, 252))             # 252 trading days
benchmark_returns = pd.Series(rng.normal(0.0005, 0.015, 252))

analyzer = PerformanceAnalyzer(returns, benchmark_returns, periods_per_year=252)
analyzer.summary()
