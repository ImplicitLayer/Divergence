"""Deprecated misspelled package name; use :mod:`divergence.performance`."""
import warnings

from divergence.performance import *          # noqa: F401,F403
from divergence.performance import PerformanceAnalyzer, performance  # noqa: F401

warnings.warn("divergence.perfomance is a misspelling and will be removed; "
              "use divergence.performance", DeprecationWarning, stacklevel=2)
