"""
StatLab - Interactive Statistical Analysis Toolkit

A comprehensive library for generating distributions, performing statistical tests,
and creating interactive visualizations to demonstrate statistical methods.
"""

from .distributions import DistributionGenerator
from .tests import StatisticalTests
from .plots import InteractivePlots

__version__ = "1.0.0"
__all__ = ["DistributionGenerator", "StatisticalTests", "InteractivePlots"]
