#!/usr/bin/env python3
"""
Example: Exploring Different Probability Distributions

This script demonstrates how to generate and visualize various distributions.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from statlab import DistributionGenerator, StatisticalTests, InteractivePlots
import numpy as np

# Initialize
gen = DistributionGenerator(seed=42)
tests = StatisticalTests()
plots = InteractivePlots(theme="dark")

print("=" * 60)
print("DISTRIBUTION EXPLORER")
print("=" * 60)

# Generate different distributions
distributions = {
    "Normal (μ=0, σ=1)": gen.normal(1000, mean=0, std=1),
    "Exponential (λ=1)": gen.exponential(1000, scale=1),
    "Beta (α=2, β=5)": gen.beta(1000, a=2, b=5),
    "Chi-Square (df=5)": gen.chi_square(1000, df=5),
    "Student's t (df=3)": gen.student_t(1000, df=3),
    "Log-Normal": gen.lognormal(1000, mean=0, sigma=0.5),
}

for name, data in distributions.items():
    print(f"\n{name}")
    print(f"  Mean: {np.mean(data):.4f}")
    print(f"  Std:  {np.std(data):.4f}")
    print(f"  Min:  {np.min(data):.4f}")
    print(f"  Max:  {np.max(data):.4f}")
    
    # Test for normality
    if len(data) <= 5000:
        shapiro = tests.shapiro_wilk(data)
        print(f"  Shapiro-Wilk p-value: {shapiro.p_value:.4e}")
        print(f"  Normal? {'Yes' if shapiro.p_value > 0.05 else 'No'}")

# Create visualizations
print("\n" + "-" * 60)
print("Creating visualizations...")

# Normal distribution with tests
normal_data = gen.normal(1000, mean=0, std=1)
fig = plots.distribution_histogram(normal_data, "Normal Distribution", show_kde=True)
fig.write_html("normal_distribution.html")
print("✓ normal_distribution.html")

# Q-Q plot
fig_qq = plots.qq_plot(normal_data, "Q-Q Plot: Normal Data")
fig_qq.write_html("qq_plot_normal.html")
print("✓ qq_plot_normal.html")

# Heavy-tailed distribution (Cauchy)
cauchy_data = gen.cauchy(1000, loc=0, scale=1)
fig_cauchy = plots.distribution_histogram(
    cauchy_data[np.abs(cauchy_data) < 10],  # Trim extreme values for visualization
    "Cauchy Distribution (Heavy Tails)",
    show_normal_fit=True
)
fig_cauchy.write_html("cauchy_distribution.html")
print("✓ cauchy_distribution.html")

# Q-Q plot for Cauchy (shows deviation from normality)
fig_qq_cauchy = plots.qq_plot(cauchy_data[np.abs(cauchy_data) < 10], "Q-Q Plot: Cauchy (Heavy Tails)")
fig_qq_cauchy.write_html("qq_plot_cauchy.html")
print("✓ qq_plot_cauchy.html")

print("\n" + "=" * 60)
print("Done! Open the HTML files to explore the distributions.")
print("=" * 60)
