#!/usr/bin/env python3
"""
Example: Comparing Pearson, Spearman, and Kendall Correlations

This script demonstrates how outliers affect different correlation methods.
We generate data on y = x + noise with 5% of outliers on y = -x.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from statlab import DistributionGenerator, StatisticalTests, InteractivePlots

# Initialize components
gen = DistributionGenerator(seed=42)
tests = StatisticalTests()
plots = InteractivePlots(theme="dark")

# Generate data: y = x + noise with 5% outliers
print("=" * 60)
print("CORRELATION COMPARISON: Effect of Outliers")
print("=" * 60)

data = gen.linear_with_outliers(
    n=200,
    slope=1.0,
    intercept=0.0,
    noise_std=0.5,
    outlier_fraction=0.05,  # 5% outliers
    outlier_strength=50     # 1-100: how far outliers deviate (50 = perpendicular)
)

print(f"\nData: {data.description}")
print(f"Total points: {len(data.x)}")
print(f"Normal points: {(~data.outlier_mask).sum()}")
print(f"Outliers: {data.outlier_mask.sum()}")

# Compute all three correlations
print("\n" + "-" * 60)
print("CORRELATION RESULTS")
print("-" * 60)

correlations = tests.compare_correlations(data.x, data.y)

for name, result in correlations.items():
    print(f"\n{result}")

# Analysis
print("\n" + "-" * 60)
print("ANALYSIS")
print("-" * 60)

pearson = correlations['pearson'].coefficient
spearman = correlations['spearman'].coefficient
kendall = correlations['kendall'].coefficient

print(f"""
Pearson correlation:  {pearson:.4f}
Spearman correlation: {spearman:.4f}
Kendall correlation:  {kendall:.4f}

Difference (Pearson - Spearman): {pearson - spearman:.4f}

Interpretation:
- Pearson is most affected by outliers (uses actual values)
- Spearman uses ranks, making it more robust
- Kendall counts concordant/discordant pairs, most robust

The {abs(pearson - spearman):.1%} difference between Pearson and Spearman
indicates the presence of outliers affecting the linear relationship.
""")

# Create and save visualization
print("-" * 60)
print("VISUALIZATION")
print("-" * 60)

fig = plots.correlation_comparison(data, correlations)
fig.write_html("correlation_comparison.html")
print("\n✓ Interactive plot saved to: correlation_comparison.html")
print("  Open this file in a browser to explore the visualization!")

# Also create scatter plot with outliers highlighted
fig2 = plots.scatter_with_outliers(data, show_regression=True, show_true_lines=True)
fig2.write_html("scatter_with_outliers.html")
print("✓ Scatter plot saved to: scatter_with_outliers.html")

print("\n" + "=" * 60)
print("Done! Open the HTML files in your browser to see the plots.")
print("=" * 60)
