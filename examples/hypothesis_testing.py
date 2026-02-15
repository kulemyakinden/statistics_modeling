#!/usr/bin/env python3
"""
Example: Hypothesis Testing Demonstrations

This script shows various statistical tests and their interpretations.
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
print("HYPOTHESIS TESTING DEMONSTRATIONS")
print("=" * 60)

# =============================================================================
# 1. Two-Sample t-test
# =============================================================================
print("\n" + "-" * 60)
print("1. INDEPENDENT SAMPLES T-TEST")
print("-" * 60)

# Generate two groups with different means
group_a = gen.normal(50, mean=100, std=15)  # Control group
group_b = gen.normal(50, mean=110, std=15)  # Treatment group

print(f"\nGroup A (Control):  n={len(group_a)}, mean={np.mean(group_a):.2f}, std={np.std(group_a):.2f}")
print(f"Group B (Treatment): n={len(group_b)}, mean={np.mean(group_b):.2f}, std={np.std(group_b):.2f}")

result = tests.t_test_independent(group_a, group_b)
print(f"\n{result}")
print(f"Cohen's d effect size: {result.additional_info['effect_size_cohens_d']:.3f}")

# Visualize
fig = plots.box_plot_comparison({"Control": group_a, "Treatment": group_b}, "Treatment Effect")
fig.write_html("ttest_comparison.html")
print("\n✓ Saved: ttest_comparison.html")

# =============================================================================
# 2. Paired t-test
# =============================================================================
print("\n" + "-" * 60)
print("2. PAIRED SAMPLES T-TEST")
print("-" * 60)

# Before and after measurements
before = gen.normal(30, mean=150, std=20)
# After = Before + improvement + noise
improvement = 10
after = before + improvement + gen.normal(30, mean=0, std=5)

print(f"\nBefore: mean={np.mean(before):.2f}")
print(f"After:  mean={np.mean(after):.2f}")
print(f"Mean improvement: {np.mean(after - before):.2f}")

result = tests.t_test_paired(before, after)
print(f"\n{result}")

# =============================================================================
# 3. One-way ANOVA
# =============================================================================
print("\n" + "-" * 60)
print("3. ONE-WAY ANOVA")
print("-" * 60)

# Three treatment groups
group1 = gen.normal(40, mean=50, std=10)
group2 = gen.normal(40, mean=55, std=10)
group3 = gen.normal(40, mean=60, std=10)

print(f"\nGroup 1: mean={np.mean(group1):.2f}")
print(f"Group 2: mean={np.mean(group2):.2f}")
print(f"Group 3: mean={np.mean(group3):.2f}")

result = tests.anova_oneway(group1, group2, group3)
print(f"\n{result}")

# Visualize
fig = plots.box_plot_comparison({
    "Group 1": group1, 
    "Group 2": group2, 
    "Group 3": group3
}, "ANOVA: Three Groups")
fig.write_html("anova_comparison.html")
print("\n✓ Saved: anova_comparison.html")

# =============================================================================
# 4. Non-parametric alternative: Kruskal-Wallis
# =============================================================================
print("\n" + "-" * 60)
print("4. KRUSKAL-WALLIS TEST (Non-parametric ANOVA)")
print("-" * 60)

# Same data, non-parametric test
result = tests.kruskal_wallis(group1, group2, group3)
print(f"\n{result}")

# =============================================================================
# 5. Normality Testing
# =============================================================================
print("\n" + "-" * 60)
print("5. NORMALITY TESTS")
print("-" * 60)

# Test normal data
normal_data = gen.normal(100, mean=0, std=1)
print("\nTesting normally distributed data:")
shapiro = tests.shapiro_wilk(normal_data)
print(f"  {shapiro}")

# Test non-normal data (exponential)
exp_data = gen.exponential(100, scale=1)
print("\nTesting exponentially distributed data:")
shapiro = tests.shapiro_wilk(exp_data)
print(f"  {shapiro}")

# =============================================================================
# 6. Variance Tests
# =============================================================================
print("\n" + "-" * 60)
print("6. VARIANCE EQUALITY TESTS")
print("-" * 60)

# Groups with equal variance
equal_var_1 = gen.normal(50, mean=100, std=15)
equal_var_2 = gen.normal(50, mean=110, std=15)

# Groups with unequal variance
unequal_var_1 = gen.normal(50, mean=100, std=10)
unequal_var_2 = gen.normal(50, mean=110, std=25)

print("\nEqual variance groups:")
result = tests.levene_test(equal_var_1, equal_var_2)
print(f"  {result}")

print("\nUnequal variance groups:")
result = tests.levene_test(unequal_var_1, unequal_var_2)
print(f"  {result}")

print("\n" + "=" * 60)
print("Done! Check the HTML files for visualizations.")
print("=" * 60)
