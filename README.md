# 📊 StatLab - Interactive Statistical Analysis Toolkit

A comprehensive Python library for generating distributions, performing statistical tests, and creating interactive visualizations to demonstrate statistical methods.

## ✨ Features

- **Distribution Generators**: Generate samples from 15+ probability distributions
- **Statistical Tests**: Pearson, Spearman, Kendall correlations, t-tests, ANOVA, normality tests, and more
- **Interactive Plots**: Beautiful Plotly visualizations with dark theme
- **Streamlit Dashboard**: Full-featured web app for interactive exploration

## 🚀 Quick Start

### Installation

```bash
cd Statistics
pip install -r requirements.txt
```

### Run the Interactive Dashboard

```bash
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

### Run Examples

```bash
# Correlation comparison with outliers
python examples/correlation_comparison.py

# Distribution explorer
python examples/distribution_demo.py

# Hypothesis testing
python examples/hypothesis_testing.py
```

## 📖 Usage

### Basic Example: Correlation Comparison

```python
from statlab import DistributionGenerator, StatisticalTests, InteractivePlots

# Initialize
gen = DistributionGenerator(seed=42)
tests = StatisticalTests()
plots = InteractivePlots()

# Generate data: y = x + noise with 5% outliers on y = -x
data = gen.linear_with_outliers(
    n=200,
    slope=1.0,
    noise_std=0.5,
    outlier_fraction=0.05,
    outlier_slope=-1.0
)

# Compare correlations
correlations = tests.compare_correlations(data.x, data.y)

print(f"Pearson:  {correlations['pearson'].coefficient:.4f}")
print(f"Spearman: {correlations['spearman'].coefficient:.4f}")
print(f"Kendall:  {correlations['kendall'].coefficient:.4f}")

# Create visualization
fig = plots.correlation_comparison(data, correlations)
fig.show()
```

### Generate Distributions

```python
from statlab import DistributionGenerator

gen = DistributionGenerator(seed=42)

# Basic distributions
normal = gen.normal(1000, mean=0, std=1)
uniform = gen.uniform(1000, low=0, high=10)
exponential = gen.exponential(1000, scale=2)
beta = gen.beta(1000, a=2, b=5)

# Synthetic datasets
linear_data = gen.linear_with_noise(100, slope=2, noise_std=0.5)
quadratic_data = gen.quadratic_with_noise(100, a=1, b=0, c=0)
heteroscedastic = gen.heteroscedastic(100, slope=1, noise_scale=0.1)
```

### Statistical Tests

```python
from statlab import StatisticalTests
import numpy as np

tests = StatisticalTests(alpha=0.05)

# Correlations
x = np.random.randn(100)
y = 2 * x + np.random.randn(100) * 0.5

pearson = tests.pearson_correlation(x, y)
spearman = tests.spearman_correlation(x, y)
kendall = tests.kendall_correlation(x, y)

# T-tests
group_a = np.random.normal(100, 15, 50)
group_b = np.random.normal(110, 15, 50)
result = tests.t_test_independent(group_a, group_b)

# Normality tests
shapiro = tests.shapiro_wilk(x)
ks = tests.kolmogorov_smirnov(x)

# ANOVA
result = tests.anova_oneway(group_a, group_b, np.random.normal(105, 15, 50))
```

### Interactive Plots

```python
from statlab import InteractivePlots

plots = InteractivePlots(theme="dark")

# Scatter with outliers
fig = plots.scatter_with_outliers(data, show_regression=True)

# Distribution histogram
fig = plots.distribution_histogram(data, show_kde=True, show_normal_fit=True)

# Q-Q plot
fig = plots.qq_plot(data, title="Normality Check")

# Box plot comparison
fig = plots.box_plot_comparison({"A": group_a, "B": group_b})

# Regression diagnostics (4-panel)
fig = plots.regression_diagnostics(x, y)

# Correlation heatmap
fig = plots.correlation_heatmap(multivariate_data, labels=["X1", "X2", "X3"])
```

## 🎯 Experiments in Dashboard

1. **Correlation Comparison (Outliers)**: See how Pearson, Spearman, and Kendall correlations respond differently to outliers

2. **Distribution Explorer**: Generate and visualize 10+ distributions with normality tests

3. **Anscombe's Quartet**: Classic demonstration of why visualization matters

4. **Central Limit Theorem**: Interactive demonstration of CLT with various population distributions

5. **Regression Diagnostics**: 4-panel diagnostic plots for regression analysis

## 📁 Project Structure

```
Statistics/
├── statlab/
│   ├── __init__.py
│   ├── distributions.py   # Distribution generators
│   ├── tests.py           # Statistical tests
│   └── plots.py           # Interactive visualizations
├── examples/
│   ├── correlation_comparison.py
│   ├── distribution_demo.py
│   └── hypothesis_testing.py
├── app.py                 # Streamlit dashboard
├── requirements.txt
└── README.md
```

## 🎨 Visualization Theme

The library uses a beautiful dark theme with:
- **Primary**: Coral red (#FF6B6B)
- **Secondary**: Teal (#4ECDC4)
- **Accent**: Yellow (#FFE66D)
- **Background**: Deep blue-gray gradient

## 📚 Available Distributions

| Distribution | Method | Parameters |
|-------------|--------|------------|
| Normal | `normal()` | mean, std |
| Uniform | `uniform()` | low, high |
| Exponential | `exponential()` | scale |
| Poisson | `poisson()` | lambda |
| Binomial | `binomial()` | trials, p |
| Beta | `beta()` | a, b |
| Gamma | `gamma()` | shape, scale |
| Chi-Square | `chi_square()` | df |
| Student's t | `student_t()` | df |
| F | `f_distribution()` | dfnum, dfden |
| Log-Normal | `lognormal()` | mean, sigma |
| Weibull | `weibull()` | a |
| Pareto | `pareto()` | a |
| Cauchy | `cauchy()` | loc, scale |
| Laplace | `laplace()` | loc, scale |

## 📊 Available Tests

| Category | Tests |
|----------|-------|
| Correlation | Pearson, Spearman, Kendall |
| T-tests | Independent, Paired, One-sample |
| ANOVA | One-way ANOVA |
| Normality | Shapiro-Wilk, Kolmogorov-Smirnov, Anderson-Darling |
| Non-parametric | Mann-Whitney U, Wilcoxon, Kruskal-Wallis |
| Variance | Levene, Bartlett |
| Categorical | Chi-square (independence, goodness-of-fit) |

## License

MIT License
