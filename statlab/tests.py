"""
Statistical tests and methods module.

Provides a unified interface for various statistical tests including:
- Correlation coefficients (Pearson, Spearman, Kendall)
- Hypothesis tests (t-test, ANOVA, chi-square, etc.)
- Normality tests
- Non-parametric tests
"""

import numpy as np
from scipy import stats
from typing import Tuple, Optional, Dict, Any, List
from dataclasses import dataclass
import warnings


@dataclass
class TestResult:
    """Container for statistical test results."""
    test_name: str
    statistic: float
    p_value: float
    interpretation: str
    additional_info: Dict[str, Any]
    
    def __repr__(self):
        return (
            f"{self.test_name}\n"
            f"  Statistic: {self.statistic:.6f}\n"
            f"  P-value: {self.p_value:.6f}\n"
            f"  {self.interpretation}"
        )


@dataclass
class CorrelationResult:
    """Container for correlation analysis results."""
    method: str
    coefficient: float
    p_value: float
    confidence_interval: Optional[Tuple[float, float]]
    interpretation: str
    
    def __repr__(self):
        ci_str = ""
        if self.confidence_interval:
            ci_str = f"\n  95% CI: [{self.confidence_interval[0]:.4f}, {self.confidence_interval[1]:.4f}]"
        return (
            f"{self.method} Correlation\n"
            f"  r = {self.coefficient:.6f}\n"
            f"  p = {self.p_value:.6f}{ci_str}\n"
            f"  {self.interpretation}"
        )


class StatisticalTests:
    """
    Comprehensive statistical testing toolkit.
    
    Examples
    --------
    >>> tests = StatisticalTests()
    >>> x = np.random.randn(100)
    >>> y = 2 * x + np.random.randn(100) * 0.5
    >>> results = tests.compare_correlations(x, y)
    >>> for r in results:
    ...     print(r)
    """
    
    def __init__(self, alpha: float = 0.05):
        """
        Initialize with significance level.
        
        Parameters
        ----------
        alpha : float
            Significance level for hypothesis tests (default 0.05)
        """
        self.alpha = alpha
    
    # ==================== Correlation Methods ====================
    
    def pearson_correlation(
        self, 
        x: np.ndarray, 
        y: np.ndarray,
        compute_ci: bool = True
    ) -> CorrelationResult:
        """
        Compute Pearson correlation coefficient.
        
        Measures linear correlation between two variables.
        Sensitive to outliers and assumes normality.
        
        Parameters
        ----------
        x, y : array-like
            Input arrays
        compute_ci : bool
            Whether to compute 95% confidence interval using Fisher transformation
            
        Returns
        -------
        CorrelationResult
            Contains coefficient, p-value, CI, and interpretation
        """
        r, p = stats.pearsonr(x, y)
        
        ci = None
        if compute_ci and len(x) > 3:
            ci = self._correlation_ci(r, len(x))
        
        interpretation = self._interpret_correlation(r, p, "Pearson")
        
        return CorrelationResult(
            method="Pearson",
            coefficient=r,
            p_value=p,
            confidence_interval=ci,
            interpretation=interpretation
        )
    
    def spearman_correlation(
        self, 
        x: np.ndarray, 
        y: np.ndarray,
        compute_ci: bool = True
    ) -> CorrelationResult:
        """
        Compute Spearman rank correlation coefficient.
        
        Measures monotonic relationship between variables.
        More robust to outliers than Pearson.
        Based on ranks, not actual values.
        
        Parameters
        ----------
        x, y : array-like
            Input arrays
        compute_ci : bool
            Whether to compute 95% confidence interval
            
        Returns
        -------
        CorrelationResult
            Contains coefficient, p-value, CI, and interpretation
        """
        rho, p = stats.spearmanr(x, y)
        
        ci = None
        if compute_ci and len(x) > 3:
            ci = self._correlation_ci(rho, len(x))
        
        interpretation = self._interpret_correlation(rho, p, "Spearman")
        
        return CorrelationResult(
            method="Spearman",
            coefficient=rho,
            p_value=p,
            confidence_interval=ci,
            interpretation=interpretation
        )
    
    def kendall_correlation(
        self, 
        x: np.ndarray, 
        y: np.ndarray
    ) -> CorrelationResult:
        """
        Compute Kendall's tau correlation coefficient.
        
        Measures ordinal association between variables.
        Most robust to outliers among the three methods.
        Based on concordant and discordant pairs.
        
        Parameters
        ----------
        x, y : array-like
            Input arrays
            
        Returns
        -------
        CorrelationResult
            Contains coefficient, p-value, and interpretation
        """
        tau, p = stats.kendalltau(x, y)
        
        interpretation = self._interpret_correlation(tau, p, "Kendall")
        
        return CorrelationResult(
            method="Kendall",
            coefficient=tau,
            p_value=p,
            confidence_interval=None,  # CI for Kendall is complex
            interpretation=interpretation
        )
    
    def compare_correlations(
        self, 
        x: np.ndarray, 
        y: np.ndarray
    ) -> Dict[str, CorrelationResult]:
        """
        Compute all three correlation coefficients for comparison.
        
        Useful for detecting outliers and non-linear relationships:
        - If Pearson << Spearman/Kendall: outliers present
        - If Spearman/Kendall >> Pearson: monotonic but non-linear relationship
        
        Parameters
        ----------
        x, y : array-like
            Input arrays
            
        Returns
        -------
        dict
            Dictionary with 'pearson', 'spearman', 'kendall' keys
        """
        return {
            "pearson": self.pearson_correlation(x, y),
            "spearman": self.spearman_correlation(x, y),
            "kendall": self.kendall_correlation(x, y)
        }
    
    def _correlation_ci(
        self, 
        r: float, 
        n: int, 
        confidence: float = 0.95
    ) -> Tuple[float, float]:
        """Compute confidence interval using Fisher z-transformation."""
        if abs(r) >= 1:
            return (r, r)
        
        z = np.arctanh(r)  # Fisher transformation
        se = 1 / np.sqrt(n - 3)
        z_crit = stats.norm.ppf((1 + confidence) / 2)
        
        z_low = z - z_crit * se
        z_high = z + z_crit * se
        
        # Back-transform
        r_low = np.tanh(z_low)
        r_high = np.tanh(z_high)
        
        return (r_low, r_high)
    
    def _interpret_correlation(
        self, 
        r: float, 
        p: float, 
        method: str
    ) -> str:
        """Generate human-readable interpretation of correlation."""
        # Strength interpretation
        abs_r = abs(r)
        if abs_r < 0.1:
            strength = "negligible"
        elif abs_r < 0.3:
            strength = "weak"
        elif abs_r < 0.5:
            strength = "moderate"
        elif abs_r < 0.7:
            strength = "strong"
        else:
            strength = "very strong"
        
        direction = "positive" if r > 0 else "negative"
        
        significance = "significant" if p < self.alpha else "not significant"
        
        return f"{strength.capitalize()} {direction} correlation, {significance} (α={self.alpha})"
    
    # ==================== Hypothesis Tests ====================
    
    def t_test_independent(
        self, 
        group1: np.ndarray, 
        group2: np.ndarray,
        equal_var: bool = True
    ) -> TestResult:
        """
        Independent samples t-test.
        
        Tests if two independent groups have different means.
        """
        if equal_var:
            stat, p = stats.ttest_ind(group1, group2)
            test_name = "Independent t-test (equal variance)"
        else:
            stat, p = stats.ttest_ind(group1, group2, equal_var=False)
            test_name = "Welch's t-test (unequal variance)"
        
        interpretation = self._interpret_hypothesis_test(p, "means are equal")
        
        return TestResult(
            test_name=test_name,
            statistic=stat,
            p_value=p,
            interpretation=interpretation,
            additional_info={
                "mean1": np.mean(group1),
                "mean2": np.mean(group2),
                "std1": np.std(group1, ddof=1),
                "std2": np.std(group2, ddof=1),
                "effect_size_cohens_d": self._cohens_d(group1, group2)
            }
        )
    
    def t_test_paired(
        self, 
        before: np.ndarray, 
        after: np.ndarray
    ) -> TestResult:
        """
        Paired samples t-test.
        
        Tests if there's a significant difference between paired observations.
        """
        stat, p = stats.ttest_rel(before, after)
        
        interpretation = self._interpret_hypothesis_test(p, "no difference between pairs")
        
        diff = after - before
        return TestResult(
            test_name="Paired t-test",
            statistic=stat,
            p_value=p,
            interpretation=interpretation,
            additional_info={
                "mean_difference": np.mean(diff),
                "std_difference": np.std(diff, ddof=1)
            }
        )
    
    def one_sample_t_test(
        self, 
        data: np.ndarray, 
        population_mean: float = 0
    ) -> TestResult:
        """
        One-sample t-test.
        
        Tests if sample mean differs from a known population mean.
        """
        stat, p = stats.ttest_1samp(data, population_mean)
        
        interpretation = self._interpret_hypothesis_test(
            p, f"mean equals {population_mean}"
        )
        
        return TestResult(
            test_name="One-sample t-test",
            statistic=stat,
            p_value=p,
            interpretation=interpretation,
            additional_info={
                "sample_mean": np.mean(data),
                "sample_std": np.std(data, ddof=1),
                "population_mean": population_mean
            }
        )
    
    def anova_oneway(self, *groups: np.ndarray) -> TestResult:
        """
        One-way ANOVA.
        
        Tests if there are significant differences between group means.
        """
        stat, p = stats.f_oneway(*groups)
        
        interpretation = self._interpret_hypothesis_test(p, "all group means are equal")
        
        return TestResult(
            test_name="One-way ANOVA",
            statistic=stat,
            p_value=p,
            interpretation=interpretation,
            additional_info={
                "n_groups": len(groups),
                "group_means": [np.mean(g) for g in groups],
                "group_sizes": [len(g) for g in groups]
            }
        )
    
    def chi_square_independence(
        self, 
        contingency_table: np.ndarray
    ) -> TestResult:
        """
        Chi-square test of independence.
        
        Tests if two categorical variables are independent.
        """
        chi2, p, dof, expected = stats.chi2_contingency(contingency_table)
        
        interpretation = self._interpret_hypothesis_test(p, "variables are independent")
        
        return TestResult(
            test_name="Chi-square test of independence",
            statistic=chi2,
            p_value=p,
            interpretation=interpretation,
            additional_info={
                "degrees_of_freedom": dof,
                "expected_frequencies": expected
            }
        )
    
    def chi_square_goodness_of_fit(
        self, 
        observed: np.ndarray,
        expected: Optional[np.ndarray] = None
    ) -> TestResult:
        """
        Chi-square goodness of fit test.
        
        Tests if observed frequencies match expected frequencies.
        """
        if expected is None:
            expected = np.full_like(observed, np.mean(observed), dtype=float)
        
        stat, p = stats.chisquare(observed, expected)
        
        interpretation = self._interpret_hypothesis_test(
            p, "observed matches expected distribution"
        )
        
        return TestResult(
            test_name="Chi-square goodness of fit",
            statistic=stat,
            p_value=p,
            interpretation=interpretation,
            additional_info={
                "observed": observed.tolist(),
                "expected": expected.tolist()
            }
        )
    
    # ==================== Normality Tests ====================
    
    def shapiro_wilk(self, data: np.ndarray) -> TestResult:
        """
        Shapiro-Wilk test for normality.
        
        Best for small to medium samples (n < 5000).
        """
        if len(data) > 5000:
            warnings.warn("Shapiro-Wilk may be unreliable for n > 5000")
        
        stat, p = stats.shapiro(data)
        
        interpretation = self._interpret_hypothesis_test(p, "data is normally distributed")
        
        return TestResult(
            test_name="Shapiro-Wilk normality test",
            statistic=stat,
            p_value=p,
            interpretation=interpretation,
            additional_info={
                "skewness": stats.skew(data),
                "kurtosis": stats.kurtosis(data)
            }
        )
    
    def kolmogorov_smirnov(
        self, 
        data: np.ndarray,
        distribution: str = "norm"
    ) -> TestResult:
        """
        Kolmogorov-Smirnov test.
        
        Tests if data follows a specified distribution.
        """
        # Standardize data for comparison with standard normal
        if distribution == "norm":
            standardized = (data - np.mean(data)) / np.std(data, ddof=1)
            stat, p = stats.kstest(standardized, distribution)
        else:
            stat, p = stats.kstest(data, distribution)
        
        interpretation = self._interpret_hypothesis_test(
            p, f"data follows {distribution} distribution"
        )
        
        return TestResult(
            test_name=f"Kolmogorov-Smirnov test ({distribution})",
            statistic=stat,
            p_value=p,
            interpretation=interpretation,
            additional_info={"distribution": distribution}
        )
    
    def anderson_darling(self, data: np.ndarray) -> TestResult:
        """
        Anderson-Darling test for normality.
        
        More sensitive to tails than Kolmogorov-Smirnov.
        """
        result = stats.anderson(data, dist='norm')
        
        # Use 5% significance level
        critical_value = result.critical_values[2]  # 5% level
        is_normal = result.statistic < critical_value
        
        interpretation = (
            f"Data {'appears' if is_normal else 'does not appear'} to be normally distributed "
            f"(statistic={result.statistic:.4f}, critical value at 5%={critical_value:.4f})"
        )
        
        return TestResult(
            test_name="Anderson-Darling normality test",
            statistic=result.statistic,
            p_value=np.nan,  # Anderson-Darling doesn't give p-value directly
            interpretation=interpretation,
            additional_info={
                "critical_values": dict(zip(
                    ["15%", "10%", "5%", "2.5%", "1%"],
                    result.critical_values
                ))
            }
        )
    
    # ==================== Non-parametric Tests ====================
    
    def mann_whitney_u(
        self, 
        group1: np.ndarray, 
        group2: np.ndarray
    ) -> TestResult:
        """
        Mann-Whitney U test (Wilcoxon rank-sum test).
        
        Non-parametric alternative to independent t-test.
        Tests if distributions of two groups differ.
        """
        stat, p = stats.mannwhitneyu(group1, group2, alternative='two-sided')
        
        interpretation = self._interpret_hypothesis_test(
            p, "distributions are identical"
        )
        
        return TestResult(
            test_name="Mann-Whitney U test",
            statistic=stat,
            p_value=p,
            interpretation=interpretation,
            additional_info={
                "median1": np.median(group1),
                "median2": np.median(group2)
            }
        )
    
    def wilcoxon_signed_rank(
        self, 
        x: np.ndarray, 
        y: Optional[np.ndarray] = None
    ) -> TestResult:
        """
        Wilcoxon signed-rank test.
        
        Non-parametric alternative to paired t-test.
        """
        stat, p = stats.wilcoxon(x, y)
        
        interpretation = self._interpret_hypothesis_test(
            p, "median difference is zero"
        )
        
        return TestResult(
            test_name="Wilcoxon signed-rank test",
            statistic=stat,
            p_value=p,
            interpretation=interpretation,
            additional_info={}
        )
    
    def kruskal_wallis(self, *groups: np.ndarray) -> TestResult:
        """
        Kruskal-Wallis H test.
        
        Non-parametric alternative to one-way ANOVA.
        """
        stat, p = stats.kruskal(*groups)
        
        interpretation = self._interpret_hypothesis_test(
            p, "all group distributions are identical"
        )
        
        return TestResult(
            test_name="Kruskal-Wallis H test",
            statistic=stat,
            p_value=p,
            interpretation=interpretation,
            additional_info={
                "n_groups": len(groups),
                "group_medians": [np.median(g) for g in groups]
            }
        )
    
    # ==================== Variance Tests ====================
    
    def levene_test(self, *groups: np.ndarray) -> TestResult:
        """
        Levene's test for equality of variances.
        
        Tests homoscedasticity assumption.
        """
        stat, p = stats.levene(*groups)
        
        interpretation = self._interpret_hypothesis_test(
            p, "variances are equal"
        )
        
        return TestResult(
            test_name="Levene's test",
            statistic=stat,
            p_value=p,
            interpretation=interpretation,
            additional_info={
                "group_variances": [np.var(g, ddof=1) for g in groups]
            }
        )
    
    def bartlett_test(self, *groups: np.ndarray) -> TestResult:
        """
        Bartlett's test for equality of variances.
        
        More sensitive than Levene but assumes normality.
        """
        stat, p = stats.bartlett(*groups)
        
        interpretation = self._interpret_hypothesis_test(
            p, "variances are equal"
        )
        
        return TestResult(
            test_name="Bartlett's test",
            statistic=stat,
            p_value=p,
            interpretation=interpretation,
            additional_info={
                "group_variances": [np.var(g, ddof=1) for g in groups]
            }
        )
    
    # ==================== Helper Methods ====================
    
    def _interpret_hypothesis_test(self, p: float, null_hypothesis: str) -> str:
        """Generate interpretation for hypothesis test."""
        if p < self.alpha:
            return f"Reject H₀ ({null_hypothesis}) at α={self.alpha}"
        else:
            return f"Fail to reject H₀ ({null_hypothesis}) at α={self.alpha}"
    
    def _cohens_d(self, group1: np.ndarray, group2: np.ndarray) -> float:
        """Calculate Cohen's d effect size."""
        n1, n2 = len(group1), len(group2)
        var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
        
        # Pooled standard deviation
        pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
        
        return (np.mean(group1) - np.mean(group2)) / pooled_std
