"""
Distribution generators for statistical experiments.

Provides easy-to-use functions for generating various probability distributions
and creating synthetic datasets with controlled properties (noise, outliers, etc.)
"""

import numpy as np
from typing import Tuple, Optional, Literal
from dataclasses import dataclass


@dataclass
class GeneratedData:
    """Container for generated data with metadata."""
    x: np.ndarray
    y: np.ndarray
    outlier_mask: np.ndarray
    description: str
    params: dict


class DistributionGenerator:
    """
    Generate various probability distributions and synthetic datasets.
    
    Examples
    --------
    >>> gen = DistributionGenerator(seed=42)
    >>> data = gen.linear_with_outliers(n=100, outlier_fraction=0.05)
    >>> print(f"Generated {len(data.x)} points with {data.outlier_mask.sum()} outliers")
    """
    
    def __init__(self, seed: Optional[int] = None):
        """Initialize generator with optional random seed for reproducibility."""
        self.rng = np.random.default_rng(seed)
        self.seed = seed
    
    def reset_seed(self, seed: Optional[int] = None):
        """Reset the random number generator with a new seed."""
        self.seed = seed
        self.rng = np.random.default_rng(seed)
    
    # ==================== Basic Distributions ====================
    
    def normal(self, n: int = 1000, mean: float = 0, std: float = 1) -> np.ndarray:
        """Generate samples from normal (Gaussian) distribution."""
        return self.rng.normal(mean, std, n)
    
    def uniform(self, n: int = 1000, low: float = 0, high: float = 1) -> np.ndarray:
        """Generate samples from uniform distribution."""
        return self.rng.uniform(low, high, n)
    
    def exponential(self, n: int = 1000, scale: float = 1.0) -> np.ndarray:
        """Generate samples from exponential distribution."""
        return self.rng.exponential(scale, n)
    
    def poisson(self, n: int = 1000, lam: float = 5.0) -> np.ndarray:
        """Generate samples from Poisson distribution."""
        return self.rng.poisson(lam, n)
    
    def binomial(self, n: int = 1000, trials: int = 10, p: float = 0.5) -> np.ndarray:
        """Generate samples from binomial distribution."""
        return self.rng.binomial(trials, p, n)
    
    def beta(self, n: int = 1000, a: float = 2, b: float = 5) -> np.ndarray:
        """Generate samples from beta distribution."""
        return self.rng.beta(a, b, n)
    
    def gamma(self, n: int = 1000, shape: float = 2, scale: float = 1) -> np.ndarray:
        """Generate samples from gamma distribution."""
        return self.rng.gamma(shape, scale, n)
    
    def chi_square(self, n: int = 1000, df: int = 2) -> np.ndarray:
        """Generate samples from chi-square distribution."""
        return self.rng.chisquare(df, n)
    
    def student_t(self, n: int = 1000, df: int = 5) -> np.ndarray:
        """Generate samples from Student's t distribution."""
        return self.rng.standard_t(df, n)
    
    def f_distribution(self, n: int = 1000, dfnum: int = 5, dfden: int = 10) -> np.ndarray:
        """Generate samples from F distribution."""
        return self.rng.f(dfnum, dfden, n)
    
    def lognormal(self, n: int = 1000, mean: float = 0, sigma: float = 1) -> np.ndarray:
        """Generate samples from log-normal distribution."""
        return self.rng.lognormal(mean, sigma, n)
    
    def weibull(self, n: int = 1000, a: float = 1.5) -> np.ndarray:
        """Generate samples from Weibull distribution."""
        return self.rng.weibull(a, n)
    
    def pareto(self, n: int = 1000, a: float = 3) -> np.ndarray:
        """Generate samples from Pareto distribution."""
        return self.rng.pareto(a, n)
    
    def cauchy(self, n: int = 1000, loc: float = 0, scale: float = 1) -> np.ndarray:
        """Generate samples from Cauchy distribution (heavy tails)."""
        return loc + scale * self.rng.standard_cauchy(n)
    
    def laplace(self, n: int = 1000, loc: float = 0, scale: float = 1) -> np.ndarray:
        """Generate samples from Laplace distribution."""
        return self.rng.laplace(loc, scale, n)
    
    # ==================== Multivariate Distributions ====================
    
    def multivariate_normal(
        self, 
        n: int = 1000, 
        mean: Optional[np.ndarray] = None,
        cov: Optional[np.ndarray] = None,
        dim: int = 2
    ) -> np.ndarray:
        """Generate samples from multivariate normal distribution."""
        if mean is None:
            mean = np.zeros(dim)
        if cov is None:
            cov = np.eye(dim)
        return self.rng.multivariate_normal(mean, cov, n)
    
    # ==================== Synthetic Datasets ====================
    
    def linear_with_noise(
        self,
        n: int = 100,
        slope: float = 1.0,
        intercept: float = 0.0,
        noise_std: float = 0.5,
        x_range: Tuple[float, float] = (-5, 5)
    ) -> GeneratedData:
        """
        Generate y = slope * x + intercept + noise.
        
        Parameters
        ----------
        n : int
            Number of samples
        slope : float
            Slope of the linear relationship
        intercept : float
            Y-intercept
        noise_std : float
            Standard deviation of Gaussian noise
        x_range : tuple
            Range for x values (min, max)
            
        Returns
        -------
        GeneratedData
            Container with x, y arrays and metadata
        """
        x = self.rng.uniform(x_range[0], x_range[1], n)
        noise = self.rng.normal(0, noise_std, n)
        y = slope * x + intercept + noise
        
        return GeneratedData(
            x=x,
            y=y,
            outlier_mask=np.zeros(n, dtype=bool),
            description=f"Linear: y = {slope}x + {intercept} + N(0, {noise_std}²)",
            params={"slope": slope, "intercept": intercept, "noise_std": noise_std}
        )
    
    def linear_with_outliers(
        self,
        n: int = 100,
        slope: float = 1.0,
        intercept: float = 0.0,
        noise_std: float = 0.5,
        outlier_fraction: float = 0.05,
        outlier_strength: float = 50.0,
        outlier_noise_std: Optional[float] = None,
        x_range: Tuple[float, float] = (-5, 5)
    ) -> GeneratedData:
        """
        Generate linear data with a fraction of outliers.
        
        This is perfect for comparing robust vs non-robust correlation methods.
        
        Parameters
        ----------
        n : int
            Total number of samples
        slope : float
            Slope of the main linear relationship
        intercept : float
            Y-intercept of main line
        noise_std : float
            Standard deviation of noise for main data
        outlier_fraction : float
            Fraction of points that are outliers (0 to 1)
        outlier_strength : float
            Strength of outliers from 1 to 100. Controls how far outliers deviate:
            - 1: Outliers are close to main distribution (slope slightly different)
            - 50: Outliers on perpendicular line (y = -x)
            - 100: Outliers are extreme (far from main distribution)
        outlier_noise_std : float, optional
            Noise for outliers (defaults to same as main noise)
        x_range : tuple
            Range for x values
            
        Returns
        -------
        GeneratedData
            Container with x, y arrays, outlier mask, and metadata
        """
        if outlier_noise_std is None:
            outlier_noise_std = noise_std
        
        # Clamp outlier_strength to valid range
        outlier_strength = max(1, min(100, outlier_strength))
        
        # Calculate outlier slope based on strength
        # strength 1 -> slope close to main slope
        # strength 50 -> slope = -main_slope (perpendicular-ish)
        # strength 100 -> slope = -2 * main_slope + additional vertical offset
        t = (outlier_strength - 1) / 99  # normalize to 0-1
        
        if t <= 0.5:
            # From main slope to negative slope
            outlier_slope = slope * (1 - 4 * t)  # goes from slope to -slope
        else:
            # From negative slope to more extreme
            outlier_slope = -slope * (1 + 2 * (t - 0.5))
        
        # Add vertical offset for higher strengths
        outlier_intercept = intercept + t * 3 * noise_std * np.sign(slope) if slope != 0 else t * 3 * noise_std
            
        n_outliers = int(n * outlier_fraction)
        n_normal = n - n_outliers
        
        # Generate x values for all points
        x = self.rng.uniform(x_range[0], x_range[1], n)
        
        # Create outlier mask
        outlier_mask = np.zeros(n, dtype=bool)
        if n_outliers > 0:
            outlier_indices = self.rng.choice(n, n_outliers, replace=False)
            outlier_mask[outlier_indices] = True
        
        # Generate y values
        y = np.zeros(n)
        
        # Normal points: y = slope * x + intercept + noise
        normal_noise = self.rng.normal(0, noise_std, n)
        y[~outlier_mask] = slope * x[~outlier_mask] + intercept + normal_noise[~outlier_mask]
        
        # Outlier points: y = outlier_slope * x + outlier_intercept + noise
        outlier_noise = self.rng.normal(0, outlier_noise_std, n)
        y[outlier_mask] = outlier_slope * x[outlier_mask] + outlier_intercept + outlier_noise[outlier_mask]
        
        return GeneratedData(
            x=x,
            y=y,
            outlier_mask=outlier_mask,
            description=(
                f"Linear with outliers: {100*(1-outlier_fraction):.0f}% on y={slope}x+{intercept}, "
                f"{100*outlier_fraction:.0f}% outliers (strength={outlier_strength:.0f})"
            ),
            params={
                "slope": slope,
                "intercept": intercept,
                "noise_std": noise_std,
                "outlier_fraction": outlier_fraction,
                "outlier_strength": outlier_strength,
                "outlier_slope": outlier_slope,
                "outlier_intercept": outlier_intercept,
                "n_outliers": n_outliers
            }
        )
    
    def quadratic_with_noise(
        self,
        n: int = 100,
        a: float = 1.0,
        b: float = 0.0,
        c: float = 0.0,
        noise_std: float = 0.5,
        x_range: Tuple[float, float] = (-3, 3)
    ) -> GeneratedData:
        """Generate y = a*x² + b*x + c + noise."""
        x = self.rng.uniform(x_range[0], x_range[1], n)
        noise = self.rng.normal(0, noise_std, n)
        y = a * x**2 + b * x + c + noise
        
        return GeneratedData(
            x=x,
            y=y,
            outlier_mask=np.zeros(n, dtype=bool),
            description=f"Quadratic: y = {a}x² + {b}x + {c} + noise",
            params={"a": a, "b": b, "c": c, "noise_std": noise_std}
        )
    
    def sinusoidal_with_noise(
        self,
        n: int = 100,
        amplitude: float = 1.0,
        frequency: float = 1.0,
        phase: float = 0.0,
        noise_std: float = 0.2,
        x_range: Tuple[float, float] = (0, 2 * np.pi)
    ) -> GeneratedData:
        """Generate y = amplitude * sin(frequency * x + phase) + noise."""
        x = self.rng.uniform(x_range[0], x_range[1], n)
        noise = self.rng.normal(0, noise_std, n)
        y = amplitude * np.sin(frequency * x + phase) + noise
        
        return GeneratedData(
            x=x,
            y=y,
            outlier_mask=np.zeros(n, dtype=bool),
            description=f"Sinusoidal: y = {amplitude}·sin({frequency}x + {phase}) + noise",
            params={"amplitude": amplitude, "frequency": frequency, "phase": phase}
        )
    
    def heteroscedastic(
        self,
        n: int = 100,
        slope: float = 1.0,
        intercept: float = 0.0,
        noise_scale: float = 0.1,
        x_range: Tuple[float, float] = (1, 10)
    ) -> GeneratedData:
        """
        Generate data with heteroscedasticity (variance increases with x).
        
        y = slope * x + intercept + noise, where noise ~ N(0, (noise_scale * x)²)
        """
        x = self.rng.uniform(x_range[0], x_range[1], n)
        noise = self.rng.normal(0, 1, n) * noise_scale * x
        y = slope * x + intercept + noise
        
        return GeneratedData(
            x=x,
            y=y,
            outlier_mask=np.zeros(n, dtype=bool),
            description=f"Heteroscedastic: y = {slope}x + {intercept}, σ = {noise_scale}·x",
            params={"slope": slope, "intercept": intercept, "noise_scale": noise_scale}
        )
    
    def mixture_of_clusters(
        self,
        n: int = 300,
        n_clusters: int = 3,
        cluster_std: float = 0.5,
        x_range: Tuple[float, float] = (-5, 5),
        y_range: Tuple[float, float] = (-5, 5)
    ) -> GeneratedData:
        """Generate data from a mixture of Gaussian clusters."""
        # Generate cluster centers
        centers_x = self.rng.uniform(x_range[0], x_range[1], n_clusters)
        centers_y = self.rng.uniform(y_range[0], y_range[1], n_clusters)
        
        # Assign points to clusters
        cluster_assignments = self.rng.integers(0, n_clusters, n)
        
        x = np.zeros(n)
        y = np.zeros(n)
        
        for i in range(n):
            cluster = cluster_assignments[i]
            x[i] = self.rng.normal(centers_x[cluster], cluster_std)
            y[i] = self.rng.normal(centers_y[cluster], cluster_std)
        
        return GeneratedData(
            x=x,
            y=y,
            outlier_mask=np.zeros(n, dtype=bool),
            description=f"Mixture of {n_clusters} Gaussian clusters",
            params={"n_clusters": n_clusters, "cluster_std": cluster_std}
        )
    
    def anscombe_quartet(self, set_number: Literal[1, 2, 3, 4] = 1) -> GeneratedData:
        """
        Return one of Anscombe's quartet datasets.
        
        These four datasets have nearly identical statistical properties
        but very different distributions - a classic demonstration of
        why visualization matters.
        """
        datasets = {
            1: {
                "x": np.array([10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]),
                "y": np.array([8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68])
            },
            2: {
                "x": np.array([10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]),
                "y": np.array([9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74])
            },
            3: {
                "x": np.array([10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]),
                "y": np.array([7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73])
            },
            4: {
                "x": np.array([8, 8, 8, 8, 8, 8, 8, 19, 8, 8, 8]),
                "y": np.array([6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89])
            }
        }
        
        data = datasets[set_number]
        return GeneratedData(
            x=data["x"],
            y=data["y"],
            outlier_mask=np.zeros(len(data["x"]), dtype=bool),
            description=f"Anscombe's Quartet - Set {set_number}",
            params={"set_number": set_number}
        )
