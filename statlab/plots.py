"""
Interactive plotting module using Plotly.

Provides beautiful, interactive visualizations for statistical analysis
including scatter plots, distributions, correlation comparisons, and more.
"""

import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Optional, List, Dict, Any, Tuple
from scipy import stats

from .distributions import GeneratedData
from .tests import CorrelationResult


# Color palette - vibrant and distinctive
COLORS = {
    "primary": "#FF6B6B",      # Coral red
    "secondary": "#4ECDC4",    # Teal
    "accent": "#FFE66D",       # Yellow
    "dark": "#2C3E50",         # Dark blue-gray
    "light": "#F7F9FC",        # Off-white
    "purple": "#9B59B6",       # Purple
    "blue": "#3498DB",         # Blue
    "green": "#2ECC71",        # Green
    "orange": "#E67E22",       # Orange
    "pink": "#E91E63",         # Pink
    "outlier": "#E74C3C",      # Red for outliers
    "normal": "#3498DB",       # Blue for normal points
}

# Plot theme
THEME = {
    "font_family": "JetBrains Mono, Fira Code, monospace",
    "title_font_size": 20,
    "axis_font_size": 12,
    "bg_color": "#1a1a2e",
    "paper_color": "#16213e",
    "grid_color": "#2a2a4a",
    "text_color": "#eaeaea",
}


class InteractivePlots:
    """
    Create beautiful interactive statistical visualizations.
    
    Examples
    --------
    >>> from statlab import DistributionGenerator, StatisticalTests, InteractivePlots
    >>> gen = DistributionGenerator(seed=42)
    >>> data = gen.linear_with_outliers(n=100, outlier_fraction=0.05)
    >>> plots = InteractivePlots()
    >>> fig = plots.scatter_with_regression(data)
    >>> fig.show()
    """
    
    def __init__(self, theme: str = "dark"):
        """
        Initialize plotter with theme.
        
        Parameters
        ----------
        theme : str
            'dark' or 'light' theme
        """
        self.theme = theme
        self._setup_theme()
    
    def _setup_theme(self):
        """Configure theme colors."""
        if self.theme == "dark":
            self.bg_color = "#1a1a2e"
            self.paper_color = "#16213e"
            self.grid_color = "#2a2a4a"
            self.text_color = "#eaeaea"
        else:
            self.bg_color = "#ffffff"
            self.paper_color = "#f8f9fa"
            self.grid_color = "#dee2e6"
            self.text_color = "#212529"
    
    def _apply_theme(self, fig: go.Figure) -> go.Figure:
        """Apply consistent theme to figure."""
        fig.update_layout(
            font=dict(
                family=THEME["font_family"],
                color=self.text_color
            ),
            paper_bgcolor=self.paper_color,
            plot_bgcolor=self.bg_color,
            title_font_size=THEME["title_font_size"],
            hoverlabel=dict(
                bgcolor=self.paper_color,
                font_size=12,
                font_family=THEME["font_family"]
            ),
            margin=dict(l=60, r=40, t=80, b=60)
        )
        
        fig.update_xaxes(
            gridcolor=self.grid_color,
            zerolinecolor=self.grid_color,
            tickfont=dict(size=THEME["axis_font_size"])
        )
        fig.update_yaxes(
            gridcolor=self.grid_color,
            zerolinecolor=self.grid_color,
            tickfont=dict(size=THEME["axis_font_size"])
        )
        
        return fig
    
    def scatter_with_outliers(
        self,
        data: GeneratedData,
        title: Optional[str] = None,
        show_regression: bool = True,
        show_true_lines: bool = True
    ) -> go.Figure:
        """
        Create scatter plot highlighting outliers.
        
        Parameters
        ----------
        data : GeneratedData
            Data from distribution generator
        title : str, optional
            Plot title
        show_regression : bool
            Show fitted regression line
        show_true_lines : bool
            Show true underlying lines (if known from params)
        """
        fig = go.Figure()
        
        # Normal points
        normal_mask = ~data.outlier_mask
        fig.add_trace(go.Scatter(
            x=data.x[normal_mask],
            y=data.y[normal_mask],
            mode='markers',
            name='Normal points',
            marker=dict(
                color=COLORS["normal"],
                size=10,
                opacity=0.7,
                line=dict(width=1, color='white')
            ),
            hovertemplate='x: %{x:.3f}<br>y: %{y:.3f}<extra>Normal</extra>'
        ))
        
        # Outliers
        if data.outlier_mask.any():
            fig.add_trace(go.Scatter(
                x=data.x[data.outlier_mask],
                y=data.y[data.outlier_mask],
                mode='markers',
                name='Outliers',
                marker=dict(
                    color=COLORS["outlier"],
                    size=12,
                    opacity=0.9,
                    symbol='x',
                    line=dict(width=2, color='white')
                ),
                hovertemplate='x: %{x:.3f}<br>y: %{y:.3f}<extra>Outlier</extra>'
            ))
        
        # True lines from parameters
        if show_true_lines and 'slope' in data.params:
            x_range = np.array([data.x.min(), data.x.max()])
            
            # Main line
            y_main = data.params['slope'] * x_range + data.params.get('intercept', 0)
            fig.add_trace(go.Scatter(
                x=x_range,
                y=y_main,
                mode='lines',
                name=f"True line (y={data.params['slope']}x)",
                line=dict(color=COLORS["secondary"], width=2, dash='dash'),
                hoverinfo='skip'
            ))
            
            # Outlier line if present
            if 'outlier_slope' in data.params:
                y_outlier = data.params['outlier_slope'] * x_range + data.params.get('outlier_intercept', 0)
                fig.add_trace(go.Scatter(
                    x=x_range,
                    y=y_outlier,
                    mode='lines',
                    name=f"Outlier line (y={data.params['outlier_slope']}x)",
                    line=dict(color=COLORS["outlier"], width=2, dash='dash'),
                    hoverinfo='skip'
                ))
        
        # Fitted regression line
        if show_regression:
            slope, intercept, _, _, _ = stats.linregress(data.x, data.y)
            x_range = np.array([data.x.min(), data.x.max()])
            y_fit = slope * x_range + intercept
            
            fig.add_trace(go.Scatter(
                x=x_range,
                y=y_fit,
                mode='lines',
                name=f'Fitted (y={slope:.2f}x+{intercept:.2f})',
                line=dict(color=COLORS["accent"], width=3),
                hoverinfo='skip'
            ))
        
        title = title or data.description
        fig.update_layout(
            title=dict(text=title, x=0.5),
            xaxis_title="X",
            yaxis_title="Y",
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01,
                bgcolor="rgba(0,0,0,0.5)"
            ),
            hovermode='closest'
        )
        
        return self._apply_theme(fig)
    
    def correlation_comparison(
        self,
        data: GeneratedData,
        correlations: Dict[str, CorrelationResult],
        title: Optional[str] = None
    ) -> go.Figure:
        """
        Create comprehensive correlation comparison visualization.
        
        Shows scatter plot alongside bar chart of correlation coefficients.
        
        Parameters
        ----------
        data : GeneratedData
            Data from distribution generator
        correlations : dict
            Dictionary of CorrelationResult objects
        title : str, optional
            Overall title
        """
        fig = make_subplots(
            rows=1, cols=2,
            column_widths=[0.6, 0.4],
            subplot_titles=("Scatter Plot", "Correlation Coefficients"),
            horizontal_spacing=0.12
        )
        
        # Scatter plot
        normal_mask = ~data.outlier_mask
        
        fig.add_trace(go.Scatter(
            x=data.x[normal_mask],
            y=data.y[normal_mask],
            mode='markers',
            name='Normal',
            marker=dict(color=COLORS["normal"], size=8, opacity=0.7),
            hovertemplate='x: %{x:.3f}<br>y: %{y:.3f}<extra></extra>'
        ), row=1, col=1)
        
        if data.outlier_mask.any():
            fig.add_trace(go.Scatter(
                x=data.x[data.outlier_mask],
                y=data.y[data.outlier_mask],
                mode='markers',
                name='Outliers',
                marker=dict(color=COLORS["outlier"], size=10, symbol='x'),
                hovertemplate='x: %{x:.3f}<br>y: %{y:.3f}<extra>Outlier</extra>'
            ), row=1, col=1)
        
        # Correlation bar chart
        methods = list(correlations.keys())
        coefficients = [correlations[m].coefficient for m in methods]
        colors = [COLORS["primary"], COLORS["secondary"], COLORS["purple"]]
        
        fig.add_trace(go.Bar(
            x=[m.capitalize() for m in methods],
            y=coefficients,
            marker_color=colors[:len(methods)],
            name='Correlation',
            showlegend=False,
            hovertemplate='%{x}: %{y:.4f}<extra></extra>'
        ), row=1, col=2)
        
        # Add coefficient value and p-value annotations (stacked vertically)
        for i, method in enumerate(methods):
            coef = coefficients[i]
            p_val = correlations[method].p_value
            p_text = f'p={p_val:.2e}' if p_val < 0.001 else f'p={p_val:.3f}'
            
            # Coefficient value - above the bar
            fig.add_annotation(
                x=method.capitalize(),
                y=coef + 0.15 * np.sign(coef) if coef != 0 else 0.15,
                text=f'<b>{coef:.4f}</b>',
                showarrow=False,
                font=dict(size=14, color=self.text_color),
                xref='x2', yref='y2'
            )
            
            # P-value - below the coefficient value
            fig.add_annotation(
                x=method.capitalize(),
                y=coef + 0.06 * np.sign(coef) if coef != 0 else 0.06,
                text=p_text,
                showarrow=False,
                font=dict(size=10, color='#888888'),
                xref='x2', yref='y2'
            )
        
        fig.update_yaxes(range=[-1.1, 1.1], row=1, col=2)
        fig.update_xaxes(title_text="X", row=1, col=1)
        fig.update_yaxes(title_text="Y", row=1, col=1)
        fig.update_yaxes(title_text="Coefficient", row=1, col=2)
        
        title = title or f"Correlation Comparison: {data.description}"
        fig.update_layout(
            title=dict(text=title, x=0.5),
            showlegend=True,
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01
            ),
            height=500
        )
        
        return self._apply_theme(fig)
    
    def distribution_histogram(
        self,
        data: np.ndarray,
        title: str = "Distribution",
        bins: int = 30,
        show_kde: bool = True,
        show_normal_fit: bool = True
    ) -> go.Figure:
        """
        Create histogram with optional KDE and normal fit overlay.
        
        Parameters
        ----------
        data : array-like
            Data to plot
        title : str
            Plot title
        bins : int
            Number of histogram bins
        show_kde : bool
            Show kernel density estimate
        show_normal_fit : bool
            Show fitted normal distribution
        """
        fig = go.Figure()
        
        # Histogram
        fig.add_trace(go.Histogram(
            x=data,
            nbinsx=bins,
            name='Data',
            marker_color=COLORS["primary"],
            opacity=0.7,
            histnorm='probability density'
        ))
        
        x_range = np.linspace(data.min(), data.max(), 200)
        
        # KDE
        if show_kde:
            kde = stats.gaussian_kde(data)
            fig.add_trace(go.Scatter(
                x=x_range,
                y=kde(x_range),
                mode='lines',
                name='KDE',
                line=dict(color=COLORS["secondary"], width=3)
            ))
        
        # Normal fit
        if show_normal_fit:
            mu, std = stats.norm.fit(data)
            normal_pdf = stats.norm.pdf(x_range, mu, std)
            fig.add_trace(go.Scatter(
                x=x_range,
                y=normal_pdf,
                mode='lines',
                name=f'Normal fit (μ={mu:.2f}, σ={std:.2f})',
                line=dict(color=COLORS["accent"], width=2, dash='dash')
            ))
        
        fig.update_layout(
            title=dict(text=title, x=0.5),
            xaxis_title="Value",
            yaxis_title="Density",
            barmode='overlay',
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="right",
                x=0.99
            )
        )
        
        return self._apply_theme(fig)
    
    def qq_plot(
        self,
        data: np.ndarray,
        title: str = "Q-Q Plot (Normal)",
        distribution: str = "norm"
    ) -> go.Figure:
        """
        Create Q-Q plot to assess distribution fit.
        
        Parameters
        ----------
        data : array-like
            Data to assess
        title : str
            Plot title
        distribution : str
            Reference distribution ('norm', 'uniform', etc.)
        """
        # Calculate theoretical quantiles
        n = len(data)
        theoretical_quantiles = stats.norm.ppf(np.linspace(0.01, 0.99, n))
        sample_quantiles = np.sort(data)
        
        # Standardize sample quantiles
        sample_quantiles = (sample_quantiles - np.mean(data)) / np.std(data)
        
        fig = go.Figure()
        
        # Q-Q points
        fig.add_trace(go.Scatter(
            x=theoretical_quantiles,
            y=sample_quantiles,
            mode='markers',
            name='Data',
            marker=dict(
                color=COLORS["primary"],
                size=8,
                opacity=0.7
            )
        ))
        
        # Reference line
        min_val = min(theoretical_quantiles.min(), sample_quantiles.min())
        max_val = max(theoretical_quantiles.max(), sample_quantiles.max())
        fig.add_trace(go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode='lines',
            name='Reference',
            line=dict(color=COLORS["secondary"], width=2, dash='dash')
        ))
        
        fig.update_layout(
            title=dict(text=title, x=0.5),
            xaxis_title="Theoretical Quantiles",
            yaxis_title="Sample Quantiles",
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01
            )
        )
        
        return self._apply_theme(fig)
    
    def box_plot_comparison(
        self,
        groups: Dict[str, np.ndarray],
        title: str = "Group Comparison"
    ) -> go.Figure:
        """
        Create box plots for comparing multiple groups.
        
        Parameters
        ----------
        groups : dict
            Dictionary mapping group names to data arrays
        title : str
            Plot title
        """
        fig = go.Figure()
        
        colors = [COLORS["primary"], COLORS["secondary"], COLORS["purple"], 
                  COLORS["blue"], COLORS["green"], COLORS["orange"]]
        
        for i, (name, data) in enumerate(groups.items()):
            fig.add_trace(go.Box(
                y=data,
                name=name,
                marker_color=colors[i % len(colors)],
                boxpoints='outliers',
                jitter=0.3,
                pointpos=-1.8
            ))
        
        fig.update_layout(
            title=dict(text=title, x=0.5),
            yaxis_title="Value",
            showlegend=False
        )
        
        return self._apply_theme(fig)
    
    def correlation_heatmap(
        self,
        data: np.ndarray,
        labels: Optional[List[str]] = None,
        title: str = "Correlation Matrix"
    ) -> go.Figure:
        """
        Create correlation heatmap for multivariate data.
        
        Parameters
        ----------
        data : array-like
            2D array where columns are variables
        labels : list, optional
            Variable names
        title : str
            Plot title
        """
        corr_matrix = np.corrcoef(data.T)
        
        if labels is None:
            labels = [f"Var {i+1}" for i in range(data.shape[1])]
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix,
            x=labels,
            y=labels,
            colorscale='RdBu_r',
            zmid=0,
            text=np.round(corr_matrix, 3),
            texttemplate='%{text}',
            textfont=dict(size=12),
            hovertemplate='%{x} vs %{y}<br>r = %{z:.4f}<extra></extra>'
        ))
        
        fig.update_layout(
            title=dict(text=title, x=0.5),
            width=600,
            height=500
        )
        
        return self._apply_theme(fig)
    
    def regression_diagnostics(
        self,
        x: np.ndarray,
        y: np.ndarray,
        title: str = "Regression Diagnostics"
    ) -> go.Figure:
        """
        Create 4-panel regression diagnostic plot.
        
        Includes: Residuals vs Fitted, Q-Q plot, Scale-Location, Residuals vs Leverage
        """
        # Fit regression
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
        y_pred = slope * x + intercept
        residuals = y - y_pred
        standardized_residuals = (residuals - np.mean(residuals)) / np.std(residuals)
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                "Residuals vs Fitted",
                "Q-Q Plot",
                "Scale-Location",
                "Residuals Distribution"
            ),
            vertical_spacing=0.15,
            horizontal_spacing=0.1
        )
        
        # 1. Residuals vs Fitted
        fig.add_trace(go.Scatter(
            x=y_pred,
            y=residuals,
            mode='markers',
            marker=dict(color=COLORS["primary"], size=8, opacity=0.7),
            name='Residuals',
            showlegend=False
        ), row=1, col=1)
        
        fig.add_hline(y=0, line_dash="dash", line_color=COLORS["secondary"], row=1, col=1)
        
        # 2. Q-Q Plot
        n = len(residuals)
        theoretical = stats.norm.ppf(np.linspace(0.01, 0.99, n))
        sample = np.sort(standardized_residuals)
        
        fig.add_trace(go.Scatter(
            x=theoretical,
            y=sample,
            mode='markers',
            marker=dict(color=COLORS["primary"], size=8, opacity=0.7),
            showlegend=False
        ), row=1, col=2)
        
        fig.add_trace(go.Scatter(
            x=[theoretical.min(), theoretical.max()],
            y=[theoretical.min(), theoretical.max()],
            mode='lines',
            line=dict(color=COLORS["secondary"], dash='dash'),
            showlegend=False
        ), row=1, col=2)
        
        # 3. Scale-Location
        fig.add_trace(go.Scatter(
            x=y_pred,
            y=np.sqrt(np.abs(standardized_residuals)),
            mode='markers',
            marker=dict(color=COLORS["primary"], size=8, opacity=0.7),
            showlegend=False
        ), row=2, col=1)
        
        # 4. Residuals histogram
        fig.add_trace(go.Histogram(
            x=residuals,
            marker_color=COLORS["primary"],
            opacity=0.7,
            showlegend=False
        ), row=2, col=2)
        
        fig.update_xaxes(title_text="Fitted values", row=1, col=1)
        fig.update_yaxes(title_text="Residuals", row=1, col=1)
        fig.update_xaxes(title_text="Theoretical Quantiles", row=1, col=2)
        fig.update_yaxes(title_text="Sample Quantiles", row=1, col=2)
        fig.update_xaxes(title_text="Fitted values", row=2, col=1)
        fig.update_yaxes(title_text="√|Standardized residuals|", row=2, col=1)
        fig.update_xaxes(title_text="Residuals", row=2, col=2)
        fig.update_yaxes(title_text="Count", row=2, col=2)
        
        fig.update_layout(
            title=dict(text=f"{title}<br><sup>R² = {r_value**2:.4f}</sup>", x=0.5),
            height=700,
            showlegend=False
        )
        
        return self._apply_theme(fig)
    
    def animated_sampling(
        self,
        population: np.ndarray,
        sample_sizes: List[int] = [10, 30, 50, 100, 200],
        n_samples: int = 100,
        title: str = "Central Limit Theorem Demonstration"
    ) -> go.Figure:
        """
        Create animated visualization of sampling distribution.
        
        Demonstrates Central Limit Theorem by showing how sample means
        become normally distributed as sample size increases.
        """
        frames = []
        
        for size in sample_sizes:
            # Generate sample means
            sample_means = [
                np.mean(np.random.choice(population, size, replace=True))
                for _ in range(n_samples)
            ]
            
            frames.append(go.Frame(
                data=[go.Histogram(
                    x=sample_means,
                    nbinsx=30,
                    marker_color=COLORS["primary"],
                    opacity=0.7
                )],
                name=str(size),
                layout=go.Layout(
                    title=dict(text=f"{title}<br><sup>Sample size: {size}</sup>")
                )
            ))
        
        # Initial frame
        initial_means = [
            np.mean(np.random.choice(population, sample_sizes[0], replace=True))
            for _ in range(n_samples)
        ]
        
        fig = go.Figure(
            data=[go.Histogram(
                x=initial_means,
                nbinsx=30,
                marker_color=COLORS["primary"],
                opacity=0.7
            )],
            frames=frames
        )
        
        fig.update_layout(
            title=dict(text=f"{title}<br><sup>Sample size: {sample_sizes[0]}</sup>", x=0.5),
            xaxis_title="Sample Mean",
            yaxis_title="Frequency",
            updatemenus=[{
                "type": "buttons",
                "showactive": False,
                "y": 1.15,
                "x": 0.5,
                "xanchor": "center",
                "buttons": [
                    {
                        "label": "▶ Play",
                        "method": "animate",
                        "args": [None, {
                            "frame": {"duration": 1000, "redraw": True},
                            "fromcurrent": True,
                            "transition": {"duration": 500}
                        }]
                    },
                    {
                        "label": "⏸ Pause",
                        "method": "animate",
                        "args": [[None], {
                            "frame": {"duration": 0, "redraw": False},
                            "mode": "immediate",
                            "transition": {"duration": 0}
                        }]
                    }
                ]
            }],
            sliders=[{
                "active": 0,
                "steps": [
                    {"args": [[str(size)], {"frame": {"duration": 500, "redraw": True},
                                            "mode": "immediate",
                                            "transition": {"duration": 300}}],
                     "label": str(size),
                     "method": "animate"}
                    for size in sample_sizes
                ],
                "x": 0.1,
                "len": 0.8,
                "y": -0.05,
                "currentvalue": {
                    "prefix": "Sample size: ",
                    "visible": True,
                    "xanchor": "center"
                },
                "transition": {"duration": 300}
            }]
        )
        
        return self._apply_theme(fig)
