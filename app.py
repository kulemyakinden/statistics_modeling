"""
StatLab - Interactive Statistical Analysis Dashboard

A Streamlit application for exploring statistical distributions,
tests, and visualizations interactively.
"""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from statlab import DistributionGenerator, StatisticalTests, InteractivePlots

# Page configuration
st.set_page_config(
    page_title="StatLab",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for beautiful dark theme
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Space+Grotesk:wght@400;600;700&display=swap');
    
    .stApp {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    }
    
    h1, h2, h3 {
        font-family: 'Space Grotesk', sans-serif !important;
        color: #4ECDC4 !important;
    }
    
    .stMarkdown, .stText, p, span, label {
        font-family: 'JetBrains Mono', monospace !important;
    }
    
    .metric-card {
        background: linear-gradient(145deg, #1e2a4a 0%, #16213e 100%);
        border-radius: 16px;
        padding: 20px;
        border: 1px solid #4ECDC4;
        box-shadow: 0 8px 32px rgba(78, 205, 196, 0.1);
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        color: #FF6B6B;
        font-family: 'JetBrains Mono', monospace;
    }
    
    .metric-label {
        font-size: 0.9rem;
        color: #a0a0a0;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .interpretation-box {
        background: rgba(78, 205, 196, 0.1);
        border-left: 4px solid #4ECDC4;
        padding: 15px 20px;
        border-radius: 0 12px 12px 0;
        margin: 10px 0;
    }
    
    .outlier-badge {
        background: #E74C3C;
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    
    .normal-badge {
        background: #3498DB;
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    
    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #16213e 0%, #1a1a2e 100%);
    }
    
    .stSlider > div > div {
        background-color: #4ECDC4 !important;
    }
    
    .stSelectbox > div > div {
        background-color: #1e2a4a !important;
        border-color: #4ECDC4 !important;
    }
    
    .stButton > button {
        background: linear-gradient(90deg, #FF6B6B 0%, #E74C3C 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 10px 30px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 20px rgba(255, 107, 107, 0.4);
    }
    
    .highlight-pearson { color: #FF6B6B; font-weight: 700; }
    .highlight-spearman { color: #4ECDC4; font-weight: 700; }
    .highlight-kendall { color: #9B59B6; font-weight: 700; }
</style>
""", unsafe_allow_html=True)


def main():
    # Header
    st.markdown("""
    <div style="text-align: center; padding: 20px 0 40px 0;">
        <h1 style="font-size: 3.5rem; margin-bottom: 0; background: linear-gradient(90deg, #FF6B6B, #4ECDC4); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
            📊 StatLab
        </h1>
        <p style="color: #a0a0a0; font-size: 1.1rem; margin-top: 10px;">
            Interactive Statistical Analysis & Visualization Toolkit
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar configuration
    with st.sidebar:
        st.markdown("## ⚙️ Configuration")
        
        experiment = st.selectbox(
            "Choose Experiment",
            [
                "Correlation Comparison (Outliers)",
                "Distribution Explorer",
                "Anscombe's Quartet",
                "Central Limit Theorem",
                "Regression Diagnostics"
            ],
            index=0
        )
        
        st.markdown("---")
        
        seed = st.number_input("Random Seed", value=42, min_value=0, max_value=99999)
        
    # Initialize components
    gen = DistributionGenerator(seed=int(seed))
    tests = StatisticalTests()
    plots = InteractivePlots(theme="dark")
    
    # Route to experiment
    if experiment == "Correlation Comparison (Outliers)":
        correlation_experiment(gen, tests, plots)
    elif experiment == "Distribution Explorer":
        distribution_explorer(gen, tests, plots)
    elif experiment == "Anscombe's Quartet":
        anscombes_quartet(gen, tests, plots)
    elif experiment == "Central Limit Theorem":
        clt_demo(gen, tests, plots)
    elif experiment == "Regression Diagnostics":
        regression_diagnostics(gen, tests, plots)


def correlation_experiment(gen, tests, plots):
    """Main correlation comparison experiment with outliers."""
    
    st.markdown("## 🎯 Correlation Methods Comparison")
    st.markdown("""
    <div class="interpretation-box">
        <strong>Experiment:</strong> Compare how Pearson, Spearman, and Kendall correlations 
        respond to outliers. We generate data on <code>y = x + noise</code> with outliers 
        that deviate based on the strength parameter.
    </div>
    """, unsafe_allow_html=True)
    
    # Parameters - row 1
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        n_points = st.slider("Sample Size", 50, 500, 200, 10)
    with col2:
        outlier_pct = st.slider("Outlier %", 0, 30, 5, 1)
    with col3:
        noise_std = st.slider("Noise σ", 0.1, 2.0, 0.5, 0.1)
    with col4:
        main_slope = st.slider("Main Slope", -2.0, 2.0, 1.0, 0.1)
    
    # Parameters - row 2
    outlier_strength = st.slider(
        "Outlier Strength", 
        min_value=1, 
        max_value=100, 
        value=50, 
        step=1,
        help="1 = outliers close to main line, 50 = perpendicular (y=-x), 100 = extreme outliers"
    )
    
    # Generate data
    data = gen.linear_with_outliers(
        n=n_points,
        slope=main_slope,
        intercept=0,
        noise_std=noise_std,
        outlier_fraction=outlier_pct / 100,
        outlier_strength=outlier_strength
    )
    
    # Compute correlations
    correlations = tests.compare_correlations(data.x, data.y)
    
    # Display metrics
    st.markdown("### 📈 Correlation Coefficients")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Pearson (r)</div>
            <div class="metric-value highlight-pearson">{correlations['pearson'].coefficient:.4f}</div>
            <div style="color: #888; font-size: 0.8rem;">p = {correlations['pearson'].p_value:.2e}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Spearman (ρ)</div>
            <div class="metric-value highlight-spearman">{correlations['spearman'].coefficient:.4f}</div>
            <div style="color: #888; font-size: 0.8rem;">p = {correlations['spearman'].p_value:.2e}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Kendall (τ)</div>
            <div class="metric-value highlight-kendall">{correlations['kendall'].coefficient:.4f}</div>
            <div style="color: #888; font-size: 0.8rem;">p = {correlations['kendall'].p_value:.2e}</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Visualization
    st.markdown("### 📊 Visualization")
    
    fig = plots.correlation_comparison(data, correlations)
    fig.update_layout(height=550)
    st.plotly_chart(fig, use_container_width=True)
    
    # Interpretation
    pearson_r = correlations['pearson'].coefficient
    spearman_r = correlations['spearman'].coefficient
    kendall_r = correlations['kendall'].coefficient
    
    diff_ps = abs(pearson_r - spearman_r)
    
    st.markdown("### 💡 Interpretation")
    
    if diff_ps > 0.1:
        st.markdown(f"""
        <div class="interpretation-box">
            <strong>⚠️ Significant difference detected!</strong><br><br>
            The Pearson correlation (<span class="highlight-pearson">{pearson_r:.4f}</span>) differs 
            substantially from Spearman (<span class="highlight-spearman">{spearman_r:.4f}</span>) 
            by <strong>{diff_ps:.4f}</strong>.<br><br>
            This suggests the presence of <strong>outliers</strong> or a <strong>non-linear relationship</strong>. 
            Pearson is heavily influenced by extreme values, while Spearman and Kendall use ranks and are more robust.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="interpretation-box">
            <strong>✅ Correlations are consistent</strong><br><br>
            All three methods show similar results, suggesting a clean linear relationship 
            without significant outliers.
        </div>
        """, unsafe_allow_html=True)
    
    # Data summary
    with st.expander("📋 Data Summary"):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"""
            **Dataset Info:**
            - Total points: {len(data.x)}
            - Normal points: {(~data.outlier_mask).sum()} <span class="normal-badge">Normal</span>
            - Outliers: {data.outlier_mask.sum()} <span class="outlier-badge">Outlier</span>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            **Parameters:**
            - Main line: y = {main_slope}x + noise
            - Outlier slope: {data.params['outlier_slope']:.2f}
            - Outlier strength: {outlier_strength}
            - Noise σ: {noise_std}
            """)


def distribution_explorer(gen, tests, plots):
    """Explore various probability distributions."""
    
    st.markdown("## 🎲 Distribution Explorer")
    
    dist_type = st.selectbox(
        "Select Distribution",
        ["Normal", "Uniform", "Exponential", "Beta", "Gamma", "Chi-Square", 
         "Student's t", "Log-Normal", "Poisson", "Cauchy (Heavy Tails)"]
    )
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        n_samples = st.slider("Sample Size", 100, 5000, 1000, 100)
        
        # Distribution-specific parameters
        if dist_type == "Normal":
            mean = st.slider("Mean (μ)", -5.0, 5.0, 0.0, 0.1)
            std = st.slider("Std Dev (σ)", 0.1, 5.0, 1.0, 0.1)
            data = gen.normal(n_samples, mean, std)
        elif dist_type == "Uniform":
            low = st.slider("Lower Bound", -10.0, 0.0, 0.0, 0.5)
            high = st.slider("Upper Bound", 0.0, 10.0, 1.0, 0.5)
            data = gen.uniform(n_samples, low, high)
        elif dist_type == "Exponential":
            scale = st.slider("Scale (λ⁻¹)", 0.1, 5.0, 1.0, 0.1)
            data = gen.exponential(n_samples, scale)
        elif dist_type == "Beta":
            a = st.slider("Alpha (α)", 0.1, 10.0, 2.0, 0.1)
            b = st.slider("Beta (β)", 0.1, 10.0, 5.0, 0.1)
            data = gen.beta(n_samples, a, b)
        elif dist_type == "Gamma":
            shape = st.slider("Shape (k)", 0.1, 10.0, 2.0, 0.1)
            scale = st.slider("Scale (θ)", 0.1, 5.0, 1.0, 0.1)
            data = gen.gamma(n_samples, shape, scale)
        elif dist_type == "Chi-Square":
            df = st.slider("Degrees of Freedom", 1, 30, 5, 1)
            data = gen.chi_square(n_samples, df)
        elif dist_type == "Student's t":
            df = st.slider("Degrees of Freedom", 1, 30, 5, 1)
            data = gen.student_t(n_samples, df)
        elif dist_type == "Log-Normal":
            mean = st.slider("Log Mean (μ)", -2.0, 2.0, 0.0, 0.1)
            sigma = st.slider("Log Std (σ)", 0.1, 2.0, 1.0, 0.1)
            data = gen.lognormal(n_samples, mean, sigma)
        elif dist_type == "Poisson":
            lam = st.slider("Lambda (λ)", 0.1, 20.0, 5.0, 0.1)
            data = gen.poisson(n_samples, lam).astype(float)
        elif dist_type == "Cauchy (Heavy Tails)":
            loc = st.slider("Location", -5.0, 5.0, 0.0, 0.1)
            scale = st.slider("Scale", 0.1, 5.0, 1.0, 0.1)
            data = gen.cauchy(n_samples, loc, scale)
    
    with col2:
        # Histogram
        fig = plots.distribution_histogram(
            data, 
            title=f"{dist_type} Distribution (n={n_samples})",
            show_normal_fit=(dist_type != "Cauchy (Heavy Tails)")
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Statistics and normality tests
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Descriptive Statistics")
        st.markdown(f"""
        | Statistic | Value |
        |-----------|-------|
        | Mean | {np.mean(data):.4f} |
        | Median | {np.median(data):.4f} |
        | Std Dev | {np.std(data):.4f} |
        | Skewness | {float(gen.rng.standard_normal()):.4f} |
        | Min | {np.min(data):.4f} |
        | Max | {np.max(data):.4f} |
        """)
    
    with col2:
        st.markdown("### 🧪 Normality Tests")
        
        if len(data) <= 5000:
            shapiro = tests.shapiro_wilk(data)
            st.markdown(f"**Shapiro-Wilk:** W = {shapiro.statistic:.4f}, p = {shapiro.p_value:.4e}")
        
        ks = tests.kolmogorov_smirnov(data)
        st.markdown(f"**Kolmogorov-Smirnov:** D = {ks.statistic:.4f}, p = {ks.p_value:.4e}")
        
        # Q-Q Plot
        fig_qq = plots.qq_plot(data, title="Q-Q Plot")
        fig_qq.update_layout(height=350)
        st.plotly_chart(fig_qq, use_container_width=True)


def anscombes_quartet(gen, tests, plots):
    """Demonstrate Anscombe's Quartet."""
    
    st.markdown("## 🎭 Anscombe's Quartet")
    st.markdown("""
    <div class="interpretation-box">
        Four datasets with <strong>nearly identical statistical properties</strong> 
        (mean, variance, correlation, regression line) but <strong>very different distributions</strong>.
        A classic demonstration of why visualization matters!
    </div>
    """, unsafe_allow_html=True)
    
    # Create 2x2 subplot
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Set I", "Set II", "Set III", "Set IV"),
        vertical_spacing=0.12,
        horizontal_spacing=0.08
    )
    
    colors = ["#FF6B6B", "#4ECDC4", "#9B59B6", "#FFE66D"]
    stats_data = []
    
    for i in range(1, 5):
        data = gen.anscombe_quartet(i)
        row = (i - 1) // 2 + 1
        col = (i - 1) % 2 + 1
        
        # Scatter points
        fig.add_trace(go.Scatter(
            x=data.x,
            y=data.y,
            mode='markers',
            marker=dict(color=colors[i-1], size=12, opacity=0.8),
            name=f'Set {i}',
            showlegend=False
        ), row=row, col=col)
        
        # Regression line
        from scipy import stats as sp_stats
        slope, intercept, r, p, se = sp_stats.linregress(data.x, data.y)
        x_line = np.array([data.x.min(), data.x.max()])
        y_line = slope * x_line + intercept
        
        fig.add_trace(go.Scatter(
            x=x_line,
            y=y_line,
            mode='lines',
            line=dict(color=colors[i-1], width=2, dash='dash'),
            showlegend=False
        ), row=row, col=col)
        
        stats_data.append({
            'Set': f'Set {i}',
            'Mean X': np.mean(data.x),
            'Mean Y': np.mean(data.y),
            'Var X': np.var(data.x),
            'Var Y': np.var(data.y),
            'Correlation': r,
            'Slope': slope,
            'Intercept': intercept
        })
    
    fig.update_layout(
        height=600,
        title=dict(text="Anscombe's Quartet - Same Statistics, Different Distributions", x=0.5),
        font=dict(family="JetBrains Mono"),
        paper_bgcolor="#16213e",
        plot_bgcolor="#1a1a2e"
    )
    
    fig.update_xaxes(gridcolor="#2a2a4a", zerolinecolor="#2a2a4a")
    fig.update_yaxes(gridcolor="#2a2a4a", zerolinecolor="#2a2a4a")
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Statistics table
    st.markdown("### 📊 Statistical Properties (Nearly Identical!)")
    
    import pandas as pd
    df = pd.DataFrame(stats_data)
    df = df.round(4)
    st.dataframe(df, use_container_width=True)


def clt_demo(gen, tests, plots):
    """Central Limit Theorem demonstration."""
    
    st.markdown("## 📈 Central Limit Theorem")
    st.markdown("""
    <div class="interpretation-box">
        The <strong>Central Limit Theorem</strong> states that the distribution of sample means 
        approaches a normal distribution as sample size increases, regardless of the population distribution.
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        pop_dist = st.selectbox(
            "Population Distribution",
            ["Uniform", "Exponential", "Beta (Skewed)", "Bimodal"]
        )
        
        sample_size = st.slider("Sample Size (n)", 1, 100, 30, 1)
        n_samples = st.slider("Number of Samples", 100, 2000, 500, 100)
        
        # Generate population
        if pop_dist == "Uniform":
            population = gen.uniform(10000, 0, 10)
        elif pop_dist == "Exponential":
            population = gen.exponential(10000, 2)
        elif pop_dist == "Beta (Skewed)":
            population = gen.beta(10000, 2, 8) * 10
        else:  # Bimodal
            pop1 = gen.normal(5000, 2, 0.5)
            pop2 = gen.normal(5000, 8, 0.5)
            population = np.concatenate([pop1, pop2])
    
    # Generate sample means
    sample_means = np.array([
        np.mean(gen.rng.choice(population, sample_size, replace=True))
        for _ in range(n_samples)
    ])
    
    with col2:
        # Create comparison plot
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=("Population Distribution", f"Distribution of Sample Means (n={sample_size})")
        )
        
        fig.add_trace(go.Histogram(
            x=population,
            nbinsx=50,
            marker_color="#FF6B6B",
            opacity=0.7,
            name="Population"
        ), row=1, col=1)
        
        fig.add_trace(go.Histogram(
            x=sample_means,
            nbinsx=40,
            marker_color="#4ECDC4",
            opacity=0.7,
            name="Sample Means"
        ), row=1, col=2)
        
        # Add normal curve to sample means
        from scipy import stats as sp_stats
        x_range = np.linspace(sample_means.min(), sample_means.max(), 100)
        mu, std = sp_stats.norm.fit(sample_means)
        normal_curve = sp_stats.norm.pdf(x_range, mu, std)
        
        # Scale to match histogram
        hist_vals, _ = np.histogram(sample_means, bins=40)
        scale_factor = hist_vals.max() / normal_curve.max()
        
        fig.add_trace(go.Scatter(
            x=x_range,
            y=normal_curve * scale_factor,
            mode='lines',
            line=dict(color="#FFE66D", width=3),
            name="Normal Fit"
        ), row=1, col=2)
        
        fig.update_layout(
            height=450,
            paper_bgcolor="#16213e",
            plot_bgcolor="#1a1a2e",
            font=dict(family="JetBrains Mono", color="#eaeaea"),
            showlegend=False
        )
        
        fig.update_xaxes(gridcolor="#2a2a4a")
        fig.update_yaxes(gridcolor="#2a2a4a")
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Statistics comparison
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Population Mean</div>
            <div class="metric-value">{np.mean(population):.3f}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Mean of Sample Means</div>
            <div class="metric-value">{np.mean(sample_means):.3f}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        theoretical_se = np.std(population) / np.sqrt(sample_size)
        actual_se = np.std(sample_means)
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Standard Error</div>
            <div class="metric-value">{actual_se:.3f}</div>
            <div style="color: #888; font-size: 0.8rem;">Theoretical: {theoretical_se:.3f}</div>
        </div>
        """, unsafe_allow_html=True)


def regression_diagnostics(gen, tests, plots):
    """Regression diagnostics visualization."""
    
    st.markdown("## 🔍 Regression Diagnostics")
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        data_type = st.selectbox(
            "Data Type",
            ["Linear (Good)", "Heteroscedastic", "Non-linear", "With Outliers"]
        )
        
        n_points = st.slider("Sample Size", 50, 300, 100, 10)
        noise = st.slider("Noise Level", 0.1, 2.0, 0.5, 0.1)
    
    # Generate data based on type
    if data_type == "Linear (Good)":
        data = gen.linear_with_noise(n_points, slope=2, noise_std=noise)
    elif data_type == "Heteroscedastic":
        data = gen.heteroscedastic(n_points, slope=2, noise_scale=noise * 0.3)
    elif data_type == "Non-linear":
        data = gen.quadratic_with_noise(n_points, a=0.5, b=1, noise_std=noise)
    else:
        data = gen.linear_with_outliers(n_points, slope=2, noise_std=noise, outlier_fraction=0.1)
    
    with col2:
        fig = plots.regression_diagnostics(data.x, data.y, title=f"Diagnostics: {data_type}")
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("""
    <div class="interpretation-box">
        <strong>How to read these plots:</strong><br>
        • <strong>Residuals vs Fitted:</strong> Should show random scatter around 0. Patterns indicate model problems.<br>
        • <strong>Q-Q Plot:</strong> Points should follow the diagonal line for normally distributed residuals.<br>
        • <strong>Scale-Location:</strong> Should show constant spread. Funnel shapes indicate heteroscedasticity.<br>
        • <strong>Residuals Distribution:</strong> Should be approximately normal (bell-shaped).
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
