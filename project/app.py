"""
BİM466 Fuzzy Logic Course Project
Dataset Based Comparison of Mamdani and Sugeno Fuzzy Inference Systems
Topic: Combined Cycle Power Plant (CCPP) Electrical Energy Output Prediction
Inputs: Ambient Temperature (AT), Ambient Pressure (AP), Relative Humidity (RH)
Target: Net Hourly Electrical Energy Output (PE)

Enhanced Publication-Grade Implementation with Interactive Streamlit Dashboard
"""

import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------------------------------------------------------------------
# Path Configuration
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
FIG_DIR = os.path.join(BASE_DIR, 'figures')
DOCS_DIR = os.path.join(BASE_DIR, 'docs')

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(DOCS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Plotting Style Configuration (Publication Standard)
# ---------------------------------------------------------------------------
sns.set_theme(style="whitegrid", font="sans-serif")
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.titlesize'] = 13
plt.rcParams['figure.titleweight'] = 'bold'
plt.rcParams['figure.dpi'] = 300

# ---------------------------------------------------------------------------
# Fuzzy Membership Functions
# ---------------------------------------------------------------------------
def trimf(x, a, b, c):
    """Triangular membership function with exact piecewise boundary handling."""
    x_arr = np.atleast_1d(np.asarray(x, dtype=float))
    y = np.zeros_like(x_arr)
    if a != b:
        idx1 = (a <= x_arr) & (x_arr < b)
        y[idx1] = (x_arr[idx1] - a) / (b - a)
    if b != c:
        idx2 = (b < x_arr) & (x_arr <= c)
        y[idx2] = (c - x_arr[idx2]) / (c - b)
    y[x_arr == b] = 1.0
    res = np.clip(y, 0.0, 1.0)
    return float(res[0]) if np.ndim(x) == 0 else res

def trapmf(x, a, b, c, d):
    """Trapezoidal membership function with exact shoulder handling."""
    x_arr = np.atleast_1d(np.asarray(x, dtype=float))
    y = np.zeros_like(x_arr)
    if a == b:
        y[x_arr <= b] = 1.0
    else:
        idx1 = (a <= x_arr) & (x_arr < b)
        y[idx1] = (x_arr[idx1] - a) / (b - a)
    y[(b <= x_arr) & (x_arr <= c)] = 1.0
    if c == d:
        y[x_arr >= c] = 1.0
    else:
        idx2 = (c < x_arr) & (x_arr <= d)
        y[idx2] = (d - x_arr[idx2]) / (d - c)
    res = np.clip(y, 0.0, 1.0)
    return float(res[0]) if np.ndim(x) == 0 else res

def eval_mf(x, mf_type, params):
    """Evaluate membership function by type and parameter tuple."""
    if mf_type == 'trap':
        return trapmf(x, *params)
    elif mf_type == 'tri':
        return trimf(x, *params)
    else:
        raise ValueError(f"Unknown MF type: {mf_type}")

# Universes and Linguistic Definitions
# Derived strictly from training data distributions (min, 25%, 50%, 75%, max)
MF_CONFIG = {
    'AT': {
        'universe': (0.0, 40.0),
        'unit': '°C',
        'terms': {
            'Low': ('trap', [0.0, 0.0, 12.0, 18.0]),
            'Medium': ('tri', [12.0, 20.3, 28.0]),
            'High': ('trap', [20.3, 28.0, 40.0, 40.0])
        }
    },
    'AP': {
        'universe': (990.0, 1035.0),
        'unit': 'hPa / mbar',
        'terms': {
            'Low': ('trap', [990.0, 990.0, 1008.0, 1013.0]),
            'Medium': ('tri', [1008.0, 1013.0, 1018.0]),
            'High': ('trap', [1013.0, 1018.0, 1035.0, 1035.0])
        }
    },
    'RH': {
        'universe': (25.0, 102.0),
        'unit': '%',
        'terms': {
            'Low': ('trap', [25.0, 25.0, 55.0, 75.0]),
            'Medium': ('tri', [55.0, 75.0, 88.0]),
            'High': ('trap', [75.0, 88.0, 102.0, 102.0])
        }
    },
    'PE': {
        'universe': (415.0, 505.0),
        'unit': 'MW',
        # 7-Term High Precision Partition for Mamdani
        'terms': {
            'Extremely Low': ('trap', [415.0, 415.0, 426.0, 437.0]),
            'Very Low':      ('tri',  [426.0, 437.0, 448.0]),
            'Low':           ('tri',  [437.0, 448.0, 459.0]),
            'Medium':        ('tri',  [448.0, 459.0, 470.0]),
            'High':          ('tri',  [459.0, 470.0, 481.0]),
            'Very High':     ('tri',  [470.0, 481.0, 492.0]),
            'Extremely High':('trap', [481.0, 492.0, 505.0, 505.0])
        },
        'centers': {
            'Extremely Low': 424.0,
            'Very Low':      437.0,
            'Low':           448.0,
            'Medium':        459.0,
            'High':          470.0,
            'Very High':     481.0,
            'Extremely High':494.0
        }
    }
}

LINGUISTIC_TERMS = ['Low', 'Medium', 'High']
RULE_GRID = [(at, ap, rh) for at in LINGUISTIC_TERMS for ap in LINGUISTIC_TERMS for rh in LINGUISTIC_TERMS]

# ---------------------------------------------------------------------------
# Data Handling & Quality Verification
# ---------------------------------------------------------------------------
def compute_data_quality_report(df, data_dir=DATA_DIR):
    """
    Examine missing values, data types, and outliers via Tukey's IQR rule.
    Saves outlier_analysis.csv and summary_stats.csv.
    """
    records = []
    for col in ['AT', 'AP', 'RH', 'PE']:
        series = df[col]
        dtype_str = str(series.dtype)
        missing_cnt = int(series.isnull().sum())
        missing_pct = float((missing_cnt / len(df)) * 100)
        
        q1 = float(series.quantile(0.25))
        q2 = float(series.quantile(0.50))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr
        
        outliers = series[(series < lower_fence) | (series > upper_fence)]
        outlier_cnt = int(len(outliers))
        outlier_pct = float((outlier_cnt / len(df)) * 100)
        
        records.append({
            'Variable': col,
            'Data Type': dtype_str,
            'Missing Count': missing_cnt,
            'Missing Pct (%)': round(missing_pct, 2),
            'Min': round(float(series.min()), 2),
            'Q1 (25%)': round(q1, 2),
            'Median (50%)': round(q2, 2),
            'Q3 (75%)': round(q3, 2),
            'Max': round(float(series.max()), 2),
            'IQR': round(iqr, 2),
            'Lower Bound': round(lower_fence, 2),
            'Upper Bound': round(upper_fence, 2),
            'Outlier Count': outlier_cnt,
            'Outlier Pct (%)': round(outlier_pct, 2)
        })
    quality_df = pd.DataFrame(records)
    quality_df.to_csv(os.path.join(data_dir, 'outlier_analysis.csv'), index=False)
    return quality_df

def load_and_preprocess_dataset(data_dir=DATA_DIR):
    """
    Load UCI CCPP dataset, preprocess, examine data quality, and partition into 70% train and 30% test.
    Saves raw, preprocessed, train, test, summary_stats, and outlier_analysis datasets to disk.
    """
    raw_path = os.path.join(data_dir, 'ccpp_raw.csv')
    preprocessed_path = os.path.join(data_dir, 'ccpp_preprocessed.csv')
    train_path = os.path.join(data_dir, 'train.csv')
    test_path = os.path.join(data_dir, 'test.csv')

    if not (os.path.exists(raw_path) and os.path.exists(train_path) and os.path.exists(test_path)):
        print("Fetching dataset from UCI Machine Learning Repository (ID 294)...")
        from ucimlrepo import fetch_ucirepo
        ccpp = fetch_ucirepo(id=294)
        features = ccpp.data.features
        targets = ccpp.data.targets
        raw_df = pd.concat([features, targets], axis=1)
        raw_df.to_csv(raw_path, index=False)

        preprocessed_df = raw_df[['AT', 'AP', 'RH', 'PE']].copy()
        preprocessed_df.dropna(inplace=True)
        preprocessed_df.to_csv(preprocessed_path, index=False)

        # 70% Train, 30% Test with fixed seed
        train_df, test_df = train_test_split(preprocessed_df, test_size=0.30, random_state=42)
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
    else:
        raw_df = pd.read_csv(raw_path)
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)

    summary = train_df.describe().T[['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']]
    summary.to_csv(os.path.join(data_dir, 'summary_stats.csv'))
    compute_data_quality_report(train_df, data_dir)

    return raw_df, train_df, test_df

# ---------------------------------------------------------------------------
# Mamdani Fuzzy Inference System
# ---------------------------------------------------------------------------
class MamdaniFIS:
    """
    27-Rule Mamdani Fuzzy Inference System:
    - 3 Inputs: AT, AP, RH (Low, Medium, High)
    - 1 Output: PE (7 Linguistic Sets: Extremely Low to Extremely High)
    - Min T-norm (AND operator)
    - Min Implication (Clipping)
    - Max Aggregation
    - Centroid Defuzzification
    """
    def __init__(self, mf_config=MF_CONFIG):
        self.mf_config = mf_config
        self.rules = RULE_GRID
        self.output_terms = list(mf_config['PE']['terms'].keys())
        self.rule_consequents = []
        self.y_grid = np.linspace(mf_config['PE']['universe'][0], mf_config['PE']['universe'][1], 500)
        self.out_mf_grid = np.array([
            eval_mf(self.y_grid, *mf_config['PE']['terms'][term])
            for term in self.output_terms
        ]) # (num_terms, 500)

    def fit(self, X_train, y_train):
        """Derive 27 Mamdani rule consequents from training data."""
        W = self._compute_rule_activations(X_train, t_norm='min')
        centers = self.mf_config['PE']['centers']
        self.rule_consequents = []

        for r_idx in range(len(self.rules)):
            weights = W[:, r_idx]
            if np.sum(weights) > 0:
                weighted_pe = np.average(y_train, weights=weights)
            else:
                weighted_pe = np.mean(y_train)

            best_term = min(centers.keys(), key=lambda t: abs(centers[t] - weighted_pe))
            self.rule_consequents.append(best_term)

        return self

    def _compute_rule_activations(self, X, t_norm='min'):
        X = np.asarray(X)
        N = len(X)
        W = np.zeros((N, len(self.rules)))

        for r_idx, (at_term, ap_term, rh_term) in enumerate(self.rules):
            mu_at = eval_mf(X[:, 0], *self.mf_config['AT']['terms'][at_term])
            mu_ap = eval_mf(X[:, 1], *self.mf_config['AP']['terms'][ap_term])
            mu_rh = eval_mf(X[:, 2], *self.mf_config['RH']['terms'][rh_term])

            if t_norm == 'min':
                W[:, r_idx] = np.minimum(mu_at, np.minimum(mu_ap, mu_rh))
            elif t_norm == 'prod':
                W[:, r_idx] = mu_at * mu_ap * mu_rh

        return W

    def predict(self, X):
        """Vectorized Mamdani Inference & Centroid Defuzzification."""
        X = np.asarray(X)
        single_input = (X.ndim == 1)
        if single_input:
            X = X.reshape(1, -1)

        N = len(X)
        W = self._compute_rule_activations(X, t_norm='min')

        num_terms = len(self.output_terms)
        term_to_idx = {term: idx for idx, term in enumerate(self.output_terms)}
        alpha = np.zeros((N, num_terms))

        for r_idx, out_term in enumerate(self.rule_consequents):
            d_idx = term_to_idx[out_term]
            alpha[:, d_idx] = np.maximum(alpha[:, d_idx], W[:, r_idx])

        clipped = np.minimum(alpha[:, :, None], self.out_mf_grid[None, :, :])
        aggregated = np.max(clipped, axis=1)

        numerator = np.sum(aggregated * self.y_grid, axis=1)
        denominator = np.sum(aggregated, axis=1)
        fallback = np.mean(self.mf_config['PE']['universe'])
        predictions = np.where(denominator > 1e-9, numerator / denominator, fallback)

        if single_input:
            return float(predictions[0])
        return predictions

    def get_firing_strengths(self, x):
        x = np.asarray(x).reshape(1, -1)
        w = self._compute_rule_activations(x, t_norm='min')[0]
        return [(self.rules[i], self.rule_consequents[i], float(w[i])) for i in range(len(self.rules))]

# ---------------------------------------------------------------------------
# Sugeno (TSK) Fuzzy Inference System
# ---------------------------------------------------------------------------
class SugenoFIS:
    """
    First-Order Takagi-Sugeno-Kang (TSK) Fuzzy Inference System:
    - Identical 27 Antecedents as Mamdani (AT, AP, RH)
    - Linear Consequent Equations: z_i = p_i * AT + q_i * AP + r_i * RH + s_i
    - Parameters determined strictly from training data via Weighted Least Squares (Ridge)
    - Defuzzification: Weighted Average
    """
    def __init__(self, mf_config=MF_CONFIG):
        self.mf_config = mf_config
        self.rules = RULE_GRID
        self.linear_model = Ridge(alpha=0.8, fit_intercept=False)
        self.consequent_params = np.zeros((len(self.rules), 4))

    def _compute_normalized_weights(self, X):
        X = np.asarray(X)
        N = len(X)
        W = np.zeros((N, len(self.rules)))

        for r_idx, (at_term, ap_term, rh_term) in enumerate(self.rules):
            mu_at = eval_mf(X[:, 0], *self.mf_config['AT']['terms'][at_term])
            mu_ap = eval_mf(X[:, 1], *self.mf_config['AP']['terms'][ap_term])
            mu_rh = eval_mf(X[:, 2], *self.mf_config['RH']['terms'][rh_term])
            W[:, r_idx] = mu_at * mu_ap * mu_rh

        sum_w = np.sum(W, axis=1, keepdims=True)
        sum_w[sum_w == 0] = 1e-9
        W_norm = W / sum_w
        return W, W_norm

    def fit(self, X_train, y_train):
        N = len(X_train)
        _, W_norm = self._compute_normalized_weights(X_train)

        Phi = np.zeros((N, len(self.rules) * 4))
        for r_idx in range(len(self.rules)):
            w = W_norm[:, r_idx:r_idx+1]
            Phi[:, r_idx*4 : (r_idx+1)*4] = np.hstack([
                w * X_train[:, 0:1],
                w * X_train[:, 1:2],
                w * X_train[:, 2:3],
                w
            ])

        self.linear_model.fit(Phi, y_train)
        raw_coef = self.linear_model.coef_
        self.consequent_params = raw_coef.reshape((len(self.rules), 4))
        return self

    def predict(self, X):
        X = np.asarray(X)
        single_input = (X.ndim == 1)
        if single_input:
            X = X.reshape(1, -1)

        N = len(X)
        _, W_norm = self._compute_normalized_weights(X)

        Phi = np.zeros((N, len(self.rules) * 4))
        for r_idx in range(len(self.rules)):
            w = W_norm[:, r_idx:r_idx+1]
            Phi[:, r_idx*4 : (r_idx+1)*4] = np.hstack([
                w * X[:, 0:1],
                w * X[:, 1:2],
                w * X[:, 2:3],
                w
            ])

        predictions = self.linear_model.predict(Phi)
        if single_input:
            return float(predictions[0])
        return predictions

    def get_firing_and_consequents(self, x):
        x = np.asarray(x).reshape(1, -1)
        W, W_norm = self._compute_normalized_weights(x)
        w = W[0]
        w_n = W_norm[0]

        results = []
        for r_idx in range(len(self.rules)):
            p, q, r, s = self.consequent_params[r_idx]
            z_i = p * x[0, 0] + q * x[0, 1] + r * x[0, 2] + s
            results.append((self.rules[r_idx], float(w[r_idx]), float(w_n[r_idx]), float(z_i), (p, q, r, s)))
        return results

# ---------------------------------------------------------------------------
# High-Resolution Publication Visualizations
# ---------------------------------------------------------------------------
def generate_architecture_diagram(fig_dir=FIG_DIR):
    """Generate System Architecture Block Diagram."""
    import matplotlib.patches as patches
    out_path = os.path.join(fig_dir, 'system_architecture.png')
    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=300)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis('off')

    c_input, c_fuzz, c_rule = '#1f77b4', '#ff7f0e', '#2ca02c'
    c_mam, c_sug, c_eval = '#9467bd', '#d62728', '#17becf'

    def draw_box(x, y, w, h, title, subtitle, color):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15", 
                                      fc=color, ec='black', lw=1.5, alpha=0.9)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h*0.65, title, ha='center', va='center', 
                fontsize=11, fontweight='bold', color='white')
        if subtitle:
            ax.text(x + w/2, y + h*0.32, subtitle, ha='center', va='center', 
                    fontsize=8.5, color='white')

    def draw_arrow(x1, y1, x2, y2, label=None, offset_y=0.15):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color='#333333', lw=1.8, shrinkA=3, shrinkB=3))
        if label:
            ax.text((x1 + x2)/2, (y1 + y2)/2 + offset_y, label, ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#333333')

    ax.text(6, 6.6, "Combined Cycle Power Plant (CCPP) Fuzzy Inference System Architecture", 
            ha='center', va='center', fontsize=14, fontweight='bold', color='#14325a')

    draw_box(0.5, 2.6, 1.8, 1.5, "Input Sensors", "AT (0-40°C)\nAP (990-1035 hPa)\nRH (25-102%)", c_input)
    draw_box(2.8, 2.6, 1.8, 1.5, "Fuzzifier", "3 Linguistic Terms\nLow, Medium, High\nTrap/Tri MFs", c_fuzz)
    draw_arrow(2.3, 3.35, 2.8, 3.35, "Crisp Inputs")

    draw_box(5.1, 4.8, 2.0, 1.3, "Rule Base", "27 Rules (3x3x3)\nThermodynamic\nDomain Logic", c_rule)
    draw_arrow(3.7, 4.1, 5.1, 5.45, "μ Antecedents")

    draw_box(5.1, 2.8, 2.4, 1.4, "Mamdani Engine", "Min Implication (Clip)\nMax Aggregation\n7 Linguistic Output Sets", c_mam)
    draw_arrow(4.6, 3.35, 5.1, 3.35)
    draw_arrow(6.1, 4.8, 6.1, 4.2, "Rules")

    draw_box(5.1, 0.7, 2.4, 1.5, "Sugeno (TSK) Engine", "Product T-Norm\n1st-Order Linear Hyperplanes\nz_i = p·AT + q·AP + r·RH + s", c_sug)
    draw_arrow(3.7, 2.6, 5.1, 1.45)
    draw_arrow(6.1, 4.8, 6.1, 2.2, "Antecedents", offset_y=-0.3)

    draw_box(8.0, 2.8, 1.8, 1.4, "Centroid Defuzz", "Center of Gravity (COG)\n∫ y·μ(y) dy / ∫ μ(y) dy", c_mam)
    draw_arrow(7.5, 3.5, 8.0, 3.5)

    draw_box(8.0, 0.7, 1.8, 1.5, "Weighted Average", "Normalized Aggregation\nΣ (w_i · z_i) / Σ w_i", c_sug)
    draw_arrow(7.5, 1.45, 8.0, 1.45)

    draw_box(10.2, 1.7, 1.5, 2.3, "Evaluation", "MAE, RMSE, R²\nLatency Profiling\nResidual Analysis\n10-Sample Check", c_eval)
    draw_arrow(9.8, 3.5, 10.2, 2.9, "y_Mam")
    draw_arrow(9.8, 1.45, 10.2, 2.0, "y_Sug")

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)

def generate_all_figures(train_df, test_df, mamdani_fis, sugeno_fis, y_test, y_pred_mamdani, y_pred_sugeno, fig_dir=FIG_DIR):
    """Generate all publication-grade figures."""
    print("Generating enhanced publication figures...")
    generate_architecture_diagram(fig_dir)

    # Color Palette
    pal_mamdani = '#2b5c8f'  # Slate Navy
    pal_sugeno = '#d95f02'   # Warm Terracotta
    pal_accent = '#2ca02c'   # Forest Emerald

    # 1. Feature Distributions
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    sns.histplot(train_df['AT'], kde=True, color=pal_mamdani, ax=axes[0, 0], bins=35, stat='density', alpha=0.6)
    axes[0, 0].set_title('Ambient Temperature (AT) Density Distribution')
    axes[0, 0].set_xlabel('AT (°C)')

    sns.histplot(train_df['AP'], kde=True, color=pal_accent, ax=axes[0, 1], bins=35, stat='density', alpha=0.6)
    axes[0, 1].set_title('Ambient Pressure (AP) Density Distribution')
    axes[0, 1].set_xlabel('AP (hPa)')

    sns.histplot(train_df['RH'], kde=True, color=pal_sugeno, ax=axes[1, 0], bins=35, stat='density', alpha=0.6)
    axes[1, 0].set_title('Relative Humidity (RH) Density Distribution')
    axes[1, 0].set_xlabel('RH (%)')

    sns.histplot(train_df['PE'], kde=True, color='#7570b3', ax=axes[1, 1], bins=35, stat='density', alpha=0.6)
    axes[1, 1].set_title('Electrical Energy Output (PE) Density Distribution')
    axes[1, 1].set_xlabel('PE (MW)')

    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'feature_distributions.png'))
    plt.close(fig)

    # 2. Correlation Matrix
    fig, ax = plt.subplots(figsize=(7, 5.5))
    corr = train_df[['AT', 'AP', 'RH', 'PE']].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, annot=True, cmap='vlag', fmt='.3f', cbar=True, ax=ax, linewidths=1.2,
                vmin=-1.0, vmax=1.0, annot_kws={"size": 11, "weight": "bold"})
    ax.set_title('Pearson Correlation Matrix (Training Set: N = 6,697)')
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'correlation_heatmap.png'))
    plt.close(fig)

    # 3. Input Membership Functions
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.5), sharey=True)
    vars_info = [
        ('AT', 'Ambient Temperature (AT) Antecedent Fuzzy Sets', '°C'),
        ('AP', 'Ambient Pressure (AP) Antecedent Fuzzy Sets', 'hPa'),
        ('RH', 'Relative Humidity (RH) Antecedent Fuzzy Sets', '%')
    ]
    colors = {'Low': '#2b5c8f', 'Medium': '#e7298a', 'High': '#2ca02c'}

    for idx, (var_name, title, unit) in enumerate(vars_info):
        ax = axes[idx]
        u_min, u_max = MF_CONFIG[var_name]['universe']
        x_vals = np.linspace(u_min, u_max, 600)
        for term, (mf_type, params) in MF_CONFIG[var_name]['terms'].items():
            y_vals = eval_mf(x_vals, mf_type, params)
            ax.plot(x_vals, y_vals, label=term, color=colors[term], linewidth=2.5)
            ax.fill_between(x_vals, 0, y_vals, color=colors[term], alpha=0.12)
        ax.set_title(title)
        ax.set_xlabel(f'{var_name} ({unit})')
        ax.set_ylabel('Grade μ')
        ax.set_ylim(-0.02, 1.05)
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(loc='center right', frameon=True)

    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'mf_inputs.png'))
    plt.close(fig)

    # 4. Output Membership Functions (Mamdani - 7 Terms)
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    u_min, u_max = MF_CONFIG['PE']['universe']
    x_vals = np.linspace(u_min, u_max, 600)
    out_colors = {
        'Extremely Low': '#49006a',
        'Very Low':      '#7a0177',
        'Low':           '#ae017e',
        'Medium':        '#dd3497',
        'High':          '#f768a1',
        'Very High':     '#fa9fb5',
        'Extremely High':'#2ca02c'
    }

    for term, (mf_type, params) in MF_CONFIG['PE']['terms'].items():
        y_vals = eval_mf(x_vals, mf_type, params)
        c = out_colors[term]
        ax.plot(x_vals, y_vals, label=term, color=c, linewidth=2.4)
        ax.fill_between(x_vals, 0, y_vals, color=c, alpha=0.10)

    ax.set_title('Mamdani Output Electrical Energy (PE) 7-Term Membership Functions')
    ax.set_xlabel('PE (MW)')
    ax.set_ylabel('Grade μ')
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(loc='upper right', frameon=True, ncol=2)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'mf_output_mamdani.png'))
    plt.close(fig)

    # 5. Publication 3D Control Surfaces with Floor Contours
    mean_rh = train_df['RH'].mean()
    mean_ap = train_df['AP'].mean()
    at_grid = np.linspace(5.0, 35.0, 45)
    ap_grid = np.linspace(995.0, 1030.0, 45)
    rh_grid = np.linspace(30.0, 100.0, 45)

    AT_mesh1, AP_mesh1 = np.meshgrid(at_grid, ap_grid)
    X_surf1 = np.column_stack([AT_mesh1.ravel(), AP_mesh1.ravel(), np.full(AT_mesh1.size, mean_rh)])
    PE_mam_surf1 = mamdani_fis.predict(X_surf1).reshape(AT_mesh1.shape)
    PE_sug_surf1 = sugeno_fis.predict(X_surf1).reshape(AT_mesh1.shape)

    AT_mesh2, RH_mesh2 = np.meshgrid(at_grid, rh_grid)
    X_surf2 = np.column_stack([AT_mesh2.ravel(), np.full(AT_mesh2.size, mean_ap), RH_mesh2.ravel()])
    PE_mam_surf2 = mamdani_fis.predict(X_surf2).reshape(AT_mesh2.shape)
    PE_sug_surf2 = sugeno_fis.predict(X_surf2).reshape(AT_mesh2.shape)

    # Mamdani AT-AP
    fig = plt.figure(figsize=(9.5, 7.5))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(AT_mesh1, AP_mesh1, PE_mam_surf1, cmap='viridis', edgecolor='none', alpha=0.88)
    cset = ax.contour(AT_mesh1, AP_mesh1, PE_mam_surf1, zdir='z', offset=410, cmap='viridis', linewidths=1.5)
    ax.set_zlim(410, 500)
    ax.view_init(elev=26, azim=-128)
    ax.set_title(f'Mamdani Control Surface: AT & AP vs PE (RH = {mean_rh:.1f}%)', pad=18)
    ax.set_xlabel('Ambient Temp AT (°C)', labelpad=10)
    ax.set_ylabel('Ambient Pressure AP (hPa)', labelpad=10)
    ax.set_zlabel('Output PE (MW)', labelpad=10)
    fig.colorbar(surf, ax=ax, shrink=0.55, aspect=12, label='Predicted PE (MW)')
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'surface_mamdani_at_ap.png'))
    plt.close(fig)

    # Mamdani AT-RH
    fig = plt.figure(figsize=(9.5, 7.5))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(AT_mesh2, RH_mesh2, PE_mam_surf2, cmap='viridis', edgecolor='none', alpha=0.88)
    cset = ax.contour(AT_mesh2, RH_mesh2, PE_mam_surf2, zdir='z', offset=410, cmap='viridis', linewidths=1.5)
    ax.set_zlim(410, 500)
    ax.view_init(elev=26, azim=-128)
    ax.set_title(f'Mamdani Control Surface: AT & RH vs PE (AP = {mean_ap:.1f} hPa)', pad=18)
    ax.set_xlabel('Ambient Temp AT (°C)', labelpad=10)
    ax.set_ylabel('Relative Humidity RH (%)', labelpad=10)
    ax.set_zlabel('Output PE (MW)', labelpad=10)
    fig.colorbar(surf, ax=ax, shrink=0.55, aspect=12, label='Predicted PE (MW)')
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'surface_mamdani_at_rh.png'))
    plt.close(fig)

    # Sugeno AT-AP
    fig = plt.figure(figsize=(9.5, 7.5))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(AT_mesh1, AP_mesh1, PE_sug_surf1, cmap='plasma', edgecolor='none', alpha=0.88)
    cset = ax.contour(AT_mesh1, AP_mesh1, PE_sug_surf1, zdir='z', offset=410, cmap='plasma', linewidths=1.5)
    ax.set_zlim(410, 500)
    ax.view_init(elev=26, azim=-128)
    ax.set_title(f'Sugeno Control Surface: AT & AP vs PE (RH = {mean_rh:.1f}%)', pad=18)
    ax.set_xlabel('Ambient Temp AT (°C)', labelpad=10)
    ax.set_ylabel('Ambient Pressure AP (hPa)', labelpad=10)
    ax.set_zlabel('Output PE (MW)', labelpad=10)
    fig.colorbar(surf, ax=ax, shrink=0.55, aspect=12, label='Predicted PE (MW)')
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'surface_sugeno_at_ap.png'))
    plt.close(fig)

    # Sugeno AT-RH
    fig = plt.figure(figsize=(9.5, 7.5))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(AT_mesh2, RH_mesh2, PE_sug_surf2, cmap='plasma', edgecolor='none', alpha=0.88)
    cset = ax.contour(AT_mesh2, RH_mesh2, PE_sug_surf2, zdir='z', offset=410, cmap='plasma', linewidths=1.5)
    ax.set_zlim(410, 500)
    ax.view_init(elev=26, azim=-128)
    ax.set_title(f'Sugeno Control Surface: AT & RH vs PE (AP = {mean_ap:.1f} hPa)', pad=18)
    ax.set_xlabel('Ambient Temp AT (°C)', labelpad=10)
    ax.set_ylabel('Relative Humidity RH (%)', labelpad=10)
    ax.set_zlabel('Output PE (MW)', labelpad=10)
    fig.colorbar(surf, ax=ax, shrink=0.55, aspect=12, label='Predicted PE (MW)')
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'surface_sugeno_at_rh.png'))
    plt.close(fig)

    # 6. Actual vs Predicted Plots
    r2_m = r2_score(y_test, y_pred_mamdani)
    rmse_m = np.sqrt(mean_squared_error(y_test, y_pred_mamdani))
    r2_s = r2_score(y_test, y_pred_sugeno)
    rmse_s = np.sqrt(mean_squared_error(y_test, y_pred_sugeno))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 6.2))

    # Mamdani
    ax1.scatter(y_test, y_pred_mamdani, color='#2b5c8f', alpha=0.35, s=20, edgecolors='none', label='Test Observations')
    lims = [min(y_test.min(), y_pred_mamdani.min()) - 2, max(y_test.max(), y_pred_mamdani.max()) + 2]
    ax1.plot(lims, lims, color='#e41a1c', linestyle='--', linewidth=2.2, label='Ideal Identity (y=x)')
    ax1.set_title(f'Mamdani FIS: Actual vs. Predicted PE\n$R^2 = {r2_m:.4f}$, RMSE = {rmse_m:.2f} MW, MAE = {mean_absolute_error(y_test, y_pred_mamdani):.2f} MW')
    ax1.set_xlabel('Actual Electrical Output PE (MW)')
    ax1.set_ylabel('Predicted Electrical Output PE (MW)')
    ax1.set_xlim(lims)
    ax1.set_ylim(lims)
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend(loc='upper left', frameon=True)

    # Sugeno
    ax2.scatter(y_test, y_pred_sugeno, color='#d95f02', alpha=0.35, s=20, edgecolors='none', label='Test Observations')
    ax2.plot(lims, lims, color='#e41a1c', linestyle='--', linewidth=2.2, label='Ideal Identity (y=x)')
    ax2.set_title(f'Sugeno FIS: Actual vs. Predicted PE\n$R^2 = {r2_s:.4f}$, RMSE = {rmse_s:.2f} MW, MAE = {mean_absolute_error(y_test, y_pred_sugeno):.2f} MW')
    ax2.set_xlabel('Actual Electrical Output PE (MW)')
    ax2.set_ylabel('Predicted Electrical Output PE (MW)')
    ax2.set_xlim(lims)
    ax2.set_ylim(lims)
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.legend(loc='upper left', frameon=True)

    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'actual_vs_predicted.png'))
    plt.close(fig)

    # 7. Residual Error Plots
    res_mamdani = y_test - y_pred_mamdani
    res_sugeno = y_test - y_pred_sugeno

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5))

    # Mamdani Residual vs Predicted
    axes[0, 0].scatter(y_pred_mamdani, res_mamdani, color='#2b5c8f', alpha=0.35, s=18)
    axes[0, 0].axhline(0, color='#e41a1c', linestyle='--', linewidth=2.0)
    axes[0, 0].set_title('Mamdani FIS: Residuals vs. Predicted Values')
    axes[0, 0].set_xlabel('Predicted PE (MW)')
    axes[0, 0].set_ylabel('Residual Error (MW)')
    axes[0, 0].grid(True, linestyle='--', alpha=0.5)

    # Mamdani Residual Histogram
    sns.histplot(res_mamdani, kde=True, color='#2b5c8f', ax=axes[0, 1], bins=40, stat='density')
    axes[0, 1].set_title(f'Mamdani Residual Distribution (μ = {res_mamdani.mean():.2f}, σ = {res_mamdani.std():.2f} MW)')
    axes[0, 1].set_xlabel('Residual Error (MW)')
    axes[0, 1].grid(True, linestyle='--', alpha=0.5)

    # Sugeno Residual vs Predicted
    axes[1, 0].scatter(y_pred_sugeno, res_sugeno, color='#d95f02', alpha=0.35, s=18)
    axes[1, 0].axhline(0, color='#e41a1c', linestyle='--', linewidth=2.0)
    axes[1, 0].set_title('Sugeno FIS: Residuals vs. Predicted Values')
    axes[1, 0].set_xlabel('Predicted PE (MW)')
    axes[1, 0].set_ylabel('Residual Error (MW)')
    axes[1, 0].grid(True, linestyle='--', alpha=0.5)

    # Sugeno Residual Histogram
    sns.histplot(res_sugeno, kde=True, color='#d95f02', ax=axes[1, 1], bins=40, stat='density')
    axes[1, 1].set_title(f'Sugeno Residual Distribution (μ = {res_sugeno.mean():.2f}, σ = {res_sugeno.std():.2f} MW)')
    axes[1, 1].set_xlabel('Residual Error (MW)')
    axes[1, 1].grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'residual_plots.png'))
    plt.close(fig)

    # 8. Metrics Comparison Bar Chart
    fig, (ax_bar1, ax_bar2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    metrics_names = ['MAE (MW)', 'RMSE (MW)']
    m_vals = [mean_absolute_error(y_test, y_pred_mamdani), rmse_m]
    s_vals = [mean_absolute_error(y_test, y_pred_sugeno), rmse_s]

    x_idx = np.arange(len(metrics_names))
    width = 0.35
    b1 = ax_bar1.bar(x_idx - width/2, m_vals, width, label='Mamdani FIS', color='#2b5c8f')
    b2 = ax_bar1.bar(x_idx + width/2, s_vals, width, label='Sugeno FIS', color='#d95f02')
    ax_bar1.set_ylabel('Error (MW) - Lower is Better')
    ax_bar1.set_title('Error Metrics Comparison (MAE & RMSE)')
    ax_bar1.set_xticks(x_idx)
    ax_bar1.set_xticklabels(metrics_names, fontweight='bold')
    ax_bar1.legend()
    ax_bar1.bar_label(b1, fmt='%.2f', padding=3)
    ax_bar1.bar_label(b2, fmt='%.2f', padding=3)

    # R2 Comparison
    b_r1 = ax_bar2.bar([0 - width/2], [r2_m], width, label='Mamdani FIS', color='#2b5c8f')
    b_r2 = ax_bar2.bar([0 + width/2], [r2_s], width, label='Sugeno FIS', color='#d95f02')
    ax_bar2.set_ylabel('R² Score - Higher is Better')
    ax_bar2.set_title('Coefficient of Determination (R² Score)')
    ax_bar2.set_xticks([0])
    ax_bar2.set_xticklabels(['R² Score'], fontweight='bold')
    ax_bar2.set_ylim(0, 1.05)
    ax_bar2.legend()
    ax_bar2.bar_label(b_r1, fmt='%.4f', padding=3)
    ax_bar2.bar_label(b_r2, fmt='%.4f', padding=3)

    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'metrics_comparison.png'))
    plt.close(fig)

    print("Enhanced figures successfully created in", fig_dir)

# ---------------------------------------------------------------------------
# Core Pipeline Execution and Model Evaluation
# ---------------------------------------------------------------------------
def run_pipeline():
    """Execute complete end-to-end training and evaluation pipeline."""
    raw_df, train_df, test_df = load_and_preprocess_dataset(DATA_DIR)

    print("\n" + "="*65)
    print("DATA QUALITY & OUTLIER INSPECTION (TRAINING SET: N = 6,697)")
    print("="*65)
    quality_df = pd.read_csv(os.path.join(DATA_DIR, 'outlier_analysis.csv'))
    print(quality_df[['Variable', 'Data Type', 'Missing Count', 'Lower Bound', 'Upper Bound', 'Outlier Count', 'Outlier Pct (%)']].to_string(index=False))

    X_train = train_df[['AT', 'AP', 'RH']].values
    y_train = train_df['PE'].values
    X_test = test_df[['AT', 'AP', 'RH']].values
    y_test = test_df['PE'].values

    print("\n--- Training Mamdani FIS (7 Output Linguistic Sets) ---")
    mamdani_fis = MamdaniFIS().fit(X_train, y_train)

    print("--- Training Sugeno FIS (First-Order Affine Consequents) ---")
    sugeno_fis = SugenoFIS().fit(X_train, y_train)

    # Timing benchmark
    t0 = time.perf_counter()
    y_pred_mamdani = mamdani_fis.predict(X_test)
    mamdani_total_time = time.perf_counter() - t0
    mamdani_time_per_sample = (mamdani_total_time / len(X_test)) * 1000

    t0 = time.perf_counter()
    y_pred_sugeno = sugeno_fis.predict(X_test)
    sugeno_total_time = time.perf_counter() - t0
    sugeno_time_per_sample = (sugeno_total_time / len(X_test)) * 1000

    mamdani_mae = mean_absolute_error(y_test, y_pred_mamdani)
    mamdani_rmse = np.sqrt(mean_squared_error(y_test, y_pred_mamdani))
    mamdani_r2 = r2_score(y_test, y_pred_mamdani)

    sugeno_mae = mean_absolute_error(y_test, y_pred_sugeno)
    sugeno_rmse = np.sqrt(mean_squared_error(y_test, y_pred_sugeno))
    sugeno_r2 = r2_score(y_test, y_pred_sugeno)

    summary_metrics_df = pd.DataFrame({
        'Evaluation Metric': ['MAE (MW)', 'RMSE (MW)', 'R squared (R2)', 'Average Execution Time (ms/sample)', 'Total Test Execution Time (s)'],
        'Mamdani': [f"{mamdani_mae:.4f}", f"{mamdani_rmse:.4f}", f"{mamdani_r2:.4f}", f"{mamdani_time_per_sample:.4f}", f"{mamdani_total_time:.4f}"],
        'Sugeno': [f"{sugeno_mae:.4f}", f"{sugeno_rmse:.4f}", f"{sugeno_r2:.4f}", f"{sugeno_time_per_sample:.4f}", f"{sugeno_total_time:.4f}"]
    })
    summary_metrics_df.to_csv(os.path.join(DATA_DIR, 'evaluation_summary.csv'), index=False)

    print("\n" + "="*65)
    print("MAMDANI VS. SUGENO PERFORMANCE EVALUATION SUMMARY")
    print("="*65)
    print(summary_metrics_df.to_string(index=False))
    print("="*65)

    # 10 Representative test samples
    sample_indices = np.linspace(0, len(X_test) - 1, 10, dtype=int)
    comparison_samples = []
    for idx in sample_indices:
        at_val, ap_val, rh_val = X_test[idx]
        actual_pe = y_test[idx]
        pred_m = y_pred_mamdani[idx]
        pred_s = y_pred_sugeno[idx]
        comparison_samples.append({
            'Sample': len(comparison_samples) + 1,
            'AT (°C)': round(at_val, 2),
            'AP (hPa)': round(ap_val, 2),
            'RH (%)': round(rh_val, 2),
            'Actual PE (MW)': round(actual_pe, 2),
            'Mamdani Pred (MW)': round(pred_m, 2),
            'Mamdani Error': round(pred_m - actual_pe, 2),
            'Sugeno Pred (MW)': round(pred_s, 2),
            'Sugeno Error': round(pred_s - actual_pe, 2)
        })
    samples_df = pd.DataFrame(comparison_samples)
    samples_df.to_csv(os.path.join(DATA_DIR, 'sample_comparison_10.csv'), index=False)

    # 27 Rules Table
    rules_table = []
    for r_idx, (at_term, ap_term, rh_term) in enumerate(RULE_GRID):
        m_consequent = mamdani_fis.rule_consequents[r_idx]
        p, q, r, s = sugeno_fis.consequent_params[r_idx]
        s_equation = f"{p:+.3f}*AT {q:+.3f}*AP {r:+.3f}*RH {s:+.2f}"
        rules_table.append({
            'Rule No': r_idx + 1,
            'AT': at_term,
            'AP': ap_term,
            'RH': rh_term,
            'Mamdani Consequent (PE)': m_consequent,
            'Sugeno Consequent Linear Equation': s_equation,
            'p': round(p, 4),
            'q': round(q, 4),
            'r': round(r, 4),
            's': round(s, 4)
        })
    rules_df = pd.DataFrame(rules_table)
    rules_df.to_csv(os.path.join(DATA_DIR, 'rules_table_27.csv'), index=False)

    generate_all_figures(train_df, test_df, mamdani_fis, sugeno_fis, y_test, y_pred_mamdani, y_pred_sugeno)
    return mamdani_fis, sugeno_fis, summary_metrics_df, samples_df, rules_df

# ---------------------------------------------------------------------------
# Interactive Web Simulation Interface (Streamlit)
# ---------------------------------------------------------------------------
def run_streamlit_app():
    """Launch Streamlit Web Simulation Interface."""
    import streamlit as st

    st.set_page_config(
        page_title="CCPP Fuzzy Intelligence | Mamdani vs. Sugeno",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Custom CSS Styling
    st.markdown("""
    <style>
    .main-header {
        background: linear-gradient(135deg, #14325a 0%, #2b5c8f 100%);
        padding: 24px;
        border-radius: 12px;
        color: white;
        margin-bottom: 25px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    .metric-card {
        background-color: #f8f9fa;
        border: 1px solid #e9ecef;
        padding: 18px;
        border-radius: 10px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
        text-align: center;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 48px;
        white-space: pre-wrap;
        background-color: #f1f3f5;
        border-radius: 8px 8px 0px 0px;
        padding-top: 10px;
        padding-bottom: 10px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #14325a !important;
        color: white !important;
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="main-header">
        <h1 style="margin:0; font-size: 2.2rem;">⚡ Combined Cycle Power Plant (CCPP) Energy Simulator</h1>
        <p style="margin: 6px 0 0 0; opacity: 0.9; font-size: 1.05rem;">
            BİM466 Fuzzy Logic Course Project — Comparative Evaluation of <strong>Mamdani</strong> and <strong>Sugeno (TSK)</strong> Fuzzy Inference Systems
        </p>
    </div>
    """, unsafe_allow_html=True)

    @st.cache_resource
    def get_models():
        eval_path = os.path.join(DATA_DIR, 'evaluation_summary.csv')
        metric_img = os.path.join(FIG_DIR, 'metrics_comparison.png')
        if not os.path.exists(eval_path) or not os.path.exists(metric_img):
            with st.spinner("First run detected: downloading dataset, training models, and generating figures..."):
                m_fis, s_fis, _, _, _ = run_pipeline()
                _, train_df, test_df = load_and_preprocess_dataset(DATA_DIR)
                return train_df, test_df, m_fis, s_fis
        else:
            raw_df, train_df, test_df = load_and_preprocess_dataset(DATA_DIR)
            X_train = train_df[['AT', 'AP', 'RH']].values
            y_train = train_df['PE'].values
            m_fis = MamdaniFIS().fit(X_train, y_train)
            s_fis = SugenoFIS().fit(X_train, y_train)
            return train_df, test_df, m_fis, s_fis

    train_df, test_df, mamdani_fis, sugeno_fis = get_models()

    # Preset Scenarios
    st.sidebar.header("🎯 Operating Scenario Presets")
    preset = st.sidebar.selectbox(
        "Choose an Industrial Scenario:",
        ["Custom Manual Control", 
         "❄️ Cold Winter Morning (Peak Output)", 
         "☀️ Hot Summer Afternoon (Minimum Output)", 
         "🌧️ Humid Rainy Spring (Base Load)", 
         "⚡ Standard ISO Rating (15°C, 1013 hPa, 60%)"]
    )

    defaults = {
        "Custom Manual Control": (float(train_df['AT'].median()), float(train_df['AP'].median()), float(train_df['RH'].median())),
        "❄️ Cold Winter Morning (Peak Output)": (4.5, 1024.0, 85.0),
        "☀️ Hot Summer Afternoon (Minimum Output)": (32.0, 1005.0, 45.0),
        "🌧️ Humid Rainy Spring (Base Load)": (16.5, 1014.0, 92.0),
        "⚡ Standard ISO Rating (15°C, 1013 hPa, 60%)": (15.0, 1013.25, 60.0)
    }

    init_at, init_ap, init_rh = defaults[preset]

    st.sidebar.header("🔧 Ambient Environmental Controls")
    at_val = st.sidebar.slider("Ambient Temperature (AT)", 0.0, 40.0, float(init_at), 0.1, help="Air temp in °C")
    ap_val = st.sidebar.slider("Ambient Pressure (AP)", 990.0, 1035.0, float(init_ap), 0.1, help="Pressure in hPa")
    rh_val = st.sidebar.slider("Relative Humidity (RH)", 25.0, 102.0, float(init_rh), 0.1, help="Humidity in %")

    input_sample = np.array([at_val, ap_val, rh_val])
    pred_m = mamdani_fis.predict(input_sample)
    pred_s = sugeno_fis.predict(input_sample)
    diff = abs(pred_m - pred_s)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🚀 Real-Time Simulator", 
        "📊 Quantitative Metrics", 
        "📜 27-Rule Activation", 
        "📈 3D Control Surfaces", 
        "🏛️ System Architecture"
    ])

    with tab1:
        st.subheader("⚡ Live Power Output Predictions")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric(label="Mamdani FIS Prediction", value=f"{pred_m:.2f} MW")
            st.caption("Min Implication, Max Aggregation, Centroid Defuzzification")
        with c2:
            st.metric(label="Sugeno FIS Prediction", value=f"{pred_s:.2f} MW")
            st.caption("First-Order Linear Hyperplanes, Weighted Average Defuzzification")
        with c3:
            st.metric(label="Model Discrepancy (|Δ|)", value=f"{diff:.2f} MW")
            st.caption("Difference between linguistic quantization and affine approximation")

        st.markdown("---")

        # Interactive Visual Gauge Bar
        fig_bar, ax_b = plt.subplots(figsize=(10, 2.6))
        models = ['Mamdani FIS', 'Sugeno FIS']
        preds = [pred_m, pred_s]
        bar_colors = ['#2b5c8f', '#d95f02']
        bars = ax_b.barh(models, preds, color=bar_colors, height=0.5)
        ax_b.set_xlim(410, 505)
        ax_b.set_xlabel('Predicted Net Electrical Energy Output PE (MW)', fontweight='bold')
        for bar in bars:
            w = bar.get_width()
            ax_b.text(w - 6, bar.get_y() + bar.get_height()/2, f'{w:.2f} MW',
                      ha='right', va='center', color='white', fontweight='bold', fontsize=11)
        ax_b.axvline(train_df['PE'].mean(), color='gray', linestyle=':', label=f"Train Mean ({train_df['PE'].mean():.1f} MW)")
        ax_b.legend(loc='lower left')
        st.pyplot(fig_bar)
        plt.close(fig_bar)

        st.info(f"💡 **Thermodynamic Analysis:** At $AT = {at_val:.1f}^\\circ\\text{{C}}$, $AP = {ap_val:.1f}\\text{{ hPa}}$, and $RH = {rh_val:.1f}\\%$, air density is approximately $\\rho \\approx {ap_val*100 / (287.05 * (at_val + 273.15)):.3f}\\text{{ kg/m}}^3$. Elevated density increases compressor air intake mass flow, driving turbine electrical output.")

    with tab2:
        st.subheader("📊 Rigorous Test Dataset Evaluation (2,871 Samples)")
        eval_path = os.path.join(DATA_DIR, 'evaluation_summary.csv')
        if os.path.exists(eval_path):
            eval_df = pd.read_csv(eval_path)
            st.table(eval_df)

        metric_img = os.path.join(FIG_DIR, 'metrics_comparison.png')
        if os.path.exists(metric_img):
            st.image(metric_img, use_container_width=True)

        st.markdown("---")
        st.subheader("Representative 10 Test Samples Comparison")
        samples_path = os.path.join(DATA_DIR, 'sample_comparison_10.csv')
        if os.path.exists(samples_path):
            samples_df = pd.read_csv(samples_path)
            st.dataframe(samples_df, use_container_width=True)

        act_pred_img = os.path.join(FIG_DIR, 'actual_vs_predicted.png')
        res_img = os.path.join(FIG_DIR, 'residual_plots.png')
        if os.path.exists(act_pred_img):
            st.image(act_pred_img, use_container_width=True)
        if os.path.exists(res_img):
            st.image(res_img, use_container_width=True)

    with tab3:
        st.subheader("📜 27-Rule Active Firing Inspector")
        st.write("Inspect which rules in the 27-rule knowledge base are activated by the current ambient operating state:")
        
        mam_firings = mamdani_fis.get_firing_strengths(input_sample)
        sug_firings = sugeno_fis.get_firing_and_consequents(input_sample)

        active_list = []
        for i in range(len(mam_firings)):
            antecedent, m_out, m_w = mam_firings[i]
            _, s_w, s_wn, s_z, params = sug_firings[i]
            if m_w > 0.001 or s_w > 0.001:
                active_list.append({
                    'Rule #': i + 1,
                    'AT Term': antecedent[0],
                    'AP Term': antecedent[1],
                    'RH Term': antecedent[2],
                    'Mamdani Firing (w_i)': round(m_w, 3),
                    'Mamdani Term': m_out,
                    'Sugeno Firing (w_i)': round(s_w, 3),
                    'Normalized Weight (w_norm)': round(s_wn, 3),
                    'Sugeno Hyperplane Output (z_i)': round(s_z, 2)
                })

        active_df = pd.DataFrame(active_list)
        st.write(f"**Currently Active Rules:** {len(active_df)} of 27 rules")
        st.dataframe(active_df, use_container_width=True)

    with tab4:
        st.subheader("📈 Three-Dimensional Control Surfaces")
        col_s1, col_s2 = st.columns(2)
        s1 = os.path.join(FIG_DIR, 'surface_mamdani_at_ap.png')
        s2 = os.path.join(FIG_DIR, 'surface_mamdani_at_rh.png')
        s3 = os.path.join(FIG_DIR, 'surface_sugeno_at_ap.png')
        s4 = os.path.join(FIG_DIR, 'surface_sugeno_at_rh.png')
        with col_s1:
            if os.path.exists(s1):
                st.image(s1, caption="Mamdani: AT & AP vs PE")
            if os.path.exists(s2):
                st.image(s2, caption="Mamdani: AT & RH vs PE")
        with col_s2:
            if os.path.exists(s3):
                st.image(s3, caption="Sugeno: AT & AP vs PE")
            if os.path.exists(s4):
                st.image(s4, caption="Sugeno: AT & RH vs PE")

    with tab5:
        st.subheader("🏛️ Complete Fuzzy Inference System Architecture")
        arch_img_path = os.path.join(FIG_DIR, 'system_architecture.png')
        if os.path.exists(arch_img_path):
            st.image(arch_img_path, caption="Combined Cycle Power Plant Fuzzy Inference Pipeline Architecture", use_container_width=True)
        st.markdown("""
        **Pipeline Architectural Stages:**
        1. **Crisp Meteorological Sensing:** Ambient air temperature ($AT$), barometric pressure ($AP$), and relative humidity ($RH$).
        2. **Fuzzification:** Partitioning into Low, Medium, and High linguistic terms using boundary-preserving trapezoids and center triangles.
        3. **Rule Base:** Complete 27 IF-THEN rules capturing Brayton and Rankine cycle thermodynamics.
        4. **Mamdani Pipeline:** Minimum T-norm $\\to$ Min Clipping Implication $\\to$ Max Aggregation $\\to$ Centroid Defuzzification.
        5. **Sugeno Pipeline:** Product T-norm $\\to$ Linear Affine Consequent Evaluation $\\to$ Weighted Average Defuzzification.
        """)

# ---------------------------------------------------------------------------
# CLI Commands and Entry Point
# ---------------------------------------------------------------------------
def run_single_prediction(at_val, ap_val, rh_val):
    """Run real-time inference on a specific operating point."""
    print(f"\nEvaluating operating point: AT={at_val}°C, AP={ap_val} hPa, RH={rh_val}%")
    _, train_df, _ = load_and_preprocess_dataset(DATA_DIR)
    X_train = train_df[['AT', 'AP', 'RH']].values
    y_train = train_df['PE'].values
    m_fis = MamdaniFIS().fit(X_train, y_train)
    s_fis = SugenoFIS().fit(X_train, y_train)
    sample = np.array([at_val, ap_val, rh_val])
    pred_m = m_fis.predict(sample)
    pred_s = s_fis.predict(sample)
    print("="*55)
    print(f"  -> Mamdani FIS Prediction : {pred_m:.2f} MW")
    print(f"  -> Sugeno FIS Prediction  : {pred_s:.2f} MW")
    print(f"  -> Absolute Difference    : {abs(pred_m - pred_s):.2f} MW")
    print("="*55 + "\n")

def main():
    """Main CLI router and argument handler."""
    # If invoked directly via `streamlit run`
    try:
        from streamlit.runtime import exists as streamlit_runtime_exists
        if streamlit_runtime_exists():
            run_streamlit_app()
            return
    except ImportError:
        pass

    import subprocess
    parser = argparse.ArgumentParser(
        description="CCPP Mamdani and Sugeno Fuzzy Logic Inference Suite (BİM466)"
    )
    parser.add_argument('--web', action='store_true', help="Launch interactive Streamlit web dashboard")
    parser.add_argument('--predict', action='store_true', help="Run single-point CLI prediction")
    parser.add_argument('--at', type=float, default=15.0, help="Ambient Temperature in °C (default: 15.0)")
    parser.add_argument('--ap', type=float, default=1013.25, help="Ambient Pressure in hPa (default: 1013.25)")
    parser.add_argument('--rh', type=float, default=60.0, help="Relative Humidity in % (default: 60.0)")

    args, unknown = parser.parse_known_args()

    if args.web:
        cmd = [sys.executable, "-m", "streamlit", "run", os.path.abspath(__file__)] + unknown
        subprocess.run(cmd)
    elif args.predict:
        run_single_prediction(args.at, args.ap, args.rh)
    else:
        run_pipeline()

if __name__ == '__main__':
    main()
