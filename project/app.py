"""
BİM466 Fuzzy Logic Course Project
Dataset Based Comparison of Mamdani and Sugeno Fuzzy Inference Systems
Topic: Combined Cycle Power Plant (CCPP) Electrical Energy Output Prediction
Inputs: Ambient Temperature (AT), Ambient Pressure (AP), Relative Humidity (RH)
Target: Net Hourly Electrical Energy Output (PE)
"""

import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------------------------------------------------------------------
# Directories & Styling Setup
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
FIG_DIR = os.path.join(BASE_DIR, 'figures')
DOCS_DIR = os.path.join(BASE_DIR, 'docs')
for d in [DATA_DIR, FIG_DIR, DOCS_DIR]:
    os.makedirs(d, exist_ok=True)

sns.set_theme(style="whitegrid", font="sans-serif")
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10,
    'axes.titlesize': 12, 'axes.titleweight': 'bold',
    'axes.labelsize': 11, 'axes.labelweight': 'bold',
    'figure.titlesize': 13, 'figure.titleweight': 'bold', 'figure.dpi': 300
})

# ---------------------------------------------------------------------------
# Fuzzy Membership Functions & Configurations
# ---------------------------------------------------------------------------
def trimf(x, a, b, c):
    """Piecewise linear triangular membership function."""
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
    """Piecewise linear trapezoidal membership function with shoulder support."""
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
    return trapmf(x, *params) if mf_type == 'trap' else trimf(x, *params)

MF_CONFIG = {
    'AT': {
        'universe': (0.0, 40.0), 'unit': '°C',
        'terms': {'Low': ('trap', [0.0, 0.0, 12.0, 18.0]),
                  'Medium': ('tri', [12.0, 20.3, 28.0]),
                  'High': ('trap', [20.3, 28.0, 40.0, 40.0])}
    },
    'AP': {
        'universe': (990.0, 1035.0), 'unit': 'hPa / mbar',
        'terms': {'Low': ('trap', [990.0, 990.0, 1008.0, 1013.0]),
                  'Medium': ('tri', [1008.0, 1013.0, 1018.0]),
                  'High': ('trap', [1013.0, 1018.0, 1035.0, 1035.0])}
    },
    'RH': {
        'universe': (25.0, 100.0), 'unit': '%',
        'terms': {'Low': ('trap', [25.0, 25.0, 55.0, 75.0]),
                  'Medium': ('tri', [55.0, 75.0, 88.0]),
                  'High': ('trap', [75.0, 88.0, 100.0, 100.0])}
    },
    'PE': {
        'universe': (415.0, 505.0), 'unit': 'MW',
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
            'Extremely Low': 424.0, 'Very Low': 437.0, 'Low': 448.0, 'Medium': 459.0,
            'High': 470.0, 'Very High': 481.0, 'Extremely High': 494.0
        }
    }
}
LINGUISTIC_TERMS = ['Low', 'Medium', 'High']
RULE_GRID = [(at, ap, rh) for at in LINGUISTIC_TERMS for ap in LINGUISTIC_TERMS for rh in LINGUISTIC_TERMS]

# ---------------------------------------------------------------------------
# Data Handling & Outlier Quality Auditing
# ---------------------------------------------------------------------------
def compute_data_quality_report(df, data_dir=DATA_DIR):
    """Examine missing values, types, and Tukey IQR outliers."""
    records = []
    for col in ['AT', 'AP', 'RH', 'PE']:
        s = df[col]
        q1, q2, q3 = float(s.quantile(0.25)), float(s.quantile(0.50)), float(s.quantile(0.75))
        iqr = q3 - q1
        lf, uf = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outliers = s[(s < lf) | (s > uf)]
        records.append({
            'Variable': col, 'Data Type': str(s.dtype),
            'Missing Count': int(s.isnull().sum()), 'Missing Pct (%)': round(s.isnull().mean() * 100, 2),
            'Min': round(float(s.min()), 2), 'Q1 (25%)': round(q1, 2), 'Median (50%)': round(q2, 2),
            'Q3 (75%)': round(q3, 2), 'Max': round(float(s.max()), 2), 'IQR': round(iqr, 2),
            'Lower Bound': round(lf, 2), 'Upper Bound': round(uf, 2),
            'Outlier Count': int(len(outliers)), 'Outlier Pct (%)': round(len(outliers) / len(df) * 100, 2)
        })
    quality_df = pd.DataFrame(records)
    quality_df.to_csv(os.path.join(data_dir, 'outlier_analysis.csv'), index=False)
    return quality_df

def load_and_preprocess_dataset(data_dir=DATA_DIR):
    """Load or fetch UCI CCPP dataset, preprocess, and partition 70% train / 30% test."""
    raw_p = os.path.join(data_dir, 'ccpp_raw.csv')
    train_p = os.path.join(data_dir, 'train.csv')
    test_p = os.path.join(data_dir, 'test.csv')

    if not (os.path.exists(raw_p) and os.path.exists(train_p) and os.path.exists(test_p)):
        from ucimlrepo import fetch_ucirepo
        ccpp = fetch_ucirepo(id=294)
        raw_df = pd.concat([ccpp.data.features, ccpp.data.targets], axis=1)
        raw_df.to_csv(raw_p, index=False)
        prep_df = raw_df[['AT', 'AP', 'RH', 'PE']].dropna()
        prep_df.to_csv(os.path.join(data_dir, 'ccpp_preprocessed.csv'), index=False)
        train_df, test_df = train_test_split(prep_df, test_size=0.30, random_state=42)
        train_df.to_csv(train_p, index=False)
        test_df.to_csv(test_p, index=False)
    else:
        raw_df, train_df, test_df = pd.read_csv(raw_p), pd.read_csv(train_p), pd.read_csv(test_p)

    train_df.describe().T[['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']].to_csv(
        os.path.join(data_dir, 'summary_stats.csv')
    )
    compute_data_quality_report(train_df, data_dir)
    return raw_df, train_df, test_df

# ---------------------------------------------------------------------------
# Mamdani Fuzzy Inference System
# ---------------------------------------------------------------------------
class MamdaniFIS:
    """27-rule Mamdani FIS: Min T-Norm, Min Implication, Max Aggregation, Centroid Defuzz."""
    def __init__(self, mf_config=MF_CONFIG):
        self.mf_config = mf_config
        self.rules = RULE_GRID
        self.output_terms = list(mf_config['PE']['terms'].keys())
        self.rule_consequents = []
        self.y_grid = np.linspace(mf_config['PE']['universe'][0], mf_config['PE']['universe'][1], 500)
        self.out_mf_grid = np.array([eval_mf(self.y_grid, *mf_config['PE']['terms'][t]) for t in self.output_terms])

    def _compute_rule_activations(self, X, t_norm='min'):
        X = np.asarray(X)
        W = np.zeros((len(X), len(self.rules)))
        for r_idx, (at, ap, rh) in enumerate(self.rules):
            m_at = eval_mf(X[:, 0], *self.mf_config['AT']['terms'][at])
            m_ap = eval_mf(X[:, 1], *self.mf_config['AP']['terms'][ap])
            m_rh = eval_mf(X[:, 2], *self.mf_config['RH']['terms'][rh])
            W[:, r_idx] = np.minimum(m_at, np.minimum(m_ap, m_rh)) if t_norm == 'min' else m_at * m_ap * m_rh
        return W

    def fit(self, X_train, y_train):
        W = self._compute_rule_activations(X_train, t_norm='min')
        centers = self.mf_config['PE']['centers']
        self.rule_consequents = []
        for r_idx in range(len(self.rules)):
            w = W[:, r_idx]
            w_pe = np.average(y_train, weights=w) if np.sum(w) > 0 else np.mean(y_train)
            self.rule_consequents.append(min(centers.keys(), key=lambda t: abs(centers[t] - w_pe)))
        return self

    def predict(self, X):
        X = np.asarray(X)
        single = (X.ndim == 1)
        if single: X = X.reshape(1, -1)

        W = self._compute_rule_activations(X, t_norm='min')
        t2idx = {term: i for i, term in enumerate(self.output_terms)}
        alpha = np.zeros((len(X), len(self.output_terms)))
        for r_idx, out_t in enumerate(self.rule_consequents):
            d_idx = t2idx[out_t]
            alpha[:, d_idx] = np.maximum(alpha[:, d_idx], W[:, r_idx])

        clipped = np.minimum(alpha[:, :, None], self.out_mf_grid[None, :, :])
        aggregated = np.max(clipped, axis=1)
        num = np.sum(aggregated * self.y_grid, axis=1)
        den = np.sum(aggregated, axis=1)
        preds = np.where(den > 1e-9, num / den, np.mean(self.mf_config['PE']['universe']))
        return float(preds[0]) if single else preds

# ---------------------------------------------------------------------------
# Sugeno (TSK) Fuzzy Inference System
# ---------------------------------------------------------------------------
class SugenoFIS:
    """First-order TSK FIS: Product T-Norm, Affine Linear Consequents via Ridge, Weighted Average."""
    def __init__(self, mf_config=MF_CONFIG):
        self.mf_config = mf_config
        self.rules = RULE_GRID
        self.linear_model = Ridge(alpha=0.8, fit_intercept=False)
        self.consequent_params = np.zeros((len(self.rules), 4))

    def _compute_normalized_weights(self, X):
        X = np.asarray(X)
        W = np.zeros((len(X), len(self.rules)))
        for r_idx, (at, ap, rh) in enumerate(self.rules):
            m_at = eval_mf(X[:, 0], *self.mf_config['AT']['terms'][at])
            m_ap = eval_mf(X[:, 1], *self.mf_config['AP']['terms'][ap])
            m_rh = eval_mf(X[:, 2], *self.mf_config['RH']['terms'][rh])
            W[:, r_idx] = m_at * m_ap * m_rh
        sum_w = np.sum(W, axis=1, keepdims=True)
        sum_w[sum_w == 0] = 1e-9
        return W, W / sum_w

    def _build_feature_matrix(self, X, W_norm):
        Phi = np.zeros((len(X), len(self.rules) * 4))
        for r_idx in range(len(self.rules)):
            w = W_norm[:, r_idx:r_idx+1]
            Phi[:, r_idx*4:(r_idx+1)*4] = np.hstack([w * X[:, 0:1], w * X[:, 1:2], w * X[:, 2:3], w])
        return Phi

    def fit(self, X_train, y_train):
        _, W_norm = self._compute_normalized_weights(X_train)
        Phi = self._build_feature_matrix(X_train, W_norm)
        self.linear_model.fit(Phi, y_train)
        self.consequent_params = self.linear_model.coef_.reshape((len(self.rules), 4))
        return self

    def predict(self, X):
        X = np.asarray(X)
        single = (X.ndim == 1)
        if single: X = X.reshape(1, -1)
        W, W_norm = self._compute_normalized_weights(X)
        Phi = self._build_feature_matrix(X, W_norm)
        raw_preds = self.linear_model.predict(Phi)
        w_sums = np.sum(W, axis=1)
        fallback = np.mean(self.mf_config['PE']['universe'])
        preds = np.where(w_sums > 1e-9, raw_preds, fallback)
        return float(preds[0]) if single else preds

# ---------------------------------------------------------------------------
# Visualizations & Publication Figures
# ---------------------------------------------------------------------------
def generate_architecture_diagram(fig_dir=FIG_DIR):
    """Generate System Architecture Block Diagram."""
    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=300)
    ax.set_xlim(0, 12); ax.set_ylim(0, 7); ax.axis('off')

    boxes = [
        (0.5, 2.6, 1.8, 1.5, "Input Sensors", "AT (0-40°C)\nAP (990-1035 hPa)\nRH (25-102%)", '#1f77b4'),
        (2.8, 2.6, 1.8, 1.5, "Fuzzifier", "3 Linguistic Terms\nLow, Medium, High\nTrap/Tri MFs", '#ff7f0e'),
        (5.1, 4.8, 2.0, 1.3, "Rule Base", "27 Rules (3x3x3)\nThermodynamic\nDomain Logic", '#2ca02c'),
        (5.1, 2.8, 2.4, 1.4, "Mamdani Engine", "Min Implication (Clip)\nMax Aggregation\n7 Linguistic Output Sets", '#9467bd'),
        (5.1, 0.7, 2.4, 1.5, "Sugeno (TSK) Engine", "Product T-Norm\n1st-Order Linear Hyperplanes\nz_i = p·AT + q·AP + r·RH + s", '#d62728'),
        (8.0, 2.8, 1.8, 1.4, "Centroid Defuzz", "Center of Gravity (COG)\n∫ y·μ(y) dy / ∫ μ(y) dy", '#9467bd'),
        (8.0, 0.7, 1.8, 1.5, "Weighted Average", "Normalized Aggregation\nΣ (w_i · z_i) / Σ w_i", '#d62728'),
        (10.2, 1.7, 1.5, 2.3, "Evaluation", "MAE, RMSE, R²\nLatency Profiling\nResidual Analysis\n10-Sample Check", '#17becf')
    ]
    for x, y, w, h, t, st, c in boxes:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15", fc=c, ec='black', lw=1.5, alpha=0.9)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h*0.65, t, ha='center', va='center', fontsize=11, fontweight='bold', color='white')
        if st: ax.text(x + w/2, y + h*0.32, st, ha='center', va='center', fontsize=8.5, color='white')

    arrows = [
        (2.3, 3.35, 2.8, 3.35, "Crisp Inputs", 0.15), (3.7, 4.1, 5.1, 5.45, "μ Antecedents", 0.15),
        (4.6, 3.35, 5.1, 3.35, None, 0), (6.1, 4.8, 6.1, 4.2, "Rules", 0.15),
        (3.7, 2.6, 5.1, 1.45, None, 0), (6.1, 4.8, 6.1, 2.2, "Antecedents", -0.30),
        (7.5, 3.5, 8.0, 3.5, None, 0), (7.5, 1.45, 8.0, 1.45, None, 0),
        (9.8, 3.5, 10.2, 2.9, "y_Mam", 0.15), (9.8, 1.45, 10.2, 2.0, "y_Sug", 0.15)
    ]
    for x1, y1, x2, y2, lbl, off_y in arrows:
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color='#333333', lw=1.8, shrinkA=3, shrinkB=3))
        if lbl: ax.text((x1+x2)/2, (y1+y2)/2 + off_y, lbl, ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#333333')

    ax.text(6, 6.6, "Combined Cycle Power Plant (CCPP) Fuzzy Inference System Architecture",
            ha='center', va='center', fontsize=14, fontweight='bold', color='#14325a')
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'system_architecture.png'), bbox_inches='tight')
    plt.close(fig)

def generate_all_figures(train_df, test_df, mamdani_fis, sugeno_fis, y_test, y_pred_mamdani, y_pred_sugeno, fig_dir=FIG_DIR):
    """Generate all publication-grade figures in unified, modular routines."""
    print("Generating enhanced publication figures...")
    generate_architecture_diagram(fig_dir)

    c_mam, c_sug, c_acc = '#2b5c8f', '#d95f02', '#2ca02c'

    # 1. Feature Distributions
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    dist_cfg = [('AT', c_mam, 'Ambient Temperature (AT) Density Distribution', 'AT (°C)'),
                ('AP', c_acc, 'Ambient Pressure (AP) Density Distribution', 'AP (hPa)'),
                ('RH', c_sug, 'Relative Humidity (RH) Density Distribution', 'RH (%)'),
                ('PE', '#7570b3', 'Electrical Energy Output (PE) Density Distribution', 'PE (MW)')]
    for ax, (col, color, title, xlab) in zip(axes.flat, dist_cfg):
        sns.histplot(train_df[col], kde=True, color=color, ax=ax, bins=35, stat='density', alpha=0.6)
        ax.set(title=title, xlabel=xlab)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'feature_distributions.png'))
    plt.close(fig)

    # 2. Correlation Matrix
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(train_df[['AT', 'AP', 'RH', 'PE']].corr(), annot=True, cmap='vlag', fmt='.3f', ax=ax,
                linewidths=1.2, vmin=-1.0, vmax=1.0, annot_kws={"size": 11, "weight": "bold"})
    ax.set_title('Pearson Correlation Matrix (Training Set: N = 6,697)')
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'correlation_heatmap.png'))
    plt.close(fig)

    # 3. Input Membership Functions
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.5), sharey=True)
    mf_cols = {'Low': '#2b5c8f', 'Medium': '#e7298a', 'High': '#2ca02c'}
    for ax, var, title, unit in zip(axes, ['AT', 'AP', 'RH'],
                                   ['Ambient Temperature (AT) Antecedent Fuzzy Sets',
                                    'Ambient Pressure (AP) Antecedent Fuzzy Sets',
                                    'Relative Humidity (RH) Antecedent Fuzzy Sets'], ['°C', 'hPa', '%']):
        u_min, u_max = MF_CONFIG[var]['universe']
        xs = np.linspace(u_min, u_max, 600)
        for term, (m_type, params) in MF_CONFIG[var]['terms'].items():
            ys = eval_mf(xs, m_type, params)
            ax.plot(xs, ys, label=term, color=mf_cols[term], linewidth=2.5)
            ax.fill_between(xs, 0, ys, color=mf_cols[term], alpha=0.12)
        ax.set(title=title, xlabel=f'{var} ({unit})', ylabel='Grade μ', ylim=(-0.02, 1.05))
        ax.grid(True, linestyle='--', alpha=0.5); ax.legend(loc='center right', frameon=True)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'mf_inputs.png'))
    plt.close(fig)

    # 4. Output Membership Functions (Mamdani - 7 Terms)
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    out_colors = {'Extremely Low': '#49006a', 'Very Low': '#7a0177', 'Low': '#ae017e', 'Medium': '#dd3497',
                  'High': '#f768a1', 'Very High': '#fa9fb5', 'Extremely High': '#2ca02c'}
    u_min, u_max = MF_CONFIG['PE']['universe']
    xs = np.linspace(u_min, u_max, 600)
    for term, (m_type, params) in MF_CONFIG['PE']['terms'].items():
        ys = eval_mf(xs, m_type, params)
        ax.plot(xs, ys, label=term, color=out_colors[term], linewidth=2.4)
        ax.fill_between(xs, 0, ys, color=out_colors[term], alpha=0.10)
    ax.set(title='Mamdani Output Electrical Energy (PE) 7-Term Membership Functions', xlabel='PE (MW)', ylabel='Grade μ', ylim=(-0.02, 1.05))
    ax.grid(True, linestyle='--', alpha=0.5); ax.legend(loc='upper right', frameon=True, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'mf_output_mamdani.png'))
    plt.close(fig)

    # 5. 3D Control Surfaces Helper
    def save_surface_plot(Xm, Ym, Zm, title, xlab, ylab, cmap, out_name):
        fig = plt.figure(figsize=(9.5, 7.5))
        ax = fig.add_subplot(111, projection='3d')
        surf = ax.plot_surface(Xm, Ym, Zm, cmap=cmap, edgecolor='none', alpha=0.88)
        ax.contour(Xm, Ym, Zm, zdir='z', offset=410, cmap=cmap, linewidths=1.5)
        ax.set_zlim(410, 500); ax.view_init(elev=26, azim=-128)
        ax.set_title(title, pad=18)
        ax.set_xlabel(xlab, labelpad=10); ax.set_ylabel(ylab, labelpad=10); ax.set_zlabel('Output PE (MW)', labelpad=10)
        fig.colorbar(surf, ax=ax, shrink=0.55, aspect=12, label='Predicted PE (MW)')
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, out_name))
        plt.close(fig)

    m_rh, m_ap = train_df['RH'].mean(), train_df['AP'].mean()
    at_g, ap_g, rh_g = np.linspace(5.0, 35.0, 45), np.linspace(995.0, 1030.0, 45), np.linspace(30.0, 100.0, 45)

    AT1, AP1 = np.meshgrid(at_g, ap_g)
    X_s1 = np.column_stack([AT1.ravel(), AP1.ravel(), np.full(AT1.size, m_rh)])
    save_surface_plot(AT1, AP1, mamdani_fis.predict(X_s1).reshape(AT1.shape),
                      f'Mamdani Control Surface: AT & AP vs PE (RH = {m_rh:.1f}%)',
                      'Ambient Temp AT (°C)', 'Ambient Pressure AP (hPa)', 'viridis', 'surface_mamdani_at_ap.png')
    save_surface_plot(AT1, AP1, sugeno_fis.predict(X_s1).reshape(AT1.shape),
                      f'Sugeno Control Surface: AT & AP vs PE (RH = {m_rh:.1f}%)',
                      'Ambient Temp AT (°C)', 'Ambient Pressure AP (hPa)', 'plasma', 'surface_sugeno_at_ap.png')

    AT2, RH2 = np.meshgrid(at_g, rh_g)
    X_s2 = np.column_stack([AT2.ravel(), np.full(AT2.size, m_ap), RH2.ravel()])
    save_surface_plot(AT2, RH2, mamdani_fis.predict(X_s2).reshape(AT2.shape),
                      f'Mamdani Control Surface: AT & RH vs PE (AP = {m_ap:.1f} hPa)',
                      'Ambient Temp AT (°C)', 'Relative Humidity RH (%)', 'viridis', 'surface_mamdani_at_rh.png')
    save_surface_plot(AT2, RH2, sugeno_fis.predict(X_s2).reshape(AT2.shape),
                      f'Sugeno Control Surface: AT & RH vs PE (AP = {m_ap:.1f} hPa)',
                      'Ambient Temp AT (°C)', 'Relative Humidity RH (%)', 'plasma', 'surface_sugeno_at_rh.png')

    # 6. Actual vs Predicted Plots
    r2_m, rmse_m, mae_m = r2_score(y_test, y_pred_mamdani), np.sqrt(mean_squared_error(y_test, y_pred_mamdani)), mean_absolute_error(y_test, y_pred_mamdani)
    r2_s, rmse_s, mae_s = r2_score(y_test, y_pred_sugeno), np.sqrt(mean_squared_error(y_test, y_pred_sugeno)), mean_absolute_error(y_test, y_pred_sugeno)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 6.2))
    lims = [min(y_test.min(), min(y_pred_mamdani.min(), y_pred_sugeno.min())) - 2,
            max(y_test.max(), max(y_pred_mamdani.max(), y_pred_sugeno.max())) + 2]
    for ax, y_p, name, r2_v, rmse_v, mae_v, c in [
        (ax1, y_pred_mamdani, 'Mamdani FIS', r2_m, rmse_m, mae_m, c_mam),
        (ax2, y_pred_sugeno, 'Sugeno FIS', r2_s, rmse_s, mae_s, c_sug)
    ]:
        ax.scatter(y_test, y_p, color=c, alpha=0.35, s=20, edgecolors='none', label='Test Observations')
        ax.plot(lims, lims, color='#e41a1c', linestyle='--', linewidth=2.2, label='Ideal Identity (y=x)')
        ax.set(title=f'{name}: Actual vs. Predicted PE\n$R^2 = {r2_v:.4f}$, RMSE = {rmse_v:.2f} MW, MAE = {mae_v:.2f} MW',
               xlabel='Actual Electrical Output PE (MW)', ylabel='Predicted Electrical Output PE (MW)', xlim=lims, ylim=lims)
        ax.grid(True, linestyle='--', alpha=0.5); ax.legend(loc='upper left', frameon=True)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'actual_vs_predicted.png'))
    plt.close(fig)

    # 7. Residual Error Plots
    res_m, res_s = y_test - y_pred_mamdani, y_test - y_pred_sugeno
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5))
    for (ax_sc, ax_h), y_p, res, name, c in [
        ((axes[0, 0], axes[0, 1]), y_pred_mamdani, res_m, 'Mamdani FIS', c_mam),
        ((axes[1, 0], axes[1, 1]), y_pred_sugeno, res_s, 'Sugeno FIS', c_sug)
    ]:
        ax_sc.scatter(y_p, res, color=c, alpha=0.35, s=18)
        ax_sc.axhline(0, color='#e41a1c', linestyle='--', linewidth=2.0)
        ax_sc.set(title=f'{name}: Residuals vs. Predicted Values', xlabel='Predicted PE (MW)', ylabel='Residual Error (MW)')
        ax_sc.grid(True, linestyle='--', alpha=0.5)

        sns.histplot(res, kde=True, color=c, ax=ax_h, bins=40, stat='density')
        ax_h.set(title=f'{name} Residual Distribution (μ = {res.mean():.2f}, σ = {res.std():.2f} MW)', xlabel='Residual Error (MW)')
        ax_h.grid(True, linestyle='--', alpha=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'residual_plots.png'))
    plt.close(fig)

    # 8. Metrics Comparison Bar Chart
    fig, (ax_b1, ax_b2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    m_names = ['MAE (MW)', 'RMSE (MW)']
    x_idx, width = np.arange(len(m_names)), 0.35
    b1 = ax_b1.bar(x_idx - width/2, [mae_m, rmse_m], width, label='Mamdani FIS', color=c_mam)
    b2 = ax_b1.bar(x_idx + width/2, [mae_s, rmse_s], width, label='Sugeno FIS', color=c_sug)
    ax_b1.set(title='Error Metrics Comparison (MAE & RMSE)', ylabel='Error (MW) - Lower is Better', xticks=x_idx)
    ax_b1.set_xticklabels(m_names, fontweight='bold'); ax_b1.legend()
    ax_b1.bar_label(b1, fmt='%.2f', padding=3); ax_b1.bar_label(b2, fmt='%.2f', padding=3)

    br1 = ax_b2.bar([-width/2], [r2_m], width, label='Mamdani FIS', color=c_mam)
    br2 = ax_b2.bar([+width/2], [r2_s], width, label='Sugeno FIS', color=c_sug)
    ax_b2.set(title='Coefficient of Determination (R² Score)', ylabel='R² Score - Higher is Better', xticks=[0], ylim=(0, 1.05))
    ax_b2.set_xticklabels(['R² Score'], fontweight='bold'); ax_b2.legend()
    ax_b2.bar_label(br1, fmt='%.4f', padding=3); ax_b2.bar_label(br2, fmt='%.4f', padding=3)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'metrics_comparison.png'))
    plt.close(fig)
    print("Enhanced figures successfully created in", fig_dir)

# ---------------------------------------------------------------------------
# Core Pipeline Execution and Model Evaluation
# ---------------------------------------------------------------------------
def run_pipeline():
    """Execute complete end-to-end training and evaluation pipeline."""
    _, train_df, test_df = load_and_preprocess_dataset(DATA_DIR)

    print("\n" + "="*65 + "\nDATA QUALITY & OUTLIER INSPECTION (TRAINING SET: N = 6,697)\n" + "="*65)
    quality_df = pd.read_csv(os.path.join(DATA_DIR, 'outlier_analysis.csv'))
    print(quality_df[['Variable', 'Data Type', 'Missing Count', 'Lower Bound', 'Upper Bound', 'Outlier Count', 'Outlier Pct (%)']].to_string(index=False))

    X_train, y_train = train_df[['AT', 'AP', 'RH']].values, train_df['PE'].values
    X_test, y_test = test_df[['AT', 'AP', 'RH']].values, test_df['PE'].values

    print("\n--- Training Mamdani FIS (7 Output Linguistic Sets) ---")
    mamdani_fis = MamdaniFIS().fit(X_train, y_train)

    print("--- Training Sugeno FIS (First-Order Affine Consequents) ---")
    sugeno_fis = SugenoFIS().fit(X_train, y_train)

    # Benchmark inference execution times using 100 repeated runs with warm-up
    _ = mamdani_fis.predict(X_test[:10])  # Warm-up
    _ = sugeno_fis.predict(X_test[:10])   # Warm-up

    n_runs = 100
    m_times, s_times = [], []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        y_pred_mamdani = mamdani_fis.predict(X_test)
        m_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        y_pred_sugeno = sugeno_fis.predict(X_test)
        s_times.append(time.perf_counter() - t0)

    mamdani_total_time = float(np.mean(m_times))
    mamdani_time_per_sample = (mamdani_total_time / len(X_test)) * 1000.0

    sugeno_total_time = float(np.mean(s_times))
    sugeno_time_per_sample = (sugeno_total_time / len(X_test)) * 1000.0

    mae_m = mean_absolute_error(y_test, y_pred_mamdani)
    rmse_m = np.sqrt(mean_squared_error(y_test, y_pred_mamdani))
    r2_m = r2_score(y_test, y_pred_mamdani)

    mae_s = mean_absolute_error(y_test, y_pred_sugeno)
    rmse_s = np.sqrt(mean_squared_error(y_test, y_pred_sugeno))
    r2_s = r2_score(y_test, y_pred_sugeno)

    summary_df = pd.DataFrame({
        'Evaluation Metric': ['MAE', 'RMSE', 'R squared', 'Average Execution Time'],
        'Mamdani': [f"{mae_m:.4f} MW", f"{rmse_m:.4f} MW", f"{r2_m:.4f}", f"{mamdani_time_per_sample:.4f} ms/sample"],
        'Sugeno': [f"{mae_s:.4f} MW", f"{rmse_s:.4f} MW", f"{r2_s:.4f}", f"{sugeno_time_per_sample:.4f} ms/sample"]
    })
    summary_df.to_csv(os.path.join(DATA_DIR, 'evaluation_summary.csv'), index=False)

    print("\n" + "="*65 + "\nMAMDANI VS. SUGENO PERFORMANCE EVALUATION SUMMARY\n" + "="*65)
    print(summary_df.to_string(index=False))
    print("="*65)

    # 10 Representative test samples
    samples_df = pd.DataFrame([{
        'Sample': i + 1, 'AT (°C)': round(X_test[idx, 0], 2), 'AP (hPa)': round(X_test[idx, 1], 2), 'RH (%)': round(X_test[idx, 2], 2),
        'Actual PE (MW)': round(y_test[idx], 2),
        'Mamdani Pred (MW)': round(y_pred_mamdani[idx], 2), 'Mamdani Error': round(y_pred_mamdani[idx] - y_test[idx], 2),
        'Sugeno Pred (MW)': round(y_pred_sugeno[idx], 2), 'Sugeno Error': round(y_pred_sugeno[idx] - y_test[idx], 2)
    } for i, idx in enumerate(np.linspace(0, len(X_test) - 1, 10, dtype=int))])
    samples_df.to_csv(os.path.join(DATA_DIR, 'sample_comparison_10.csv'), index=False)

    # 27 Rules Table
    rules_df = pd.DataFrame([{
        'Rule No': r_idx + 1, 'AT': at, 'AP': ap, 'RH': rh,
        'Mamdani Consequent (PE)': mamdani_fis.rule_consequents[r_idx],
        'Sugeno Consequent Linear Equation': f"{p:+.3f}*AT {q:+.3f}*AP {r:+.3f}*RH {s:+.2f}",
        'p': round(p, 4), 'q': round(q, 4), 'r': round(r, 4), 's': round(s, 4)
    } for r_idx, ((at, ap, rh), (p, q, r, s)) in enumerate(zip(RULE_GRID, sugeno_fis.consequent_params))])
    rules_df.to_csv(os.path.join(DATA_DIR, 'rules_table_27.csv'), index=False)

    generate_all_figures(train_df, test_df, mamdani_fis, sugeno_fis, y_test, y_pred_mamdani, y_pred_sugeno)
    return mamdani_fis, sugeno_fis, summary_df, samples_df, rules_df

# ---------------------------------------------------------------------------
# CLI Commands and Entry Point
# ---------------------------------------------------------------------------
def run_single_prediction(at_val, ap_val, rh_val):
    """Run real-time inference on a specific operating point."""
    print(f"\nEvaluating operating point: AT={at_val}°C, AP={ap_val} hPa, RH={rh_val}%")
    _, train_df, _ = load_and_preprocess_dataset(DATA_DIR)
    m_fis = MamdaniFIS().fit(train_df[['AT', 'AP', 'RH']].values, train_df['PE'].values)
    s_fis = SugenoFIS().fit(train_df[['AT', 'AP', 'RH']].values, train_df['PE'].values)
    sample = np.array([at_val, ap_val, rh_val])
    pred_m, pred_s = m_fis.predict(sample), s_fis.predict(sample)
    print("="*55)
    print(f"  -> Mamdani FIS Prediction : {pred_m:.2f} MW")
    print(f"  -> Sugeno FIS Prediction  : {pred_s:.2f} MW")
    print(f"  -> Absolute Difference    : {abs(pred_m - pred_s):.2f} MW")
    print("="*55 + "\n")

def main():
    parser = argparse.ArgumentParser(description="CCPP Mamdani and Sugeno Fuzzy Logic Inference Suite (BİM466)")
    parser.add_argument('--predict', action='store_true', help="Run single-point CLI prediction")
    parser.add_argument('--at', type=float, default=15.0, help="Ambient Temperature in °C (default: 15.0)")
    parser.add_argument('--ap', type=float, default=1013.25, help="Ambient Pressure in hPa (default: 1013.25)")
    parser.add_argument('--rh', type=float, default=60.0, help="Relative Humidity in % (default: 60.0)")
    args = parser.parse_args()

    if args.predict:
        run_single_prediction(args.at, args.ap, args.rh)
    else:
        run_pipeline()

if __name__ == '__main__':
    main()
