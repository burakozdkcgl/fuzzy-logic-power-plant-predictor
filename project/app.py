"""
BİM466 Fuzzy Logic Course Project - Topic 13: CCPP Energy Output Prediction
Dataset: UCI Combined Cycle Power Plant (ID 294)
Inputs: AT (°C), AP (hPa), RH (%) | Target: PE (MW)
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from sklearn.model_selection import train_test_split
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR, FIG_DIR = BASE_DIR / 'data', BASE_DIR / 'figures'
DATA_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10,
    'axes.titlesize': 12, 'axes.titleweight': 'bold',
    'axes.labelsize': 11, 'axes.labelweight': 'bold', 'figure.dpi': 300
})

INPUT_COLS, TARGET_COL = ['AT', 'AP', 'RH'], 'PE'
TERMS = ['Low', 'Medium', 'High']
RULE_GRID = [(at, ap, rh) for at in TERMS for ap in TERMS for rh in TERMS]


def eval_mf(x, mf_type, params):
    """Evaluate triangular (a,b,c) or trapezoidal (a,b,c,d) membership function."""
    x = np.asarray(x, dtype=float)
    a, b, c, d = (params[0], params[1], params[1], params[2]) if mf_type == 'tri' else params
    left = np.ones_like(x) if b == a else np.where(x <= b, (x - a) / (b - a), 1.0)
    right = np.ones_like(x) if d == c else np.where(x >= c, (d - x) / (d - c), 1.0)
    return np.clip(np.minimum(left, right), 0.0, 1.0)


def build_mf_config(train_df):
    """Derive input/output universes and MF parameters strictly from training data."""
    cfg = {}
    for col, unit, cap in [('AT', '°C', None), ('AP', 'hPa', None), ('RH', '%', 100.0)]:
        s = train_df[col]
        u_min, u_max = float(np.floor(s.min())), float(np.ceil(s.max()))
        if cap is not None:
            u_max = min(u_max, cap)
        q25, q50, q75 = [float(round(s.quantile(q), 2)) for q in (0.25, 0.50, 0.75)]
        cfg[col] = {
            'universe': (u_min, u_max), 'unit': unit,
            'terms': {
                'Low': ('trap', [u_min, u_min, q25, q50]),
                'Medium': ('tri', [q25, q50, q75]),
                'High': ('trap', [q50, q75, u_max, u_max]),
            }
        }
    pe = train_df[TARGET_COL]
    pe_min, pe_max = float(np.floor(pe.min())), float(np.ceil(pe.max()))
    q = [float(round(pe.quantile(p), 2)) for p in (0.15, 0.35, 0.50, 0.65, 0.85)]
    cfg[TARGET_COL] = {
        'universe': (pe_min, pe_max), 'unit': 'MW',
        'terms': {
            'Very Low': ('trap', [pe_min, pe_min, q[0], q[1]]),
            'Low': ('tri', [q[0], q[1], q[2]]),
            'Medium': ('tri', [q[1], q[2], q[3]]),
            'High': ('tri', [q[2], q[3], q[4]]),
            'Very High': ('trap', [q[3], q[4], pe_max, pe_max]),
        }
    }
    return cfg


def compute_antecedents(X, mf_config):
    """Evaluate 27-rule antecedent firing strengths using min T-norm."""
    W = np.empty((len(X), len(RULE_GRID)))
    for i, (at, ap, rh) in enumerate(RULE_GRID):
        W[:, i] = np.minimum(
            eval_mf(X[:, 0], *mf_config['AT']['terms'][at]),
            np.minimum(eval_mf(X[:, 1], *mf_config['AP']['terms'][ap]),
                       eval_mf(X[:, 2], *mf_config['RH']['terms'][rh]))
        )
    return W


def load_and_preprocess_dataset():
    """Load UCI CCPP (ID 294), audit selected columns, deduplicate, and split 70/30."""
    raw_p = DATA_DIR / 'ccpp_raw.csv'
    if not raw_p.exists():
        from ucimlrepo import fetch_ucirepo
        ccpp = fetch_ucirepo(id=294)
        raw_df = pd.concat([ccpp.data.features, ccpp.data.targets], axis=1)
        raw_df.to_csv(raw_p, index=False)
    else:
        raw_df = pd.read_csv(raw_p)

    selected_df = raw_df[INPUT_COLS + [TARGET_COL]]

    # duplicate count from raw (pre-clean)
    dup_count = int(selected_df.duplicated().sum())
    prep_df = selected_df.dropna().drop_duplicates().reset_index(drop=True)
    prep_df.to_csv(DATA_DIR / 'ccpp_preprocessed.csv', index=False)

    # Split first; MF parameters and statistics are derived strictly
    # from train_df — test data is never used.
    train_df, test_df = train_test_split(prep_df, test_size=0.30, random_state=42)
    train_df = train_df.reset_index(drop=True)
    test_df  = test_df.reset_index(drop=True)
    train_df.to_csv(DATA_DIR / 'train.csv', index=False)
    test_df.to_csv(DATA_DIR / 'test.csv', index=False)
    train_df.describe().T[['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']].to_csv(DATA_DIR / 'summary_stats.csv')

    # Data quality report: missing/type info from raw selected_df;
    # IQR fences and outlier counts from train_df only.
    records = []
    for col in INPUT_COLS + [TARGET_COL]:
        s_raw   = selected_df[col]
        s_train = train_df[col]
        q1, q2, q3 = [float(s_train.quantile(q)) for q in (0.25, 0.50, 0.75)]
        iqr = q3 - q1
        lf, uf = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((s_train < lf) | (s_train > uf)).sum())
        records.append({
            'Variable': col, 'Data Type': str(s_raw.dtype),
            'Missing Count': int(s_raw.isnull().sum()), 'Missing Pct (%)': round(s_raw.isnull().mean() * 100, 2),
            'Duplicate Rows': dup_count, 'Min': round(float(s_train.min()), 2), 'Q1': round(q1, 2),
            'Median': round(q2, 2), 'Q3': round(q3, 2), 'Max': round(float(s_train.max()), 2),
            'IQR': round(iqr, 2), 'Lower Bound': round(lf, 2), 'Upper Bound': round(uf, 2),
            'Outlier Count': n_out, 'Outlier Pct (%)': round(n_out / len(s_train) * 100, 2)
        })
    quality_df = pd.DataFrame(records)
    quality_df.to_csv(DATA_DIR / 'outlier_analysis.csv', index=False)
    return quality_df, train_df, test_df


class MamdaniFIS:
    """27-rule Mamdani FIS: Min T-Norm, Min Implication, Max Aggregation, Centroid Defuzzification."""
    def __init__(self, mf_config):
        self.mf_config = mf_config
        self.output_terms = list(mf_config[TARGET_COL]['terms'].keys())
        self.y_grid = np.linspace(*mf_config[TARGET_COL]['universe'], 500)
        self.out_mf_grid = np.array([eval_mf(self.y_grid, *mf_config[TARGET_COL]['terms'][t]) for t in self.output_terms])
        self.rule_consequents = []

    def fit(self, X_train, y_train):
        W = compute_antecedents(X_train, self.mf_config)
        dominant = np.argmax(W, axis=1)
        centers = {t: float(np.sum(self.y_grid * mf) / np.sum(mf)) for t, mf in zip(self.output_terms, self.out_mf_grid)}
        self.rule_consequents = []
        for r_idx in range(len(RULE_GRID)):
            mask = (dominant == r_idx) & (W[:, r_idx] > 0)
            w_pe = (np.average(y_train[mask], weights=W[mask, r_idx]) if np.any(mask)
                    else np.average(y_train, weights=W[:, r_idx]) if np.sum(W[:, r_idx]) > 0
                    else np.mean(y_train))
            self.rule_consequents.append(min(centers, key=lambda t: abs(centers[t] - w_pe)))
        return self

    def predict(self, X):
        W = compute_antecedents(X, self.mf_config)
        t2idx = {t: i for i, t in enumerate(self.output_terms)}
        alpha = np.zeros((len(X), len(self.output_terms)))
        for r_idx, out_t in enumerate(self.rule_consequents):
            d_idx = t2idx[out_t]
            alpha[:, d_idx] = np.maximum(alpha[:, d_idx], W[:, r_idx])
        agg = np.max(np.minimum(alpha[:, :, None], self.out_mf_grid[None, :, :]), axis=1)
        den = np.sum(agg, axis=1)
        return np.where(den > 1e-9, np.sum(agg * self.y_grid, axis=1) / den, np.mean(self.mf_config[TARGET_COL]['universe']))


class SugenoFIS:
    """First-order TSK FIS: Min T-Norm, RidgeCV Linear Consequents, Weighted Average."""
    def __init__(self, mf_config):
        self.mf_config = mf_config
        self.consequent_params = np.zeros((len(RULE_GRID), 4))
        self.alpha_ = None

    def _weights(self, X):
        W = compute_antecedents(X, self.mf_config)
        sum_w = np.sum(W, axis=1, keepdims=True)
        return np.divide(W, sum_w, out=np.zeros_like(W), where=sum_w > 1e-9), (sum_w[:, 0] > 1e-9)

    def fit(self, X_train, y_train):
        mu, std = X_train.mean(axis=0), X_train.std(axis=0)
        sigma = np.where(std > 1e-9, std, 1.0)
        y_mean = float(y_train.mean())
        W_norm, _ = self._weights(X_train)
        X_aug = np.column_stack([(X_train - mu) / sigma, np.ones(len(X_train))])
        Phi = np.hstack([W_norm[:, r:r + 1] * X_aug for r in range(len(RULE_GRID))])
        model = RidgeCV(alphas=np.logspace(-3, 3, 13), fit_intercept=False).fit(Phi, y_train - y_mean)
        self.alpha_ = float(model.alpha_)
        p_scaled = model.coef_.reshape((len(RULE_GRID), 4))
        coefs = p_scaled[:, :3] / sigma
        self.consequent_params = np.column_stack([coefs, y_mean + p_scaled[:, 3] - coefs @ mu])
        return self

    def predict(self, X):
        W_norm, fired = self._weights(X)
        rule_out = X @ self.consequent_params[:, :3].T + self.consequent_params[:, 3]
        return np.where(fired, np.sum(W_norm * rule_out, axis=1), np.mean(self.mf_config[TARGET_COL]['universe']))


def _save_fig(fig, name, tight_bbox=False):
    # Do not combine tight_layout() with bbox_inches='tight';
    # bbox_inches='tight' already recomputes layout, making tight_layout redundant.
    if tight_bbox:
        fig.savefig(FIG_DIR / name, bbox_inches='tight')
    else:
        fig.tight_layout()
        fig.savefig(FIG_DIR / name)
    plt.close(fig)


def _plot_mfs(ax, cfg, palette, title, xlabel, ncol=1, loc='center right'):
    xs = np.linspace(*cfg['universe'], 600)
    for term, (m_type, params) in cfg['terms'].items():
        ys = eval_mf(xs, m_type, params)
        ax.plot(xs, ys, label=term, color=palette[term], lw=2.2)
        ax.fill_between(xs, 0, ys, color=palette[term], alpha=0.12)
    ax.set(title=title, xlabel=xlabel, ylabel='Membership μ', ylim=(-0.02, 1.05))
    ax.grid(True, ls='--', alpha=0.5)
    ax.legend(loc=loc, frameon=True, ncol=ncol)


def generate_figures(train_df, mf_config, mamdani_fis, sugeno_fis, y_test, y_pred_m, y_pred_s, metrics):
    c_mam, c_sug = '#2b5c8f', '#d95f02'

    # 1. System Architecture Block Diagram
    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=300)
    ax.set_xlim(0, 12); ax.set_ylim(0, 7); ax.axis('off')
    u = {c: mf_config[c]['universe'] for c in INPUT_COLS}
    boxes = [
        (0.5, 2.6, 1.8, 1.5, "Input Sensors", f"AT ({u['AT'][0]:.0f}-{u['AT'][1]:.0f}°C)\nAP ({u['AP'][0]:.0f}-{u['AP'][1]:.0f} hPa)\nRH ({u['RH'][0]:.0f}-{u['RH'][1]:.0f}%)", '#1f77b4'),
        (2.8, 2.6, 1.8, 1.5, "Fuzzifier", "3 Linguistic Terms\nLow, Medium, High\nTrap/Tri MFs", '#ff7f0e'),
        (5.1, 4.8, 2.0, 1.3, "Rule Base", "27 Rules (3x3x3)\nData-Driven\nMamdani & TSK", '#2ca02c'),
        (5.1, 2.8, 2.4, 1.4, "Mamdani Engine", "Min Implication (Clip)\nMax Aggregation\n5 Output Sets", '#9467bd'),
        (5.1, 0.7, 2.4, 1.5, "Sugeno (TSK) Engine", "Min T-Norm\n1st-Order Affine\nz_i = p·AT+q·AP+r·RH+s", '#d62728'),
        (8.0, 2.8, 1.8, 1.4, "Centroid Defuzz", "Center of Gravity\n∫ y·μ(y)dy / ∫ μ(y)dy", '#9467bd'),
        (8.0, 0.7, 1.8, 1.5, "Weighted Average", "Normalized Sum\nΣ (w_i · z_i) / Σ w_i", '#d62728'),
        (10.2, 1.7, 1.5, 2.3, "Evaluation", "MAE, RMSE, R²\nExec Time\nResiduals\n10-Sample Check", '#17becf'),
    ]
    for x, y, w, h, t, st, c in boxes:
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15", fc=c, ec='black', lw=1.5, alpha=0.9))
        ax.text(x + w / 2, y + h * 0.65, t, ha='center', va='center', fontsize=11, fontweight='bold', color='white')
        ax.text(x + w / 2, y + h * 0.32, st, ha='center', va='center', fontsize=8.5, color='white')
    for x1, y1, x2, y2, lbl, off_y in [
        (2.3, 3.35, 2.8, 3.35, "Crisp Inputs", 0.15), (3.7, 4.1, 5.1, 5.45, "μ Antecedents", 0.15),
        (4.6, 3.35, 5.1, 3.35, None, 0), (6.1, 4.8, 6.1, 4.2, "Rules", 0.15),
        (3.7, 2.6, 5.1, 1.45, None, 0), (7.1, 5.1, 7.5, 1.8, "Rules", 0.15),
        (7.5, 3.5, 8.0, 3.5, None, 0), (7.5, 1.45, 8.0, 1.45, None, 0),
        (9.8, 3.5, 10.2, 2.9, "y_Mam", 0.15), (9.8, 1.45, 10.2, 2.0, "y_Sug", 0.15),
    ]:
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color='#333333', lw=1.8, shrinkA=3, shrinkB=3))
        if lbl:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + off_y, lbl, ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#333333')
    ax.text(6, 6.6, "Combined Cycle Power Plant (CCPP) Fuzzy Inference System Architecture", ha='center', va='center', fontsize=14, fontweight='bold', color='#14325a')
    _save_fig(fig, 'system_architecture.png', tight_bbox=True)

    # 2. Feature Distributions
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    for ax, (col, color, label) in zip(axes.flat, [('AT', c_mam, 'AT (°C)'), ('AP', '#2ca02c', 'AP (hPa)'), ('RH', c_sug, 'RH (%)'), ('PE', '#7570b3', 'PE (MW)')]):
        ax.hist(train_df[col], bins=35, density=True, color=color, alpha=0.65, edgecolor='white')
        ax.set(title=f'{col} Distribution', xlabel=label, ylabel='Density'); ax.grid(True, ls='--', alpha=0.4)
    _save_fig(fig, 'feature_distributions.png')

    # 3. Correlation Heatmap
    cols = INPUT_COLS + [TARGET_COL]
    corr = train_df[cols].corr().values
    fig, ax = plt.subplots(figsize=(6.8, 5.5))
    im = ax.imshow(corr, cmap='coolwarm', vmin=-1.0, vmax=1.0)
    ax.set_xticks(range(len(cols)), cols); ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f'{corr[i, j]:.3f}', ha='center', va='center', color='white' if abs(corr[i, j]) > 0.5 else 'black', fontweight='bold')
    ax.set_title(f'Pearson Correlation Matrix (Train N = {len(train_df):,})')
    fig.colorbar(im, ax=ax, shrink=0.8)
    _save_fig(fig, 'correlation_heatmap.png')

    # 4. Input & 5. Output Membership Functions
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharey=True)
    mf_cols = {'Low': '#2b5c8f', 'Medium': '#e7298a', 'High': '#2ca02c'}
    for ax, var, title in zip(axes, INPUT_COLS, ['Ambient Temperature (AT) Antecedent MFs', 'Ambient Pressure (AP) Antecedent MFs', 'Relative Humidity (RH) Antecedent MFs']):
        _plot_mfs(ax, mf_config[var], mf_cols, title, f"{var} ({mf_config[var]['unit']})")
    _save_fig(fig, 'mf_inputs.png')

    fig, ax = plt.subplots(figsize=(10, 4.2))
    out_cols = {'Very Low': '#7a0177', 'Low': '#ae017e', 'Medium': '#dd3497', 'High': '#2b5c8f', 'Very High': '#2ca02c'}
    _plot_mfs(ax, mf_config[TARGET_COL], out_cols, 'Mamdani Output PE 5-Term Membership Functions', 'PE (MW)', ncol=2, loc='upper right')
    _save_fig(fig, 'mf_output_mamdani.png')

    # 6. Four Control Surfaces (2 per system)
    def save_surface(Xm, Ym, Zm, title, xlab, ylab, cmap, out_name):
        fig = plt.figure(figsize=(9, 7))
        ax = fig.add_subplot(111, projection='3d')
        z_floor = float(np.floor(min(Zm.min(), mf_config[TARGET_COL]['universe'][0]) / 10) * 10)
        z_ceil = float(np.ceil(max(Zm.max(), mf_config[TARGET_COL]['universe'][1]) / 10) * 10)
        surf = ax.plot_surface(Xm, Ym, Zm, cmap=cmap, edgecolor='none', alpha=0.88)
        ax.contour(Xm, Ym, Zm, zdir='z', offset=z_floor, cmap=cmap, linewidths=1.3)
        ax.set_zlim(z_floor, z_ceil); ax.view_init(elev=26, azim=-128)
        ax.set(title=title, xlabel=xlab, ylabel=ylab, zlabel='PE (MW)')
        fig.colorbar(surf, ax=ax, shrink=0.55, aspect=12, label='Predicted PE (MW)')
        _save_fig(fig, out_name, tight_bbox=True)

    m_rh, m_ap = train_df['RH'].mean(), train_df['AP'].mean()
    at_g, ap_g, rh_g = [np.linspace(*mf_config[c]['universe'], 45) for c in INPUT_COLS]
    AT1, AP1 = np.meshgrid(at_g, ap_g)
    X_s1 = np.column_stack([AT1.ravel(), AP1.ravel(), np.full(AT1.size, m_rh)])
    AT2, RH2 = np.meshgrid(at_g, rh_g)
    X_s2 = np.column_stack([AT2.ravel(), np.full(AT2.size, m_ap), RH2.ravel()])

    for model, prefix, cmap in [(mamdani_fis, 'mamdani', 'viridis'), (sugeno_fis, 'sugeno', 'plasma')]:
        save_surface(AT1, AP1, model.predict(X_s1).reshape(AT1.shape), f'{prefix.title()} Surface: AT & AP vs PE (RH={m_rh:.1f}%)', 'AT (°C)', 'AP (hPa)', cmap, f'surface_{prefix}_at_ap.png')
        save_surface(AT2, RH2, model.predict(X_s2).reshape(AT2.shape), f'{prefix.title()} Surface: AT & RH vs PE (AP={m_ap:.1f} hPa)', 'AT (°C)', 'RH (%)', cmap, f'surface_{prefix}_at_rh.png')

    # 7. Actual vs Predicted
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))
    lims = [min(y_test.min(), y_pred_m.min(), y_pred_s.min()) - 2, max(y_test.max(), y_pred_m.max(), y_pred_s.max()) + 2]
    for ax, y_p, name, c in [(ax1, y_pred_m, 'Mamdani', c_mam), (ax2, y_pred_s, 'Sugeno', c_sug)]:
        m = metrics[name]
        ax.scatter(y_test, y_p, color=c, alpha=0.35, s=18, edgecolors='none', label='Test Samples')
        ax.plot(lims, lims, color='#e41a1c', ls='--', lw=2.0, label='Ideal (y=x)')
        ax.set(title=f'{name} FIS: Actual vs. Predicted\n$R^2={m["r2"]:.4f}$, RMSE={m["rmse"]:.2f}, MAE={m["mae"]:.2f}', xlabel='Actual PE (MW)', ylabel='Predicted PE (MW)', xlim=lims, ylim=lims)
        ax.grid(True, ls='--', alpha=0.5); ax.legend(loc='upper left', frameon=True)
    _save_fig(fig, 'actual_vs_predicted.png')

    # 8. Residual Plots
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for (ax_sc, ax_h), y_p, name, c in [((axes[0, 0], axes[0, 1]), y_pred_m, 'Mamdani', c_mam), ((axes[1, 0], axes[1, 1]), y_pred_s, 'Sugeno', c_sug)]:
        res = y_test - y_p
        ax_sc.scatter(y_p, res, color=c, alpha=0.35, s=16); ax_sc.axhline(0, color='#e41a1c', ls='--', lw=1.8)
        ax_sc.set(title=f'{name} FIS: Residuals vs. Predicted', xlabel='Predicted PE (MW)', ylabel='Residual (MW)'); ax_sc.grid(True, ls='--', alpha=0.5)
        ax_h.hist(res, bins=40, density=True, color=c, alpha=0.7, edgecolor='white')
        ax_h.set(title=f'{name} Residual Distribution (μ={res.mean():.2f}, σ={res.std():.2f})', xlabel='Residual (MW)', ylabel='Density'); ax_h.grid(True, ls='--', alpha=0.5)
    _save_fig(fig, 'residual_plots.png')


def run_pipeline():
    quality_df, train_df, test_df = load_and_preprocess_dataset()
    mf_config = build_mf_config(train_df)

    print("\nSource: UCI Combined Cycle Power Plant (ID 294) | https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant")
    print("\n=== DATA QUALITY & OUTLIER REPORT ===")
    print(quality_df[['Variable', 'Data Type', 'Missing Count', 'Missing Pct (%)', 'Duplicate Rows', 'Lower Bound', 'Upper Bound', 'Outlier Count', 'Outlier Pct (%)']].to_string(index=False))

    print("\n=== MEMBERSHIP FUNCTION CONFIG (TRAIN DATA) ===")
    mf_rows = [{
        'Variable': f"{var} ({info['unit']})",
        'Universe': f"[{info['universe'][0]}, {info['universe'][1]}]",
        'Term': term,
        'Type': m_type,
        'Parameters': params,
    } for var, info in mf_config.items() for term, (m_type, params) in info['terms'].items()]
    print(pd.DataFrame(mf_rows).to_string(index=False))

    X_train, y_train = train_df[INPUT_COLS].values, train_df[TARGET_COL].values
    X_test, y_test = test_df[INPUT_COLS].values, test_df[TARGET_COL].values

    mamdani = MamdaniFIS(mf_config).fit(X_train, y_train)
    sugeno = SugenoFIS(mf_config).fit(X_train, y_train)
    print("\n=== FIS ARCHITECTURES ===")
    print("Mamdani: 27 Rules | Min T-Norm | Min Implication | Max Aggregation | Centroid Defuzzification")
    print(f"Sugeno : 27 Rules | Min T-Norm | 1st-Order Affine Consequents (RidgeCV alpha={sugeno.alpha_}) | Weighted Average")

    preds, metrics = {}, {}
    for name, model in [('Mamdani', mamdani), ('Sugeno', sugeno)]:
        model.predict(X_test)   # warm-up: full test set
        times = []
        for _ in range(20):
            t0 = time.perf_counter()
            y_p = model.predict(X_test)
            times.append(time.perf_counter() - t0)
        preds[name] = y_p
        metrics[name] = {
            'mae': mean_absolute_error(y_test, y_p),
            'rmse': float(np.sqrt(mean_squared_error(y_test, y_p))),
            'r2': r2_score(y_test, y_p),
            'time_ms': (float(np.mean(times)) / len(X_test)) * 1000.0
        }

    summary_df = pd.DataFrame({
        'Evaluation Metric': ['MAE', 'RMSE', 'R squared', 'Average Execution Time'],
        **{name: [f"{metrics[name]['mae']:.4f} MW", f"{metrics[name]['rmse']:.4f} MW", f"{metrics[name]['r2']:.4f}", f"{metrics[name]['time_ms']:.4f} ms/sample"]
           for name in ('Mamdani', 'Sugeno')}
    })
    summary_df.to_csv(DATA_DIR / 'evaluation_summary.csv', index=False)
    print("\n=== EVALUATION SUMMARY ===")
    print(summary_df.to_string(index=False))

    rep_idx = np.argsort(y_test)[(np.linspace(0.05, 0.95, 10) * (len(y_test) - 1)).astype(int)]
    samples_df = pd.DataFrame([{
        'Sample': i + 1, 'AT (°C)': round(X_test[idx, 0], 2), 'AP (hPa)': round(X_test[idx, 1], 2),
        'RH (%)': round(X_test[idx, 2], 2), 'Actual PE (MW)': round(y_test[idx], 2),
        'Mamdani Pred (MW)': round(preds['Mamdani'][idx], 2), 'Mamdani Error': round(y_test[idx] - preds['Mamdani'][idx], 2),
        'Sugeno Pred (MW)': round(preds['Sugeno'][idx], 2), 'Sugeno Error': round(y_test[idx] - preds['Sugeno'][idx], 2)
    } for i, idx in enumerate(rep_idx)])
    samples_df.to_csv(DATA_DIR / 'sample_comparison_10.csv', index=False)
    print("\n=== 10 REPRESENTATIVE TEST SAMPLES ===")
    print(samples_df.to_string(index=False))

    pd.DataFrame([{
        'Rule No': r_idx + 1, 'AT': at, 'AP': ap, 'RH': rh,
        'Mamdani Consequent (PE)': mamdani.rule_consequents[r_idx],
        'Sugeno Consequent': f"{p:+.3f}*AT {q:+.3f}*AP {r:+.3f}*RH {s:+.2f}",
        'p': round(p, 4), 'q': round(q, 4), 'r': round(r, 4), 's': round(s, 4)
    } for r_idx, ((at, ap, rh), (p, q, r, s)) in enumerate(zip(RULE_GRID, sugeno.consequent_params))]).to_csv(DATA_DIR / 'rules_table_27.csv', index=False)

    generate_figures(train_df, mf_config, mamdani, sugeno, y_test, preds['Mamdani'], preds['Sugeno'], metrics)
    print(f"\nAll CSVs saved to {DATA_DIR} and figures saved to {FIG_DIR}.")


if __name__ == '__main__':
    run_pipeline()
