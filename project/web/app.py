"""
BIM466 Fuzzy Logic Course Project - Interactive Simulation App
Compares Mamdani and Sugeno Fuzzy Inference Systems in real time against Actual PE values.
Run via:
    streamlit run web/app.py
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import sys
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from core import load_fuzzy_systems


@st.cache_data
def load_data_and_stats():
    processed = project_root / "data" / "processed"
    train_df = pd.read_csv(processed / "train.csv")
    test_df = pd.read_csv(processed / "test.csv")
    with open(processed / "summary_stats.json", "r", encoding="utf-8") as f:
        stats = json.load(f)
    return train_df, test_df, stats


@st.cache_resource
def get_cached_fuzzy_systems(config_rel_path: str):
    return load_fuzzy_systems(project_root / config_rel_path)


def find_nearest_sample(test_df: pd.DataFrame, at: float, ap: float, rh: float):
    """Finds the closest actual sample from the test set using normalized Euclidean distance."""
    norm = lambda col, val: (test_df[col] - val) / (test_df[col].max() - test_df[col].min())
    dist = norm("AT", at)**2 + norm("AP", ap)**2 + norm("RH", rh)**2
    idx = dist.idxmin()
    return test_df.loc[idx], dist.min()


def main():
    st.set_page_config(
        page_title="BIM466 Fuzzy Logic - Power Plant Energy Prediction",
        page_icon="⚡",
        layout="wide",
    )
    st.title("⚡ Combined Cycle Power Plant Energy Output Prediction")
    st.markdown(
        "**BIM466 Fuzzy Logic Course Project** — Comparing **Mamdani** and **Sugeno** "
        "Fuzzy Inference Systems against **Actual PE Values** using UCI Dataset #294."
    )

    try:
        train_df, test_df, stats = load_data_and_stats()
    except Exception as e:
        st.error(f"Error loading processed dataset: {e}")
        return

    st.sidebar.header("🔧 Model Configuration")
    config_option = st.sidebar.selectbox(
        "Experiment Configuration:",
        ["experiments/02_first_order_sugeno.json", "experiments/01_baseline.json"],
        index=0,
    )
    mamdani, sugeno, config = get_cached_fuzzy_systems(config_option)

    st.sidebar.markdown("---")
    st.sidebar.subheader("🎯 Input Selection Mode")
    input_mode = st.sidebar.radio(
        "Select Mode:",
        ["📋 Pick Sample from Test Dataset", "🎛️ Manual Sliders (Custom Values)"],
        index=0,
    )

    if input_mode.startswith("📋"):
        if "sample_index" not in st.session_state:
            st.session_state["sample_index"] = 0

        c_rand, c_idx = st.sidebar.columns([1, 1])
        if c_rand.button("🎲 Random Sample"):
            st.session_state["sample_index"] = int(np.random.randint(0, len(test_df)))

        sample_idx = c_idx.number_input(
            "Sample Index (0-2870):",
            min_value=0,
            max_value=len(test_df) - 1,
            value=st.session_state["sample_index"],
            step=1,
        )
        st.session_state["sample_index"] = sample_idx

        row = test_df.iloc[sample_idx]
        at_val, ap_val, rh_val, actual_pe = float(row["AT"]), float(row["AP"]), float(row["RH"]), float(row["PE"])
        is_exact = True

        st.sidebar.info(
            f"**Selected Test Sample #{sample_idx}:**\n"
            f"- AT: `{at_val:.2f} °C` | AP: `{ap_val:.2f} mbar` | RH: `{rh_val:.1f} %`\n"
            f"- **Actual Target (PE): `{actual_pe:.2f} MW`**"
        )
    else:
        st.sidebar.subheader("Input Variables")
        at_val = st.sidebar.slider("Ambient Temperature (AT - °C):", float(stats["AT"]["min"]), float(stats["AT"]["max"]), float(stats["AT"]["median"]), 0.1)
        ap_val = st.sidebar.slider("Ambient Pressure (AP - mbar):", float(stats["AP"]["min"]), float(stats["AP"]["max"]), float(stats["AP"]["median"]), 0.1)
        rh_val = st.sidebar.slider("Relative Humidity (RH - %):", float(stats["RH"]["min"]), float(stats["RH"]["max"]), float(stats["RH"]["median"]), 0.5)

        nearest_row, dist = find_nearest_sample(test_df, at_val, ap_val, rh_val)
        actual_pe = float(nearest_row["PE"])
        is_exact = dist < 1e-6
        if not is_exact:
            st.sidebar.caption(f"ℹ️ Nearest test sample PE: `{actual_pe:.2f} MW`")

    # Real-time Predictions
    mamdani_pe, mamdani_agg, m_strengths = mamdani.predict_one(at_val, ap_val, rh_val)
    sugeno_pe, sugeno_z, s_weights = sugeno.predict_one(at_val, ap_val, rh_val)
    mamdani_err = abs(actual_pe - mamdani_pe)
    sugeno_err = abs(actual_pe - sugeno_pe)

    # Top-level KPI Metrics
    st.markdown("### 📌 Actual Target and Model Predictions")
    col_act, col_mam, col_sug, col_comp = st.columns(4)
    col_act.metric("🎯 Actual Target (PE)", f"{actual_pe:.2f} MW", help="Target variable PE" + ("" if is_exact else " (Nearest test sample)"))
    col_mam.metric("🔴 Mamdani Prediction", f"{mamdani_pe:.2f} MW", delta=f"Error: {mamdani_pe - actual_pe:+.2f} MW (|{mamdani_err:.2f}|)", delta_color="inverse")
    col_sug.metric("🔵 Sugeno Prediction", f"{sugeno_pe:.2f} MW", delta=f"Error: {sugeno_pe - actual_pe:+.2f} MW (|{sugeno_err:.2f}|)", delta_color="inverse")

    diff = abs(mamdani_err - sugeno_err)
    winner_name = "Sugeno" if sugeno_err < mamdani_err else ("Mamdani" if mamdani_err < sugeno_err else "Equal")
    delta_text = f"{winner_name} (+{diff:.2f} MW closer)" if winner_name != "Equal" else "Equal Error"
    col_comp.metric("🏆 Closer Prediction", winner_name, delta=delta_text, delta_color="normal")

    st.info(f"**Active Inputs:** AT: `{at_val:.2f} °C` | AP: `{ap_val:.2f} mbar` | RH: `{rh_val:.1f} %` | **Actual PE:** `{actual_pe:.2f} MW`")
    st.markdown("---")

    tab_inf, tab_rules, tab_perf, tab_dataset = st.tabs([
        "🔮 Real-Time Inference",
        "📜 Active Rule Analysis (27 Rules)",
        "📊 Test Evaluation & 3D Surfaces",
        "📈 Dataset & Statistics",
    ])

    with tab_inf:
        st.subheader("Fuzzy Inference and Actual Target Comparison")
        c_left, c_right = st.columns(2)

        with c_left:
            st.markdown("#### Mamdani Centroid Defuzzification vs Actual Target")
            fig, ax = plt.subplots(figsize=(7, 4.2))
            ax.plot(mamdani.y_universe, mamdani_agg, "r-", linewidth=2, label="Aggregated Output")
            ax.fill_between(mamdani.y_universe, 0, mamdani_agg, color="red", alpha=0.25)
            ax.axvline(actual_pe, color="green", linestyle="-", linewidth=2.5, label=f"Actual PE = {actual_pe:.2f} MW")
            ax.axvline(mamdani_pe, color="black", linestyle="--", linewidth=2, label=f"Mamdani Pred = {mamdani_pe:.2f} MW")
            ax.set_title("Mamdani Output Universe and Actual Target")
            ax.set_xlabel("Electrical Energy Output (PE - MW)")
            ax.set_ylabel("Degree of Membership")
            ax.set_ylim(-0.02, 1.05)
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend(loc="upper right")
            st.pyplot(fig)
            plt.close()

        with c_right:
            st.markdown(f"#### Sugeno Weighted Average (Order {sugeno.order})")
            active_indices = np.where(s_weights > 1e-4)[0]
            fig, ax = plt.subplots(figsize=(7, 4.2))
            if len(active_indices) > 0:
                ax.bar([f"R{i+1}" for i in active_indices], s_weights[active_indices], color="dodgerblue", edgecolor="black", alpha=0.8)
                ax.set_title(f"Firing Rule Weights\nSugeno = {sugeno_pe:.2f} MW | Actual = {actual_pe:.2f} MW")
                ax.set_xlabel("Active Rule ID")
                ax.set_ylabel("Normalized Weight (w_i)")
                ax.set_ylim(0, 1.05)
                ax.grid(True, linestyle="--", alpha=0.5)
            else:
                ax.text(0.5, 0.5, "No active rule", horizontalalignment="center")
            st.pyplot(fig)
            plt.close()

    with tab_rules:
        st.subheader("Firing Status of the 27 Rules for Active Inputs")
        rule_rows = [
            {
                "Rule #": i + 1,
                "IF AT": rule["AT"],
                "AND AP": rule["AP"],
                "AND RH": rule["RH"],
                "THEN PE (Mamdani)": rule["PE"],
                "Sugeno z_i (MW)": round(float(sugeno_z[i]), 2),
                "Firing Strength (w_i)": round(float(m_strengths[i]), 4),
                "Status": "ACTIVE 🔥" if m_strengths[i] > 0.001 else "Inactive",
            }
            for i, rule in enumerate(config["rules"])
        ]
        st.dataframe(pd.DataFrame(rule_rows), use_container_width=True, height=450)

    with tab_perf:
        st.subheader("Model Performance Artifacts (from outputs/ directory)")
        col_img1, col_img2 = st.columns(2)
        out_dir = project_root / "outputs"
        for col, fname, cap in [
            (col_img1, "actual_vs_predicted.png", "Actual vs. Predicted PE (Test Set)"),
            (col_img2, "residuals.png", "Prediction Residual Distribution"),
        ]:
            if (out_dir / fname).exists():
                col.image(str(out_dir / fname), caption=cap)

        st.markdown("---")
        st.subheader("3D Input-Output Surface Plots")
        c_surf1, c_surf2 = st.columns(2)
        for col, fname, cap in [
            (c_surf1, "mamdani_surfaces.png", "Mamdani 3D Surfaces"),
            (c_surf2, "sugeno_surfaces.png", "Sugeno 3D Surfaces"),
        ]:
            if (out_dir / fname).exists():
                col.image(str(out_dir / fname), caption=cap)

    with tab_dataset:
        st.subheader("Training Set Summary Statistics (70% Train)")
        st.json(stats)
        st.markdown("#### Test Dataset Sample Preview (First 20 Rows)")
        st.dataframe(test_df.head(20), use_container_width=True)


if __name__ == "__main__":
    main()
