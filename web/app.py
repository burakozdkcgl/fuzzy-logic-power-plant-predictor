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

# Add project root to sys.path
import sys
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from core.membership import MembershipFunction
from core.mamdani import MamdaniFIS
from core.sugeno import SugenoFIS


@st.cache_data
def load_data_and_stats():
    train_path = project_root / "data" / "processed" / "train.csv"
    test_path = project_root / "data" / "processed" / "test.csv"
    stats_path = project_root / "data" / "processed" / "summary_stats.json"

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    with open(stats_path, "r", encoding="utf-8") as f:
        stats = json.load(f)
    return train_df, test_df, stats


@st.cache_resource
def load_fuzzy_systems(config_rel_path: str):
    config_path = project_root / config_rel_path
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    # Input MFs
    input_mfs = {}
    for var, terms in config["input_mfs"].items():
        input_mfs[var] = {}
        for t, m in terms.items():
            input_mfs[var][t] = MembershipFunction(m["name"], m["type"], m["params"])

    # Output MFs
    output_mfs = {}
    for name, m in config["output_mfs"].items():
        output_mfs[name] = MembershipFunction(m["name"], m["type"], m["params"])

    rules = config["rules"]
    output_range = tuple(config.get("output_range", [415.0, 505.0]))
    disc_pts = config.get("discretization_points", 500)

    mamdani = MamdaniFIS(
        input_mfs=input_mfs,
        output_mfs=output_mfs,
        rules=rules,
        output_range=output_range,
        discretization_points=disc_pts,
    )

    sugeno_order = config["sugeno"].get("order", 0)
    sugeno_consequents = config["sugeno"].get("consequents")
    sugeno = SugenoFIS(
        input_mfs=input_mfs,
        rules=rules,
        consequents=sugeno_consequents,
        order=sugeno_order,
    )

    return mamdani, sugeno, config


def find_nearest_sample(test_df: pd.DataFrame, at: float, ap: float, rh: float):
    """Finds the closest actual sample from the test set using normalized Euclidean distance."""
    at_norm = (test_df["AT"] - at) / (test_df["AT"].max() - test_df["AT"].min())
    ap_norm = (test_df["AP"] - ap) / (test_df["AP"].max() - test_df["AP"].min())
    rh_norm = (test_df["RH"] - rh) / (test_df["RH"].max() - test_df["RH"].min())
    dist = at_norm**2 + ap_norm**2 + rh_norm**2
    nearest_idx = dist.idxmin()
    return test_df.loc[nearest_idx], dist.min()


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

    # 1. Load Data & Models
    try:
        train_df, test_df, stats = load_data_and_stats()
    except Exception as e:
        st.error(f"Veri yüklenirken hata oluştu: {e}")
        return

    # Sidebar: Model Config Selection
    st.sidebar.header("🔧 Model ve Yapılandırma")
    config_option = st.sidebar.selectbox(
        "Deney Yapılandırması (Config):",
        ["experiments/02_first_order_sugeno.json", "experiments/01_baseline.json"],
        index=0,
    )
    mamdani, sugeno, config = load_fuzzy_systems(config_option)

    st.sidebar.markdown("---")
    st.sidebar.subheader("🎯 Girdi Belirleme Yöntemi")
    input_mode = st.sidebar.radio(
        "Girdi Modu Seçiniz:",
        ["📋 Test Veri Kümesinden Örnek Seç", "🎛️ Manuel Kaydırıcılar (Serbest Değerler)"],
        index=0,
    )

    actual_pe = None
    is_exact_sample = False

    if input_mode == "📋 Test Veri Kümesinden Örnek Seç":
        if "sample_index" not in st.session_state:
            st.session_state["sample_index"] = 0

        c_rand, c_idx = st.sidebar.columns([1, 1])
        if c_rand.button("🎲 Rastgele Örnek"):
            st.session_state["sample_index"] = int(np.random.randint(0, len(test_df)))

        sample_idx = c_idx.number_input(
            "Örnek No (0-2870):",
            min_value=0,
            max_value=len(test_df) - 1,
            value=st.session_state["sample_index"],
            step=1,
        )
        st.session_state["sample_index"] = sample_idx

        row = test_df.iloc[sample_idx]
        at_val = float(row["AT"])
        ap_val = float(row["AP"])
        rh_val = float(row["RH"])
        actual_pe = float(row["PE"])
        is_exact_sample = True

        st.sidebar.info(
            f"**Seçilen Test Örneği #{sample_idx}:**\n"
            f"- AT: `{at_val:.2f} °C`\n"
            f"- AP: `{ap_val:.2f} mbar`\n"
            f"- RH: `{rh_val:.1f} %`\n"
            f"- **Gerçek Değer (Actual PE): `{actual_pe:.2f} MW`**"
        )
    else:
        st.sidebar.subheader("Girdi Değişkenleri")
        at_val = st.sidebar.slider(
            "Ambient Temperature (AT - °C):",
            min_value=float(stats["AT"]["min"]),
            max_value=float(stats["AT"]["max"]),
            value=float(stats["AT"]["median"]),
            step=0.1,
        )
        ap_val = st.sidebar.slider(
            "Ambient Pressure (AP - mbar):",
            min_value=float(stats["AP"]["min"]),
            max_value=float(stats["AP"]["max"]),
            value=float(stats["AP"]["median"]),
            step=0.1,
        )
        rh_val = st.sidebar.slider(
            "Relative Humidity (RH - %):",
            min_value=float(stats["RH"]["min"]),
            max_value=float(stats["RH"]["max"]),
            value=float(stats["RH"]["median"]),
            step=0.5,
        )

        # Manuel modda test kümesindeki en yakın gerçek örneği bul
        nearest_row, dist = find_nearest_sample(test_df, at_val, ap_val, rh_val)
        actual_pe = float(nearest_row["PE"])
        is_exact_sample = (dist < 1e-6)
        if not is_exact_sample:
            st.sidebar.caption(f"ℹ️ En yakın gerçek test örneği PE: `{actual_pe:.2f} MW`")

    # Real-time Predictions
    mamdani_pe, mamdani_agg, m_strengths = mamdani.predict_one(at_val, ap_val, rh_val)
    sugeno_pe, sugeno_z, s_weights = sugeno.predict_one(at_val, ap_val, rh_val)

    # Calculate Errors
    mamdani_err = abs(actual_pe - mamdani_pe)
    sugeno_err = abs(actual_pe - sugeno_pe)

    # Top-level KPI Metrics
    st.markdown("### 📌 Gerçek Değer ve Model Tahminleri")
    col_act, col_mam, col_sug, col_comp = st.columns(4)

    # 1. Gerçek Değer
    col_act.metric(
        label="🎯 Gerçek Değer (Actual PE)",
        value=f"{actual_pe:.2f} MW",
        help="Test veri setindeki gerçek elektrik enerjisi çıktısı (Target variable PE)"
        + ("" if is_exact_sample else " (En yakın test örneği)"),
    )

    # 2. Mamdani Tahmini
    col_mam.metric(
        label="🔴 Mamdani Tahmini",
        value=f"{mamdani_pe:.2f} MW",
        delta=f"Hata: {mamdani_pe - actual_pe:+.2f} MW (|{mamdani_err:.2f}|)",
        delta_color="inverse",
    )

    # 3. Sugeno Tahmini
    col_sug.metric(
        label="🔵 Sugeno Tahmini",
        value=f"{sugeno_pe:.2f} MW",
        delta=f"Hata: {sugeno_pe - actual_pe:+.2f} MW (|{sugeno_err:.2f}|)",
        delta_color="inverse",
    )

    # 4. Karşılaştırma
    if sugeno_err < mamdani_err:
        winner = f"Sugeno (+{mamdani_err - sugeno_err:.2f} MW daha yakın)"
    elif mamdani_err < sugeno_err:
        winner = f"Mamdani (+{sugeno_err - mamdani_err:.2f} MW daha yakın)"
    else:
        winner = "Eşit Başarım"

    col_comp.metric(
        label="🏆 Daha Yakın Tahmin",
        value=winner.split()[0],
        delta=winner,
        delta_color="normal",
    )

    # Current Inputs Bar
    st.info(
        f"**Aktif Girdiler:** Sıcaklık (AT): `{at_val:.2f} °C` | Basınç (AP): `{ap_val:.2f} mbar` | "
        f"Bağıl Nem (RH): `{rh_val:.1f} %` | **Gerçek PE:** `{actual_pe:.2f} MW`"
    )

    st.markdown("---")

    # Main Tabs
    tab_inf, tab_rules, tab_perf, tab_dataset = st.tabs([
        "🔮 Gerçek Zamanlı Çıkarım & Gerçek Değer",
        "📜 Aktif Kural Analizi (27 Kural)",
        "📊 Test Kümesi Başarımı & 3D Yüzeyler",
        "📈 Veri Seti & İstatistikler",
    ])

    with tab_inf:
        st.subheader("Bulanık Çıkarım ve Gerçek Değer Karşılaştırması")
        c_left, c_right = st.columns(2)

        with c_left:
            st.markdown("#### Mamdani Centroid Durulaştırma ve Gerçek Değer")
            fig, ax = plt.subplots(figsize=(7, 4.2))
            ax.plot(mamdani.y_universe, mamdani_agg, "r-", linewidth=2, label="Kümelenmiş Bulanık Çıktı")
            ax.fill_between(mamdani.y_universe, 0, mamdani_agg, color="red", alpha=0.25)
            # Gerçek Değer çizgisi
            ax.axvline(actual_pe, color="green", linestyle="-", linewidth=2.5, label=f"Gerçek PE = {actual_pe:.2f} MW")
            # Mamdani Tahmini çizgisi
            ax.axvline(mamdani_pe, color="black", linestyle="--", linewidth=2, label=f"Mamdani Tahmin = {mamdani_pe:.2f} MW")

            ax.set_title("Mamdani Çıkış Kümesi ve Gerçek Değer")
            ax.set_xlabel("Elektriksel Çıkış Gücü (PE - MW)")
            ax.set_ylabel("Üyelik Derecesi")
            ax.set_ylim(-0.02, 1.05)
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend(loc="upper right")
            st.pyplot(fig)
            plt.close()

        with c_right:
            st.markdown(f"#### Sugeno Ağırlıklı Ortalama (Derece {sugeno.order})")
            active_mask = s_weights > 1e-4
            active_indices = np.where(active_mask)[0]

            fig, ax = plt.subplots(figsize=(7, 4.2))
            if len(active_indices) > 0:
                ax.bar(
                    [f"R{i+1}" for i in active_indices],
                    s_weights[active_indices],
                    color="dodgerblue",
                    edgecolor="black",
                    alpha=0.8,
                )
                ax.set_title(
                    f"Tetiklenen Kuralların Ağırlıkları\nSugeno = {sugeno_pe:.2f} MW | Gerçek = {actual_pe:.2f} MW"
                )
                ax.set_xlabel("Aktif Kural No")
                ax.set_ylabel("Normalize Ateşleme Ağırlığı (w_i)")
                ax.set_ylim(0, 1.05)
                ax.grid(True, linestyle="--", alpha=0.5)
            else:
                ax.text(0.5, 0.5, "Aktif kural bulunamadı", horizontalalignment="center")
            st.pyplot(fig)
            plt.close()

    with tab_rules:
        st.subheader("27 Kuralın Mevcut Girdilere Göre Ateşleme Durumu")
        rule_rows = []
        for i, rule in enumerate(config["rules"]):
            w = float(m_strengths[i])
            z_val = float(sugeno_z[i])
            rule_rows.append({
                "Kural #": i + 1,
                "EĞER AT": rule["AT"],
                "VE AP": rule["AP"],
                "VE RH": rule["RH"],
                "İSE PE (Mamdani)": rule["PE"],
                "Sugeno z_i (MW)": round(z_val, 2),
                "Ateşleme Gücü (w_i)": round(w, 4),
                "Durum": "AKTİF 🔥" if w > 0.001 else "Pasif",
            })
        rules_df = pd.DataFrame(rule_rows)
        st.dataframe(rules_df, use_container_width=True, height=450)

    with tab_perf:
        st.subheader("Model Performans Grafikleri (outputs/ dizininden)")
        col_img1, col_img2 = st.columns(2)

        out_dir = project_root / "outputs"
        act_pred_img = out_dir / "actual_vs_predicted.png"
        res_img = out_dir / "residuals.png"
        m_surf_img = out_dir / "mamdani_surfaces.png"
        s_surf_img = out_dir / "sugeno_surfaces.png"

        if act_pred_img.exists():
            col_img1.image(str(act_pred_img), caption="Gerçek vs. Tahmin Edilen PE (Test Kümesi)")
        if res_img.exists():
            col_img2.image(str(res_img), caption="Hata / Kalıntı (Residual) Dağılımı")

        st.markdown("---")
        st.subheader("3 Boyutlu Girdi-Çıktı Yüzey Grafikleri (Surfaces)")
        c_surf1, c_surf2 = st.columns(2)
        if m_surf_img.exists():
            c_surf1.image(str(m_surf_img), caption="Mamdani 3D Yüzeyleri")
        if s_surf_img.exists():
            c_surf2.image(str(s_surf_img), caption="Sugeno 3D Yüzeyleri")

    with tab_dataset:
        st.subheader("Eğitim Kümesi Özet İstatistikleri (%70 Train)")
        st.json(stats)
        st.markdown("#### Test Veri Kümesi Örnekleri (İlk 20 Satır - Gerçek PE ile Birlikte)")
        st.dataframe(test_df.head(20), use_container_width=True)


if __name__ == "__main__":
    main()
