"""
app.py — Patient Risk Stratification System
Streamlit UI: input patient vitals → full pipeline → risk scores

Run: streamlit run app.py
"""

import os
import sys
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(__file__))

from pipeline.vitals      import (patient_to_vector, compute_population_stats,
                                   normalize_single, flag_abnormal, mahalanobis_distance,
                                   REFERENCE_RANGES, FEATURE_DISPLAY, FEATURE_COLS)
from pipeline.features    import load_pca, transform, get_top_risk_factors, eigenvalue_info
from pipeline.logic_engine import LogicEngine, PatientFacts, news2_band
from pipeline.bayesian    import load_all, predict_risks, risk_label, risk_color
import joblib

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PatientRisk AI — ICU Risk Stratification",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background: #060a10;
    color: #d4dbe8;
}
.stApp { background: #060a10; }
h1,h2,h3 { font-family: 'Space Mono', monospace !important; color: #e8edf5; }

.risk-banner {
    border-radius: 12px; padding: 28px 36px; margin: 12px 0;
    font-family: 'Space Mono', monospace;
}
.risk-low      { background: #061a0c; border: 2px solid #3fb950; }
.risk-medium   { background: #1a1500; border: 2px solid #e3b341; }
.risk-high     { background: #1a0c00; border: 2px solid #f0883e; }
.risk-critical { background: #1a0606; border: 2px solid #f85149; }

.vital-card {
    background: #0d1117; border: 1px solid #21262d;
    border-radius: 8px; padding: 14px 16px; margin: 4px 0;
    font-family: 'Space Mono', monospace; font-size: 12px;
}
.vital-abnormal { border-left: 3px solid #f85149 !important; }
.vital-normal   { border-left: 3px solid #3fb950 !important; }

.news-score {
    background: #0d1117; border: 1px solid #30363d;
    border-radius: 6px; padding: 8px 14px; margin: 3px 0;
    font-family: 'Space Mono', monospace; font-size: 12px;
    display: flex; justify-content: space-between;
}
.score-0 { color: #3fb950; }
.score-1 { color: #79c0ff; }
.score-2 { color: #e3b341; }
.score-3 { color: #f85149; }

.bayes-card {
    background: #0d1117; border: 1px solid #21262d;
    border-radius: 10px; padding: 18px; margin: 6px 0;
    text-align: center;
}

.rule-fired {
    background: #1c1100; border-left: 3px solid #e3b341;
    padding: 6px 12px; margin: 3px 0; border-radius: 0 6px 6px 0;
    font-family: 'Space Mono', monospace; font-size: 11px; color: #e3b341;
}

.section-label {
    font-family: 'Space Mono', monospace; font-size: 11px;
    color: #6e7681; letter-spacing: 0.12em; text-transform: uppercase;
    margin-bottom: 8px; margin-top: 20px;
}

.stButton>button {
    background: #238636; color: white; border: none;
    border-radius: 6px; font-family: 'Space Mono', monospace;
    font-weight: 700; padding: 12px 32px; font-size: 14px;
    width: 100%; transition: background 0.2s;
}
.stButton>button:hover { background: #2ea043; }

.stSlider > div > div > div { background: #1f6feb !important; }
.stSidebar { background: #0d1117 !important; border-right: 1px solid #21262d; }
[data-testid="stMetric"] { background: #0d1117; border: 1px solid #21262d; border-radius: 8px; padding: 12px; }
footer { display: none; }
</style>
""", unsafe_allow_html=True)


# ── Load models ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    try:
        scaler, pca = load_pca()
        m_sep, m_read, m_mort = load_all()
        pop_stats = joblib.load("models/pop_stats.pkl")
        return scaler, pca, m_sep, m_read, m_mort, pop_stats, True
    except Exception as e:
        return None, None, None, None, None, None, False


scaler, pca, m_sep, m_read, m_mort, pop_stats, models_ready = load_models()
engine = LogicEngine()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🏥 PatientRisk AI")
    st.markdown("**ICU Risk Stratification**  \nDecision Support System")
    st.divider()

    st.markdown("**Pipeline**")
    for step in [
        ("①", "Vitals Vector", "R¹³ feature representation"),
        ("②", "PCA Eigenvalues", "Principal risk factors"),
        ("③", "FOL + NEWS2", "Backward chaining rules"),
        ("④", "Bayesian Network", "P(sepsis|vitals) etc."),
    ]:
        st.markdown(f"""
        <div style='background:#161b22;border-left:3px solid #1f6feb;padding:8px 12px;
        margin:4px 0;border-radius:0 6px 6px 0;font-family:Space Mono,monospace;font-size:12px;'>
        {step[0]} <b>{step[1]}</b><br><span style='color:#6e7681'>{step[2]}</span></div>
        """, unsafe_allow_html=True)

    st.divider()
    st.markdown("**Dataset**")
    st.markdown("2,000 synthetic ICU patients  \n4 risk strata  \n13 clinical features")
    st.divider()

    if not models_ready:
        st.error("⚠ Run `python train.py` first")
    else:
        st.success("✓ Models loaded")
        if pca:
            info = eigenvalue_info(pca)
            st.metric("PCA Coverage", f"{info['cumulative'][-1]*100:.1f}%")
            top = get_top_risk_factors(pca)
            st.markdown("**Top Risk Factors (PC1)**")
            for feat, load in top[:5]:
                st.markdown(f"<small>`{feat}` → {load:.3f}</small>", unsafe_allow_html=True)


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<h1 style='font-size:1.9rem;letter-spacing:-0.5px;'>🏥 Patient Risk Stratification</h1>
<p style='color:#6e7681;font-family:Space Mono;font-size:12px;margin-top:-10px;'>
Linear Algebra · PCA Eigendecomposition · NEWS2 FOL Inference · Bayesian Risk Scoring
</p>
""", unsafe_allow_html=True)

st.divider()

if not models_ready:
    st.info("Run `python train.py` first, then refresh.")
    st.stop()


# ── Input Panel ───────────────────────────────────────────────────────────────
st.markdown("#### Patient Vitals & Lab Values")
st.markdown("<div class='section-label'>Haemodynamics</div>", unsafe_allow_html=True)
c1, c2, c3, c4 = st.columns(4)
with c1: age       = st.slider("Age (years)",          18,  95,  68)
with c2: hr        = st.slider("Heart Rate (bpm)",      30, 180,  105)
with c3: sbp       = st.slider("Systolic BP (mmHg)",    60, 220,  92)
with c4: dbp       = st.slider("Diastolic BP (mmHg)",   30, 130,  58)

st.markdown("<div class='section-label'>Respiratory & Thermoregulation</div>", unsafe_allow_html=True)
c5, c6, c7 = st.columns(3)
with c5: temp = st.slider("Temperature (°C)",       34.0, 42.0, 38.9, step=0.1)
with c6: rr   = st.slider("Respiratory Rate (br/min)", 6,  45,  26)
with c7: spo2 = st.slider("SpO₂ (%)",               70,  100,  90)

st.markdown("<div class='section-label'>Laboratory Results</div>", unsafe_allow_html=True)
c8, c9, c10, c11 = st.columns(4)
with c8:  wbc        = st.slider("WBC (×10³/µL)",     0.5, 40.0, 15.5, step=0.5)
with c9:  creatinine = st.slider("Creatinine (mg/dL)",0.3, 15.0,  1.8, step=0.1)
with c10: lactate    = st.slider("Lactate (mmol/L)",  0.3, 20.0,  3.5, step=0.1)
with c11: gcs        = st.slider("GCS Score",           3,  15,   11)

c12, c13 = st.columns([1, 3])
with c12: glucose = st.slider("Glucose (mg/dL)",  40, 600, 180)

map_val = dbp + (sbp - dbp) / 3.0

st.divider()
_, btn_col, _ = st.columns([2, 1, 2])
with btn_col:
    run = st.button("⚡ Analyse Patient Risk")


# ── Pipeline ──────────────────────────────────────────────────────────────────
def run_pipeline(patient: dict):
    vec = patient_to_vector(patient)

    # Normalize + Mahalanobis
    norm_vec = normalize_single(vec, pop_stats)
    mah_dist = mahalanobis_distance(vec, pop_stats)
    flags    = flag_abnormal(patient)

    # PCA
    pca_vec = transform(vec, scaler, pca)

    # FOL
    facts  = PatientFacts(patient_id="patient_001", vitals=patient)
    logic  = engine.infer(facts)
    trace  = engine.explain(logic)

    # Bayes
    risks = predict_risks(pca_vec, m_sep, m_read, m_mort)

    return {
        "vec":      vec,
        "norm_vec": norm_vec,
        "mah_dist": mah_dist,
        "flags":    flags,
        "pca_vec":  pca_vec,
        "logic":    logic,
        "trace":    trace,
        "risks":    risks,
    }


def make_pca_viz(pca_vec, info):
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.5), facecolor="#060a10")

    # Component values
    ax = axes[0]
    colors = ["#f85149" if v < 0 else "#1f6feb" for v in pca_vec]
    ax.bar(range(len(pca_vec)), pca_vec, color=colors, alpha=0.85, width=0.7)
    ax.set_facecolor("#0d1117"); ax.set_title("PCA Component Values", color="#d4dbe8", fontsize=9, fontfamily="monospace")
    ax.tick_params(colors="#6e7681", labelsize=7)
    for sp in ["bottom","left"]: ax.spines[sp].set_color("#30363d")
    for sp in ["top","right"]:   ax.spines[sp].set_visible(False)

    # Eigenvalue scree plot
    ax2 = axes[1]
    eigs = info["eigenvalues"]
    ax2.bar(range(len(eigs)), eigs, color="#3fb950", alpha=0.7, width=0.7)
    ax2.set_facecolor("#0d1117"); ax2.set_title("Scree Plot (Eigenvalues)", color="#d4dbe8", fontsize=9, fontfamily="monospace")
    ax2.tick_params(colors="#6e7681", labelsize=7)
    for sp in ["bottom","left"]: ax2.spines[sp].set_color("#30363d")
    for sp in ["top","right"]:   ax2.spines[sp].set_visible(False)
    ax2.set_xlabel("Component", color="#6e7681", fontsize=8)
    ax2.set_ylabel("Eigenvalue", color="#6e7681", fontsize=8)

    # Cumulative variance
    ax3 = axes[2]
    cumvar = [c * 100 for c in info["cumulative"]]
    ax3.plot(range(1, len(cumvar)+1), cumvar, color="#e3b341", lw=2, marker="o", ms=4)
    ax3.fill_between(range(1, len(cumvar)+1), cumvar, alpha=0.15, color="#e3b341")
    ax3.axhline(90, color="#6e7681", ls="--", lw=1, alpha=0.5)
    ax3.set_facecolor("#0d1117"); ax3.set_title("Cumulative Variance Explained", color="#d4dbe8", fontsize=9, fontfamily="monospace")
    ax3.tick_params(colors="#6e7681", labelsize=7)
    for sp in ["bottom","left"]: ax3.spines[sp].set_color("#30363d")
    for sp in ["top","right"]:   ax3.spines[sp].set_visible(False)
    ax3.set_xlabel("Components", color="#6e7681", fontsize=8)
    ax3.set_ylabel("% Variance", color="#6e7681", fontsize=8)
    ax3.set_ylim(0, 105)

    fig.patch.set_facecolor("#060a10")
    plt.tight_layout(pad=1.2)
    return fig


def make_radar_chart(patient: dict, flags: dict):
    features = list(REFERENCE_RANGES.keys())
    n = len(features)
    angles = [i / float(n) * 2 * 3.14159 for i in range(n)]
    angles += angles[:1]

    # Normalize each to 0-1 within range
    vals = []
    for f in features:
        lo, hi, _ = REFERENCE_RANGES[f]
        v = patient.get(f, lo)
        norm = (v - lo) / max(hi - lo, 1)
        vals.append(max(0, min(1.5, norm)))
    vals += vals[:1]

    fig, ax = plt.subplots(figsize=(5, 5), subplot_kw=dict(polar=True), facecolor="#060a10")
    ax.set_facecolor("#0d1117")
    ax.plot(angles, vals, color="#1f6feb", lw=2)
    ax.fill(angles, vals, color="#1f6feb", alpha=0.2)
    ax.plot(angles, [1.0]*len(angles), color="#6e7681", lw=1, ls="--", alpha=0.4)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([FEATURE_DISPLAY[f][:8] for f in features], size=7, color="#8b949e")
    ax.set_yticklabels([]); ax.grid(color="#30363d", alpha=0.5)
    ax.spines["polar"].set_color("#30363d")
    ax.set_title("Vital Signs Radar", color="#d4dbe8", fontfamily="monospace", size=10, pad=15)
    fig.patch.set_facecolor("#060a10")
    return fig


def make_news_bar(logic):
    fig, ax = plt.subplots(figsize=(7, 2.8), facecolor="#060a10")
    ax.set_facecolor("#0d1117")

    params = ["RR", "SpO₂", "SBP", "HR", "Temp", "GCS"]
    scores = [logic.news_rr, logic.news_spo2, logic.news_sbp,
              logic.news_hr, logic.news_temp, logic.news_gcs]
    cmap   = {0: "#3fb950", 1: "#79c0ff", 2: "#e3b341", 3: "#f85149"}
    colors = [cmap[s] for s in scores]

    bars = ax.bar(params, scores, color=colors, alpha=0.85, width=0.55)
    for bar, sc in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                str(sc), ha="center", va="bottom", color="#d4dbe8", fontsize=11, fontfamily="monospace", fontweight="bold")

    ax.set_ylim(0, 4); ax.set_ylabel("Score", color="#6e7681", fontsize=8)
    ax.set_title(f"NEWS2 Subscores  (Total: {logic.news_total})", color="#d4dbe8", fontsize=9, fontfamily="monospace")
    ax.tick_params(colors="#6e7681")
    for sp in ["bottom","left"]: ax.spines[sp].set_color("#30363d")
    for sp in ["top","right"]:   ax.spines[sp].set_visible(False)

    fig.patch.set_facecolor("#060a10")
    plt.tight_layout()
    return fig


def make_bayes_bars(risks):
    fig, axes = plt.subplots(1, 3, figsize=(12, 2.8), facecolor="#060a10")
    labels = ["Sepsis Risk", "Readmission Risk", "Mortality Risk"]
    keys   = ["sepsis", "readmission", "mortality"]
    for ax, label, key in zip(axes, labels, keys):
        p = risks[key]
        color = risk_color(p)
        ax.barh([""], [p*100], color=color, alpha=0.85, height=0.4)
        ax.barh([""], [100],   color="#21262d", alpha=0.4, height=0.4)
        ax.text(p*100 + 2, 0, f"{p*100:.1f}%", va="center", color="#d4dbe8",
                fontsize=14, fontfamily="monospace", fontweight="bold")
        ax.set_xlim(0, 115); ax.set_facecolor("#0d1117")
        ax.set_title(label, color="#d4dbe8", fontsize=9, fontfamily="monospace")
        ax.set_xlabel("Probability (%)", color="#6e7681", fontsize=8)
        ax.tick_params(colors="#6e7681", labelleft=False)
        for sp in ["bottom","left"]: ax.spines[sp].set_color("#30363d")
        for sp in ["top","right"]:   ax.spines[sp].set_visible(False)
    fig.patch.set_facecolor("#060a10")
    plt.tight_layout(pad=1.0)
    return fig


# ── Render ────────────────────────────────────────────────────────────────────
if run:
    patient = {
        "age": age, "heart_rate": hr, "systolic_bp": sbp, "diastolic_bp": dbp,
        "temperature": temp, "respiratory_rate": rr, "spo2": spo2,
        "wbc": wbc, "creatinine": creatinine, "lactate": lactate,
        "gcs_score": gcs, "glucose": glucose, "map": map_val,
    }

    with st.spinner("Running risk stratification pipeline..."):
        res = run_pipeline(patient)

    logic  = res["logic"]
    risks  = res["risks"]
    banner_map = {
        "Low":      ("risk-low",      "🟢"),
        "Medium":   ("risk-medium",   "🟡"),
        "High":     ("risk-high",     "🟠"),
        "Critical": ("risk-critical", "🔴"),
    }
    ban_cls, ban_icon = banner_map[logic.risk_level]
    news_label, news_color = news2_band(logic.news_total)

    # ── Risk Banner ───────────────────────────────────────────────────────
    icu_warn = '<div style="margin-top:10px;color:#f85149;font-weight:700;font-size:1rem;">⚠ ICU ADMISSION RECOMMENDED</div>' if logic.requires_icu else ""
    st.markdown(f"""
    <div class="risk-banner {ban_cls}">
        <div style='font-size:0.7rem;color:#6e7681;letter-spacing:0.15em;'>RISK STRATIFICATION RESULT</div>
        <div style='font-size:2.2rem;font-weight:700;color:#e8edf5;margin:6px 0;'>
            {ban_icon} {logic.risk_level} Risk
        </div>
        <div style='font-size:0.9rem;color:{news_color};font-weight:600;'>
            NEWS2 Score: {logic.news_total} — {news_label}
        </div>
        <div style='margin-top:8px;font-size:0.8rem;color:#8b949e;'>
            Mahalanobis Distance from Population Mean: {res['mah_dist']:.2f}
        </div>
        {icu_warn}
    </div>
    """, unsafe_allow_html=True)

    # ── 4 Key Metrics ─────────────────────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    with m1: st.metric("Risk Level",     logic.risk_level)
    with m2: st.metric("NEWS2 Total",    f"{logic.news_total}/21")
    with m3: st.metric("SIRS Criteria",  f"{logic.sirs_count}/4")
    with m4: st.metric("Sepsis",         "Suspected" if logic.sepsis_suspected else "Not Indicated")

    st.divider()

    # ── Step 1: Vitals Vector ─────────────────────────────────────────────
    st.markdown("### Step 1 — Linear Algebra: Patient Feature Vector (R¹³)")
    st.markdown("<small style='color:#6e7681;'>Each patient is a point in 13-dimensional clinical feature space. Z-score normalization: x̂ = (x − μ) / σ</small>", unsafe_allow_html=True)

    col_v1, col_v2 = st.columns([1.5, 1])
    with col_v1:
        rows = ""
        for i, feat in enumerate(FEATURE_COLS):
            val  = patient[feat]
            norm = res["norm_vec"][i]
            flag = res["flags"].get(feat, "normal")
            flag_cls = "vital-abnormal" if flag != "normal" else "vital-normal"
            flag_txt = f"⚠ {flag}" if flag != "normal" else "✓ normal"
            flag_color = "#f85149" if flag != "normal" else "#3fb950"
            lo, hi, unit = REFERENCE_RANGES[feat]
            rows += f"""<div class='vital-card {flag_cls}'>
                <span>{FEATURE_DISPLAY[feat]}</span>
                <span style='float:right'>
                  <b>{val:.1f}</b> <span style='color:#6e7681'>{unit}</span>
                  &nbsp;|&nbsp; z={norm:+.2f}
                  &nbsp;|&nbsp; <span style='color:{flag_color}'>{flag_txt}</span>
                </span></div>"""
        st.markdown(rows, unsafe_allow_html=True)

    with col_v2:
        radar = make_radar_chart(patient, res["flags"])
        st.pyplot(radar, use_container_width=True)
        plt.close(radar)

    st.divider()

    # ── Step 2: PCA ────────────────────────────────────────────────────────
    st.markdown("### Step 2 — PCA: Eigenvalue Decomposition of Risk Factors")
    st.markdown("<small style='color:#6e7681;'>Covariance matrix Σ ∈ R¹³ˣ¹³ → eigendecomposition → top 8 principal components</small>", unsafe_allow_html=True)
    info = eigenvalue_info(pca)
    pca_fig = make_pca_viz(res["pca_vec"], info)
    st.pyplot(pca_fig, use_container_width=True)
    plt.close(pca_fig)

    top_factors = get_top_risk_factors(pca)
    st.markdown("**Top Principal Risk Factors (PC1 loadings)**")
    tf_cols = st.columns(5)
    for col, (feat, load) in zip(tf_cols, top_factors):
        with col:
            st.metric(FEATURE_DISPLAY[feat], f"{load:.3f}")

    st.divider()

    # ── Step 3: FOL / NEWS2 ────────────────────────────────────────────────
    st.markdown("### Step 3 — FOL Inference: NEWS2 + SIRS + Backward Chaining")

    col_l, col_r = st.columns([1, 1.3])
    with col_l:
        news_fig = make_news_bar(logic)
        st.pyplot(news_fig, use_container_width=True)
        plt.close(news_fig)

        # SIRS
        st.markdown("**SIRS Criteria Evaluation**")
        sirs_items = [
            ("Temperature", logic.sirs_temperature),
            ("Heart Rate",  logic.sirs_heart_rate),
            ("Respiratory", logic.sirs_respiratory),
            ("WBC",         logic.sirs_wbc),
        ]
        sirs_html = ""
        for name, fired in sirs_items:
            color = "#f85149" if fired else "#3fb950"
            sym   = "✓" if fired else "○"
            sirs_html += f"<div style='font-family:Space Mono,monospace;font-size:12px;padding:4px 0;color:{color}'>{sym} {name}</div>"
        st.markdown(sirs_html, unsafe_allow_html=True)

    with col_r:
        st.markdown("**Inference Trace (Backward Chaining)**")
        st.code(res["trace"], language="prolog")

        if logic.fired_rules:
            st.markdown("**Fired Rules**")
            for rule in logic.fired_rules:
                st.markdown(f"<div class='rule-fired'>→ {rule}</div>", unsafe_allow_html=True)

    st.divider()

    # ── Step 4: Bayesian ──────────────────────────────────────────────────
    st.markdown("### Step 4 — Bayesian Network: P(complication | vitals)")
    bayes_fig = make_bayes_bars(risks)
    st.pyplot(bayes_fig, use_container_width=True)
    plt.close(bayes_fig)

    col_b1, col_b2, col_b3 = st.columns(3)
    for col, (key, label) in zip(
        [col_b1, col_b2, col_b3],
        [("sepsis","Sepsis"),("readmission","Readmission"),("mortality","Mortality")]
    ):
        with col:
            p = risks[key]
            st.markdown(f"""
            <div class='bayes-card'>
                <div style='font-size:0.7rem;color:#6e7681;letter-spacing:0.1em;'>{label.upper()}</div>
                <div style='font-size:2rem;font-weight:700;color:{risk_color(p)};font-family:Space Mono,monospace;'>
                    {p*100:.1f}%
                </div>
                <div style='font-size:0.8rem;color:#8b949e;'>{risk_label(p)}</div>
            </div>
            """, unsafe_allow_html=True)

    st.divider()

    # ── Prolog KB ─────────────────────────────────────────────────────────
    with st.expander("📄 Prolog Knowledge Base (knowledge_base/risk_rules.pl)"):
        with open("knowledge_base/risk_rules.pl") as f:
            st.code(f.read(), language="prolog")

else:
    st.markdown("""
    <div style='text-align:center;padding:90px 0;color:#21262d;'>
        <div style='font-size:6rem;'>🏥</div>
        <div style='font-family:Space Mono,monospace;font-size:1rem;margin-top:16px;color:#30363d;'>
            Enter patient vitals and press Analyse
        </div>
        <div style='font-size:0.75rem;color:#21262d;margin-top:6px;'>
            NEWS2 · SIRS · Sepsis · Readmission · Mortality
        </div>
    </div>
    """, unsafe_allow_html=True)
