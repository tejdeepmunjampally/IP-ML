"""app.py — Domain Forge AI Streamlit Dashboard (redesigned UI)."""
from __future__ import annotations

from io import StringIO
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yaml

ROOT = Path(__file__).parents[2]
CONFIG_PATH = ROOT / "config.yaml"
SAMPLE_PATH = ROOT / "data" / "sample" / "sample_data.csv"

# ---------------------------------------------------------------------------
# Page config — must be first Streamlit call
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Domain Forge AI",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Global CSS — dark glassmorphism theme
# ---------------------------------------------------------------------------

st.markdown("""
<style>
/* ── Base ── */
html, body, [data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    color: #e8e8f0;
    font-family: 'Segoe UI', sans-serif;
}
[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.04);
    border-right: 1px solid rgba(255,255,255,0.08);
    backdrop-filter: blur(12px);
}
[data-testid="stSidebar"] * { color: #d0d0e8 !important; }

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }

/* ── Glass card ── */
.glass {
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    backdrop-filter: blur(14px);
    margin-bottom: 1.2rem;
}

/* ── Metric cards ── */
.metric-card {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 14px;
    padding: 1.1rem 1.4rem;
    text-align: center;
    backdrop-filter: blur(10px);
    transition: transform .2s;
}
.metric-card:hover { transform: translateY(-3px); }
.metric-card .val {
    font-size: 2.2rem;
    font-weight: 700;
    background: linear-gradient(90deg, #a78bfa, #60a5fa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.metric-card .lbl {
    font-size: 0.82rem;
    color: #9999bb;
    margin-top: 0.2rem;
    letter-spacing: .04em;
    text-transform: uppercase;
}

/* ── Section heading ── */
.section-heading {
    font-size: 1.25rem;
    font-weight: 700;
    letter-spacing: .03em;
    margin: 0.6rem 0 1rem;
    color: #c4b5fd;
    border-left: 4px solid #7c3aed;
    padding-left: 0.7rem;
}

/* ── Priority badge ── */
.badge {
    display: inline-block;
    padding: 0.22rem 0.75rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: .05em;
}
.badge-HIGH   { background:#7f1d1d; color:#fca5a5; border:1px solid #ef4444; }
.badge-MEDIUM { background:#78350f; color:#fcd34d; border:1px solid #f59e0b; }
.badge-LOW    { background:#14532d; color:#86efac; border:1px solid #22c55e; }

/* ── Domain card row ── */
.domain-row {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 10px;
    padding: 0.7rem 1rem;
    margin-bottom: 0.45rem;
    display: flex;
    align-items: center;
    gap: 1rem;
    transition: background .2s;
}
.domain-row:hover { background: rgba(255,255,255,0.09); }
.domain-name { font-weight: 600; font-size: 0.95rem; flex: 1; color: #e2e2f5; }
.score-bar-wrap { flex: 2; }
.score-bar-bg {
    background: rgba(255,255,255,0.08);
    border-radius: 999px;
    height: 8px;
    overflow: hidden;
}
.score-bar-fill {
    height: 8px;
    border-radius: 999px;
    background: linear-gradient(90deg, #7c3aed, #60a5fa);
}
.score-val { font-size: 0.88rem; color: #a78bfa; font-weight: 700; min-width: 3.5rem; text-align:right; }

/* ── Sim result card ── */
.sim-card {
    background: rgba(124,58,237,0.12);
    border: 1px solid rgba(124,58,237,0.3);
    border-radius: 14px;
    padding: 1.3rem 1.6rem;
}
.sim-domain { font-size: 1rem; font-weight: 700; color: #c4b5fd; margin-bottom: 1rem; }
.sim-row { display: flex; justify-content: space-between; margin-bottom: 0.6rem; }
.sim-label { font-size: 0.8rem; color: #9999bb; text-transform: uppercase; letter-spacing:.04em; }
.sim-value { font-size: 1.4rem; font-weight: 700; }

/* ── Download button ── */
[data-testid="stDownloadButton"] > button {
    background: linear-gradient(135deg, #7c3aed, #4f46e5) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.6rem 1.8rem !important;
    font-weight: 600 !important;
    letter-spacing: .03em !important;
    transition: opacity .2s !important;
}
[data-testid="stDownloadButton"] > button:hover { opacity: 0.85 !important; }

/* ── Slider & select ── */
[data-testid="stSlider"] > div > div { color: #a78bfa !important; }
[data-testid="stSelectbox"] label { color: #c4b5fd !important; }

/* ── Plotly transparent bg ── */
.js-plotly-plot .plotly { background: transparent !important; }

/* ── Sidebar radio ── */
[data-testid="stRadio"] label { font-size: 0.9rem !important; }

/* ── Expander ── */
[data-testid="stExpander"] {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 10px !important;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Plotly dark template shared across charts
# ---------------------------------------------------------------------------

PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(255,255,255,0.03)",
    font=dict(color="#d0d0e8", family="Segoe UI"),
    xaxis=dict(gridcolor="rgba(255,255,255,0.07)", zerolinecolor="rgba(255,255,255,0.1)"),
    yaxis=dict(gridcolor="rgba(255,255,255,0.07)", zerolinecolor="rgba(255,255,255,0.1)"),
    legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="rgba(255,255,255,0.1)", borderwidth=1),
    margin=dict(l=10, r=20, t=50, b=10),
)

PRIORITY_COLORS = {"HIGH": "#ef4444", "MEDIUM": "#f59e0b", "LOW": "#22c55e"}
CLUSTER_COLORS  = {"high_value": "#34d399", "drop_off": "#fb923c", "low_value": "#f87171"}

# ---------------------------------------------------------------------------
# Cached helpers
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _load_config() -> dict:
    """Load and cache config.yaml."""
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


@st.cache_data(show_spinner=False)
def run_pipeline(csv_bytes: bytes) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full ML pipeline and return (clustered_df, ranked_df)."""
    import sys
    sys.path.insert(0, str(ROOT))

    from src.ingestion.data_loader import validate_columns, validate_numeric_ranges
    from src.preprocessing.cleaner import clean
    from src.models.clustering import run_clustering
    from src.models.predictor import _derive_churn_risk
    from src.models.scorer import score_domains
    from src.recommendation.ranker import rank_domains

    raw_df = pd.read_csv(StringIO(csv_bytes.decode("utf-8")))
    validate_columns(raw_df)
    validate_numeric_ranges(raw_df)

    clean_df      = clean(raw_df)
    clustered_df  = run_clustering(clean_df, config_path=CONFIG_PATH)
    clustered_df  = _derive_churn_risk(clustered_df)
    scored_df     = score_domains(clustered_df, config_path=CONFIG_PATH)
    ranked_df     = rank_domains(scored_df, config_path=CONFIG_PATH)

    return clustered_df, ranked_df

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### 🔥 Domain Forge AI")
    st.markdown("<hr style='border-color:rgba(255,255,255,0.1)'>", unsafe_allow_html=True)

    use_sample = st.radio("Data source", ["Sample dataset", "Upload CSV"], index=0)

    uploaded_file = None
    if use_sample == "Upload CSV":
        uploaded_file = st.file_uploader(
            "Upload analytics CSV", type=["csv"],
            help="Columns required: domain, session_id, traffic, conversion_rate, "
                 "bounce_rate, ltv, error_rate, click_path",
        )

    st.markdown("<hr style='border-color:rgba(255,255,255,0.1)'>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:0.75rem; color:#6666aa; line-height:1.6'>
        <b style='color:#9999cc'>Pipeline</b><br>
        K-Means clustering (k=3)<br>
        Random Forest predictor<br>
        Weighted impact scoring<br>
        Priority ranking<br><br>
        <b style='color:#9999cc'>Team Paradise</b><br>
        Vignan Institute of Technology<br>and Science
    </div>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Hero header
# ---------------------------------------------------------------------------

st.markdown("""
<div style='text-align:center; padding: 2rem 0 1.5rem'>
    <div style='font-size:3rem; margin-bottom:0.3rem'>🔥</div>
    <h1 style='
        font-size: 2.8rem;
        font-weight: 800;
        margin: 0;
        background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -0.02em;
    '>Domain Forge AI</h1>
    <p style='color:#7777aa; font-size:1rem; margin-top:0.4rem; letter-spacing:.05em'>
        ML-POWERED DOMAIN PRIORITIZATION FOR REDESIGN DECISIONS
    </p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

if use_sample == "Sample dataset":
    csv_bytes = SAMPLE_PATH.read_bytes()
else:
    if uploaded_file is None:
        st.markdown("""
        <div class='glass' style='text-align:center; padding:2.5rem'>
            <div style='font-size:2.5rem'>📂</div>
            <p style='color:#9999cc; margin-top:0.5rem'>Upload a CSV file from the sidebar to begin</p>
        </div>
        """, unsafe_allow_html=True)
        st.stop()
    csv_bytes = uploaded_file.read()

with st.spinner("⚙️ Running ML pipeline…"):
    try:
        clustered_df, ranked_df = run_pipeline(csv_bytes)
    except Exception as exc:
        st.error(f"Pipeline error: {exc}")
        st.stop()

raw_preview = pd.read_csv(StringIO(csv_bytes.decode("utf-8")))
cfg     = _load_config()
weights = cfg["impact_score"]["weights"]

high_n = int((ranked_df["priority"] == "HIGH").sum())
med_n  = int((ranked_df["priority"] == "MEDIUM").sum())
low_n  = int((ranked_df["priority"] == "LOW").sum())
top_score = float(ranked_df["impact_score"].max())

# ---------------------------------------------------------------------------
# KPI strip
# ---------------------------------------------------------------------------

k1, k2, k3, k4, k5 = st.columns(5)
kpi_data = [
    (k1, str(len(raw_preview)),              "Total Sessions"),
    (k2, str(raw_preview["domain"].nunique()), "Domains Analysed"),
    (k3, str(high_n),                         "HIGH Priority"),
    (k4, str(med_n),                          "MEDIUM Priority"),
    (k5, f"{top_score:.3f}",                  "Top Impact Score"),
]
for col, val, label in kpi_data:
    with col:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='val'>{val}</div>
            <div class='lbl'>{label}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Section 1 — Raw data preview
# ---------------------------------------------------------------------------

with st.expander("📋  Raw Data Preview", expanded=False):
    st.dataframe(raw_preview, width="stretch", height=220)

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Section 2 — Domain Priority Rankings (custom cards)
# ---------------------------------------------------------------------------

st.markdown("<div class='section-heading'>📊  Domain Priority Rankings</div>", unsafe_allow_html=True)

display_cols = ["domain", "impact_score", "priority", "traffic",
                "conversion_rate", "ltv", "churn_risk", "error_rate"]
present_cols = [c for c in display_cols if c in ranked_df.columns]

st.markdown("<div class='glass'>", unsafe_allow_html=True)
for _, row in ranked_df.iterrows():
    pct = int(row["impact_score"] * 100)
    badge_cls = f"badge-{row['priority']}"
    st.markdown(f"""
    <div class='domain-row'>
        <div class='domain-name'>🌐 {row['domain']}</div>
        <div class='score-bar-wrap'>
            <div class='score-bar-bg'>
                <div class='score-bar-fill' style='width:{pct}%'></div>
            </div>
        </div>
        <div class='score-val'>{row['impact_score']:.4f}</div>
        <span class='badge {badge_cls}'>{row['priority']}</span>
    </div>
    """, unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)

# Priority summary badges
b1, b2, b3 = st.columns(3)
for col, label, count, cls in [
    (b1, "HIGH Priority",   high_n, "badge-HIGH"),
    (b2, "MEDIUM Priority", med_n,  "badge-MEDIUM"),
    (b3, "LOW Priority",    low_n,  "badge-LOW"),
]:
    with col:
        st.markdown(f"""
        <div class='glass' style='text-align:center; padding:1rem'>
            <div style='font-size:1.9rem; font-weight:800; color:#e2e2f5'>{count}</div>
            <span class='badge {cls}'>{label}</span>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Section 3 — Bar chart + Section 4 — Scatter (side by side)
# ---------------------------------------------------------------------------

st.markdown("<div class='section-heading'>📈  Visual Analytics</div>", unsafe_allow_html=True)

chart_l, chart_r = st.columns(2)

with chart_l:
    bar_df = ranked_df[["domain", "impact_score", "priority"]].copy()
    bar_df["short"] = bar_df["domain"].str.replace(".example.com", "", regex=False)

    fig_bar = px.bar(
        bar_df.sort_values("impact_score"),
        x="impact_score", y="short",
        color="priority",
        color_discrete_map=PRIORITY_COLORS,
        orientation="h",
        text="impact_score",
        labels={"impact_score": "Impact Score", "short": ""},
        title="Impact Score by Domain",
    )
    fig_bar.update_traces(
        texttemplate="%{text:.3f}",
        textposition="outside",
        textfont_color="#d0d0e8",
        marker_line_width=0,
    )
    fig_bar.update_layout(
        **PLOT_LAYOUT,
        height=380,
        xaxis_range=[0, 1.12],
        showlegend=True,
        title_font_size=14,
    )
    fig_bar.add_vline(x=0.7, line_dash="dot", line_color="#ef4444", line_width=1.5,
                      annotation_text="HIGH", annotation_font_color="#ef4444",
                      annotation_position="top right")
    fig_bar.add_vline(x=0.4, line_dash="dot", line_color="#f59e0b", line_width=1.5,
                      annotation_text="MED", annotation_font_color="#f59e0b",
                      annotation_position="bottom right")
    st.plotly_chart(fig_bar, width="stretch")

with chart_r:
    fig_scatter = px.scatter(
        clustered_df,
        x="traffic", y="conversion_rate",
        color="cluster_label",
        color_discrete_map=CLUSTER_COLORS,
        hover_data=["domain", "ltv", "bounce_rate"],
        labels={
            "traffic": "Traffic (norm.)",
            "conversion_rate": "Conversion Rate (norm.)",
            "cluster_label": "Cluster",
        },
        title="Traffic vs Conversion Rate",
        opacity=0.75,
    )
    fig_scatter.update_traces(marker=dict(size=9, line=dict(width=0.5, color="rgba(0,0,0,0.3)")))
    fig_scatter.update_layout(**PLOT_LAYOUT, height=380, title_font_size=14)
    st.plotly_chart(fig_scatter, width="stretch")

# Cluster breakdown donut
st.markdown("<br>", unsafe_allow_html=True)
cluster_counts = clustered_df["cluster_label"].value_counts().reset_index()
cluster_counts.columns = ["Cluster", "Sessions"]

d1, d2 = st.columns([1, 2])
with d1:
    fig_donut = go.Figure(go.Pie(
        labels=cluster_counts["Cluster"],
        values=cluster_counts["Sessions"],
        hole=0.6,
        marker=dict(colors=[CLUSTER_COLORS.get(c, "#888") for c in cluster_counts["Cluster"]],
                    line=dict(color="rgba(0,0,0,0.3)", width=2)),
        textinfo="label+percent",
        textfont=dict(color="#d0d0e8", size=12),
    ))
    fig_donut.update_layout(
        **PLOT_LAYOUT,
        height=280,
        title="Cluster Split",
        title_font_size=13,
        showlegend=False,
        annotations=[dict(text="Clusters", x=0.5, y=0.5, font_size=13,
                          font_color="#9999cc", showarrow=False)],
    )
    st.plotly_chart(fig_donut, width="stretch")

with d2:
    cluster_summary = (
        clustered_df.groupby("cluster_label")[
            ["traffic", "conversion_rate", "ltv", "churn_risk", "error_rate"]
        ].mean().round(3).reset_index()
    )
    cluster_summary.columns = ["Cluster", "Traffic", "Conv Rate", "LTV", "Churn Risk", "Error Rate"]

    fig_radar_list = []
    cats = ["Traffic", "Conv Rate", "LTV", "Churn Risk", "Error Rate"]
    for _, crow in cluster_summary.iterrows():
        vals = [crow[c] for c in cats] + [crow[cats[0]]]
        fig_radar_list.append(
            go.Scatterpolar(
                r=vals,
                theta=cats + [cats[0]],
                fill="toself",
                name=crow["Cluster"],
                line_color=CLUSTER_COLORS.get(crow["Cluster"], "#888"),
                fillcolor=CLUSTER_COLORS.get(crow["Cluster"], "#888").replace(")", ",0.15)").replace("rgb", "rgba") if "rgb" in CLUSTER_COLORS.get(crow["Cluster"], "#888") else CLUSTER_COLORS.get(crow["Cluster"], "#888") + "26",
            )
        )
    fig_radar = go.Figure(fig_radar_list)
    fig_radar.update_layout(
        **PLOT_LAYOUT,
        height=280,
        title="Cluster Radar Profile",
        title_font_size=13,
        polar=dict(
            bgcolor="rgba(255,255,255,0.03)",
            radialaxis=dict(visible=True, range=[0, 1], color="#555577",
                            gridcolor="rgba(255,255,255,0.08)"),
            angularaxis=dict(color="#9999bb", gridcolor="rgba(255,255,255,0.08)"),
        ),
    )
    st.plotly_chart(fig_radar, width="stretch")

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Section 5 — What-If Simulator
# ---------------------------------------------------------------------------

st.markdown("<div class='section-heading'>🧪  What-If Redesign Simulator</div>", unsafe_allow_html=True)

from src.recommendation.ranker import simulate_redesign  # noqa: E402

sim_left, sim_right = st.columns([1, 1])

with sim_left:
    st.markdown("<div class='glass'>", unsafe_allow_html=True)
    selected_domain = st.selectbox("🌐  Select domain", ranked_df["domain"].tolist())
    delta_conv = st.slider("📈  Conversion rate delta", -0.20, 0.40, 0.05, 0.01, format="%.2f",
                           help="+0.05 = +5 percentage points after redesign")
    delta_err  = st.slider("🐛  Error rate delta",      -0.20, 0.10, -0.02, 0.01, format="%.2f",
                           help="-0.02 = 2pp fewer errors after redesign")
    avg_ltv    = st.number_input("💰  Avg LTV per session ($)", 1.0, 10000.0, 150.0, 10.0)
    st.markdown("</div>", unsafe_allow_html=True)

sim_result = simulate_redesign(
    ranked_df, domain=selected_domain, weights=weights,
    delta_conversion=delta_conv, delta_error=delta_err, avg_ltv=avg_ltv,
)

score_up   = sim_result.score_delta >= 0
rev_up     = sim_result.revenue_delta >= 0
score_col  = "#34d399" if score_up else "#f87171"
rev_col    = "#34d399" if rev_up   else "#f87171"
arrow      = "▲" if score_up else "▼"
rev_arrow  = "▲" if rev_up   else "▼"

with sim_right:
    st.markdown(f"""
    <div class='sim-card'>
        <div class='sim-domain'>🌐 {selected_domain}</div>

        <div class='sim-row'>
            <div>
                <div class='sim-label'>Original Score</div>
                <div class='sim-value' style='color:#a78bfa'>{sim_result.original_score:.4f}</div>
            </div>
            <div style='font-size:1.8rem; color:#555577; align-self:center'>→</div>
            <div>
                <div class='sim-label'>New Score</div>
                <div class='sim-value' style='color:{score_col}'>{sim_result.new_score:.4f}</div>
            </div>
            <div>
                <div class='sim-label'>Delta</div>
                <div class='sim-value' style='color:{score_col}; font-size:1.1rem'>
                    {arrow} {abs(sim_result.score_delta):.4f}
                </div>
            </div>
        </div>

        <div style='margin-top:1rem; padding-top:1rem; border-top:1px solid rgba(255,255,255,0.08)'>
            <div class='sim-label'>Estimated Revenue Impact</div>
            <div style='font-size:2rem; font-weight:800; color:{rev_col}; margin-top:0.2rem'>
                {rev_arrow} ${abs(sim_result.revenue_delta):,.2f}
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Gauge
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=sim_result.new_score,
        delta={"reference": sim_result.original_score, "valueformat": ".4f",
               "increasing": {"color": "#34d399"}, "decreasing": {"color": "#f87171"}},
        number={"valueformat": ".4f", "font": {"color": "#e2e2f5", "size": 28}},
        gauge={
            "axis": {"range": [0, 1], "tickcolor": "#555577",
                     "tickfont": {"color": "#9999bb"}},
            "bar": {"color": score_col, "thickness": 0.25},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0.0, 0.4], "color": "rgba(34,197,94,0.12)"},
                {"range": [0.4, 0.7], "color": "rgba(245,158,11,0.12)"},
                {"range": [0.7, 1.0], "color": "rgba(239,68,68,0.12)"},
            ],
            "threshold": {
                "line": {"color": "#a78bfa", "width": 3},
                "thickness": 0.75,
                "value": sim_result.original_score,
            },
        },
        title={"text": "Impact Score", "font": {"color": "#9999cc", "size": 13}},
    ))
    fig_gauge.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#d0d0e8"),
        height=230,
        margin=dict(l=20, r=20, t=50, b=10),
    )
    st.plotly_chart(fig_gauge, width="stretch")

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Footer — Download
# ---------------------------------------------------------------------------

st.markdown("<div class='section-heading'>⬇️  Export Recommendations</div>", unsafe_allow_html=True)
st.markdown("<div class='glass'>", unsafe_allow_html=True)

download_df = ranked_df[present_cols].copy()
for col in ["impact_score", "traffic", "conversion_rate", "ltv", "churn_risk", "error_rate"]:
    if col in download_df.columns:
        download_df[col] = download_df[col].round(4)

csv_out = download_df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="⬇️  Download ranked domains as CSV",
    data=csv_out,
    file_name="domain_forge_recommendations.csv",
    mime="text/csv",
)
st.markdown("</div>", unsafe_allow_html=True)

st.markdown("""
<div style='text-align:center; color:#44445a; font-size:0.78rem; padding: 2rem 0 1rem'>
    🔥 Domain Forge AI &nbsp;·&nbsp; Team Paradise &nbsp;·&nbsp;
    Vignan Institute of Technology and Science
</div>
""", unsafe_allow_html=True)
