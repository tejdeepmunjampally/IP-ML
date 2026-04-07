"""app.py — Domain Forge AI Streamlit Dashboard.

Sections:
    1. Upload CSV or use sample data
    2. Domain Priority Table (color-coded HIGH / MEDIUM / LOW)
    3. Bar chart — Impact Score per domain
    4. Scatter — Traffic vs Conversion Rate (colored by cluster)
    5. What-If Redesign Simulator
    Footer: Download ranked recommendations as CSV
"""
from __future__ import annotations

from io import StringIO
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yaml

# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

ROOT = Path(__file__).parents[2]
CONFIG_PATH = ROOT / "config.yaml"
SAMPLE_PATH = ROOT / "data" / "sample" / "sample_data.csv"

# ---------------------------------------------------------------------------
# Cached pipeline functions
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def _load_config() -> dict:
    """Load and cache config.yaml."""
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


@st.cache_data(show_spinner=False)
def run_pipeline(csv_bytes: bytes) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full ML pipeline on the uploaded (or sample) CSV bytes.

    Args:
        csv_bytes: Raw bytes of the input CSV file.

    Returns:
        Tuple of (row_level clustered DataFrame, ranked per-domain DataFrame).
    """
    import sys
    sys.path.insert(0, str(ROOT))

    from src.ingestion.data_loader import load_and_validate
    from src.preprocessing.cleaner import clean
    from src.models.clustering import run_clustering
    from src.models.predictor import _derive_churn_risk
    from src.models.scorer import score_domains
    from src.recommendation.ranker import rank_domains

    raw_df = pd.read_csv(StringIO(csv_bytes.decode("utf-8")))

    # Validate and clean
    from src.ingestion.data_loader import validate_columns, validate_numeric_ranges
    validate_columns(raw_df)
    validate_numeric_ranges(raw_df)

    clean_df = clean(raw_df)
    clustered_df = run_clustering(clean_df, config_path=CONFIG_PATH)
    clustered_df = _derive_churn_risk(clustered_df)

    scored_df = score_domains(clustered_df, config_path=CONFIG_PATH)
    ranked_df = rank_domains(scored_df, config_path=CONFIG_PATH)

    return clustered_df, ranked_df


# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------

PRIORITY_COLORS = {"HIGH": "#e74c3c", "MEDIUM": "#f39c12", "LOW": "#27ae60"}
CLUSTER_COLORS = {
    "high_value": "#2ecc71",
    "drop_off": "#e67e22",
    "low_value": "#e74c3c",
}


def _priority_row_style(priority: str) -> str:
    """Return a CSS background-color string for the given priority label."""
    colors = {"HIGH": "#fdecea", "MEDIUM": "#fef9e7", "LOW": "#eafaf1"}
    return colors.get(priority, "")


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Domain Forge AI",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div style='text-align:center; padding: 1rem 0 0.5rem'>
        <h1 style='font-size:2.6rem; margin-bottom:0'>🔥 Domain Forge AI</h1>
        <p style='color:#888; font-size:1.05rem; margin-top:0.2rem'>
            ML-powered domain prioritization for redesign decisions
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.divider()

# ---------------------------------------------------------------------------
# Sidebar — data source
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Data Source")
    use_sample = st.radio(
        "Choose input",
        ["Use sample data", "Upload CSV"],
        index=0,
    )

    uploaded_file = None
    if use_sample == "Upload CSV":
        uploaded_file = st.file_uploader(
            "Upload analytics CSV",
            type=["csv"],
            help="Must contain columns: domain, session_id, traffic, "
                 "conversion_rate, bounce_rate, ltv, error_rate, click_path",
        )

    st.divider()
    st.caption("Team Paradise · Vignan Institute of Technology and Science")

# ---------------------------------------------------------------------------
# Section 1 — Load data
# ---------------------------------------------------------------------------

st.subheader("1 · Data Ingestion")

if use_sample == "Use sample data":
    csv_bytes = SAMPLE_PATH.read_bytes()
    st.success(f"Using sample dataset — {SAMPLE_PATH.name}")
else:
    if uploaded_file is None:
        st.info("Upload a CSV file from the sidebar to begin.")
        st.stop()
    csv_bytes = uploaded_file.read()
    st.success(f"Loaded: **{uploaded_file.name}**")

with st.spinner("Running ML pipeline…"):
    try:
        clustered_df, ranked_df = run_pipeline(csv_bytes)
    except Exception as exc:
        st.error(f"Pipeline error: {exc}")
        st.stop()

raw_preview = pd.read_csv(StringIO(csv_bytes.decode("utf-8")))
with st.expander("Raw data preview", expanded=False):
    st.dataframe(raw_preview, use_container_width=True)

col_a, col_b, col_c = st.columns(3)
col_a.metric("Total Sessions", len(raw_preview))
col_b.metric("Unique Domains", raw_preview["domain"].nunique())
col_c.metric("Domains Ranked", len(ranked_df))

st.divider()

# ---------------------------------------------------------------------------
# Section 2 — Domain Priority Table
# ---------------------------------------------------------------------------

st.subheader("2 · Domain Priority Rankings")

display_cols = ["domain", "impact_score", "priority", "traffic",
                "conversion_rate", "ltv", "churn_risk", "error_rate"]
present_cols = [c for c in display_cols if c in ranked_df.columns]
table_df = ranked_df[present_cols].copy()

# Round numeric columns for display
for col in ["impact_score", "traffic", "conversion_rate", "ltv",
            "churn_risk", "error_rate"]:
    if col in table_df.columns:
        table_df[col] = table_df[col].round(4)


def _highlight_priority(row: pd.Series) -> list[str]:
    color = _priority_row_style(row.get("priority", ""))
    return [f"background-color: {color}" if color else ""] * len(row)


styled = table_df.style.apply(_highlight_priority, axis=1)
st.dataframe(styled, use_container_width=True, height=380)

# Priority breakdown pills
high_n = (ranked_df["priority"] == "HIGH").sum()
med_n = (ranked_df["priority"] == "MEDIUM").sum()
low_n = (ranked_df["priority"] == "LOW").sum()

c1, c2, c3 = st.columns(3)
c1.metric("🔴 HIGH priority", high_n)
c2.metric("🟡 MEDIUM priority", med_n)
c3.metric("🟢 LOW priority", low_n)

st.divider()

# ---------------------------------------------------------------------------
# Section 3 — Bar chart: Impact Score per domain
# ---------------------------------------------------------------------------

st.subheader("3 · Impact Score by Domain")

bar_df = ranked_df[["domain", "impact_score", "priority"]].copy()
bar_df["short_domain"] = bar_df["domain"].str.replace(".example.com", "", regex=False)

fig_bar = px.bar(
    bar_df.sort_values("impact_score"),
    x="impact_score",
    y="short_domain",
    color="priority",
    color_discrete_map=PRIORITY_COLORS,
    orientation="h",
    labels={"impact_score": "Impact Score", "short_domain": "Domain"},
    title="Domain Impact Score (higher = higher redesign priority)",
    text="impact_score",
)
fig_bar.update_traces(texttemplate="%{text:.3f}", textposition="outside")
fig_bar.update_layout(
    xaxis_range=[0, 1.05],
    legend_title="Priority",
    height=420,
    margin=dict(l=10, r=30, t=50, b=10),
)
fig_bar.add_vline(x=0.7, line_dash="dash", line_color="#e74c3c",
                  annotation_text="HIGH threshold", annotation_position="top right")
fig_bar.add_vline(x=0.4, line_dash="dash", line_color="#f39c12",
                  annotation_text="MEDIUM threshold", annotation_position="top right")
st.plotly_chart(fig_bar, use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# Section 4 — Scatter: Traffic vs Conversion Rate (by cluster)
# ---------------------------------------------------------------------------

st.subheader("4 · Traffic vs Conversion Rate (by Cluster)")

scatter_df = clustered_df.copy()
scatter_df["short_domain"] = scatter_df["domain"].str.replace(
    ".example.com", "", regex=False
)

fig_scatter = px.scatter(
    scatter_df,
    x="traffic",
    y="conversion_rate",
    color="cluster_label",
    color_discrete_map=CLUSTER_COLORS,
    hover_data=["domain", "ltv", "bounce_rate", "error_rate"],
    labels={
        "traffic": "Traffic (normalised)",
        "conversion_rate": "Conversion Rate (normalised)",
        "cluster_label": "Cluster",
    },
    title="Session-level Traffic vs Conversion Rate",
    opacity=0.65,
)
fig_scatter.update_traces(marker=dict(size=7))
fig_scatter.update_layout(height=450, margin=dict(l=10, r=10, t=50, b=10))
st.plotly_chart(fig_scatter, use_container_width=True)

# Cluster summary table
cluster_summary = (
    clustered_df.groupby("cluster_label")[
        ["traffic", "conversion_rate", "ltv", "churn_risk"]
    ]
    .mean()
    .round(3)
    .reset_index()
    .rename(columns={"cluster_label": "Cluster"})
)
with st.expander("Cluster summary statistics"):
    st.dataframe(cluster_summary, use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# Section 5 — What-If Redesign Simulator
# ---------------------------------------------------------------------------

st.subheader("5 · What-If Redesign Simulator")
st.caption(
    "Adjust conversion rate and error rate deltas to preview the impact "
    "on the Domain Impact Score and estimated revenue."
)

cfg = _load_config()
weights = cfg["impact_score"]["weights"]

sim_col, result_col = st.columns([1, 1])

with sim_col:
    selected_domain = st.selectbox(
        "Select domain to simulate",
        options=ranked_df["domain"].tolist(),
    )

    delta_conv = st.slider(
        "Conversion rate change (pp)",
        min_value=-0.20,
        max_value=0.40,
        value=0.05,
        step=0.01,
        format="%.2f",
        help="Positive = improvement after redesign",
    )

    delta_err = st.slider(
        "Error rate change (pp)",
        min_value=-0.20,
        max_value=0.10,
        value=-0.02,
        step=0.01,
        format="%.2f",
        help="Negative = fewer errors after redesign",
    )

    avg_ltv = st.number_input(
        "Average LTV per converted session ($)",
        min_value=1.0,
        max_value=10000.0,
        value=150.0,
        step=10.0,
    )

from src.recommendation.ranker import simulate_redesign  # noqa: E402

sim_result = simulate_redesign(
    ranked_df,
    domain=selected_domain,
    weights=weights,
    delta_conversion=delta_conv,
    delta_error=delta_err,
    avg_ltv=avg_ltv,
)

with result_col:
    st.markdown("#### Simulation Results")

    score_color = "#2ecc71" if sim_result.score_delta >= 0 else "#e74c3c"
    rev_color = "#2ecc71" if sim_result.revenue_delta >= 0 else "#e74c3c"
    arrow = "▲" if sim_result.score_delta >= 0 else "▼"

    st.markdown(
        f"""
        <div style='background:#f8f9fa; border-radius:10px; padding:1.2rem 1.5rem'>
            <p style='margin:0; font-size:0.9rem; color:#555'>Domain</p>
            <p style='margin:0 0 0.8rem; font-size:1.1rem; font-weight:600'>{selected_domain}</p>
            <p style='margin:0; font-size:0.9rem; color:#555'>Impact Score</p>
            <p style='margin:0 0 0.8rem'>
                <span style='font-size:1.6rem; font-weight:700'>{sim_result.original_score:.4f}</span>
                &nbsp;→&nbsp;
                <span style='font-size:1.6rem; font-weight:700; color:{score_color}'>{sim_result.new_score:.4f}</span>
                &nbsp;
                <span style='color:{score_color}; font-weight:600'>{arrow} {abs(sim_result.score_delta):.4f}</span>
            </p>
            <p style='margin:0; font-size:0.9rem; color:#555'>Estimated Revenue Delta</p>
            <p style='margin:0; font-size:1.4rem; font-weight:700; color:{rev_color}'>
                ${sim_result.revenue_delta:+.2f}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Gauge chart for new score
    fig_gauge = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=sim_result.new_score,
            delta={"reference": sim_result.original_score, "valueformat": ".4f"},
            number={"valueformat": ".4f"},
            gauge={
                "axis": {"range": [0, 1]},
                "bar": {"color": score_color},
                "steps": [
                    {"range": [0, 0.4], "color": "#eafaf1"},
                    {"range": [0.4, 0.7], "color": "#fef9e7"},
                    {"range": [0.7, 1.0], "color": "#fdecea"},
                ],
                "threshold": {
                    "line": {"color": "#333", "width": 3},
                    "thickness": 0.75,
                    "value": sim_result.original_score,
                },
            },
            title={"text": "New Impact Score"},
        )
    )
    fig_gauge.update_layout(height=260, margin=dict(l=20, r=20, t=40, b=10))
    st.plotly_chart(fig_gauge, use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# Footer — CSV download
# ---------------------------------------------------------------------------

st.subheader("Download Recommendations")

download_df = ranked_df[present_cols].copy()
for col in ["impact_score", "traffic", "conversion_rate", "ltv",
            "churn_risk", "error_rate"]:
    if col in download_df.columns:
        download_df[col] = download_df[col].round(4)

csv_out = download_df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download ranked domains as CSV",
    data=csv_out,
    file_name="domain_forge_recommendations.csv",
    mime="text/csv",
)

st.markdown(
    "<p style='text-align:center; color:#aaa; font-size:0.8rem; margin-top:2rem'>"
    "Domain Forge AI · Team Paradise · Vignan Institute of Technology and Science"
    "</p>",
    unsafe_allow_html=True,
)
