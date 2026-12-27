"""Interactive analyst mastery estimates and prerequisite-aware learning paths."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.model import (
    PREREQUISITES,
    generate_readiness_data,
    recommend_next_module,
    train_readiness_model,
)

st.set_page_config(page_title="Analyst Skill Readiness Intelligence", page_icon="L", layout="wide")
st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] { background: #07111f; color: #eef5ff; }
    [data-testid="stSidebar"] { background: #0d1b2a; }
    .lab-banner { border: 1px solid #20cddd; border-radius: 16px; padding: 1.1rem 1.4rem;
        background: linear-gradient(115deg, #102235, #0b1524); margin-bottom: 1.2rem; }
    .lab-kicker { color: #20cddd; letter-spacing: .16em; font-size: .72rem; font-weight: 700; }
    div[data-testid="stMetric"] { background: #102235; border: 1px solid #1a5663;
        border-radius: 12px; padding: .8rem; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    """
    <div class="lab-banner">
      <div class="lab-kicker">THE PREDICTIVE INTELLIGENCE LAB / PROJECT 09</div>
      <h1>Analyst Skill Readiness &amp; Learning Pathway Intelligence</h1>
      <p>Estimate synthetic topic mastery and surface a feasible next learning module.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.warning(
    "Synthetic learning demonstration. Scores do not assess employee performance, aptitude, "
    "promotion readiness, or employment suitability."
)

with st.sidebar:
    st.header("Scenario controls")
    learner_count = st.slider("Synthetic learners", 200, 900, 450, step=50)
    seed = st.number_input("Random seed", min_value=0, max_value=99_999, value=42)

data = generate_readiness_data(n_learners=learner_count, random_state=int(seed))
scored, metrics = train_readiness_model(data, random_state=int(seed))
learner_ids = sorted(scored["learner_id"].unique())
learner_id = st.sidebar.selectbox("Learner profile", learner_ids)
profile = scored[scored["learner_id"] == learner_id].copy()
recommendation = recommend_next_module(profile)
mastery_rate = data["synthetic_mastered"].mean()

kpis = st.columns(4)
kpis[0].metric("Group-holdout ROC-AUC", f"{metrics['holdout_roc_auc']:.3f}")
kpis[1].metric("Group-holdout Brier", f"{metrics['holdout_brier']:.3f}")
kpis[2].metric("Synthetic mastery rate", f"{mastery_rate:.1%}")
if recommendation is None:
    kpis[3].metric("Next prerequisite-ready module", "None")
else:
    kpis[3].metric("Next prerequisite-ready module", recommendation[0])

profile_tab, pathway_tab, workflow_tab = st.tabs(
    ["Learner profile", "Prerequisite pathway", "Technical workflow"]
)
with profile_tab:
    fig = px.bar(
        profile.sort_values("mastery_probability"),
        x="mastery_probability",
        y="topic",
        color="synthetic_mastered",
        orientation="h",
        title=f"Estimated mastery likelihood — {learner_id}",
        color_discrete_sequence=["#ff8b72", "#20cddd"],
        hover_data=["assessment_score", "practice_hours", "prerequisites_complete"],
    )
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")
    if recommendation is None:
        st.info("No unmastered module currently has all prerequisites marked mastered.")
    else:
        st.success(
            f"Suggested next module: {recommendation[0]} "
            f"(synthetic mastery probability {recommendation[1]:.1%})."
        )
    st.dataframe(profile, width="stretch", hide_index=True)

with pathway_tab:
    positions = {
        "Python foundations": (0, 3),
        "Statistics": (0, 2),
        "Linear algebra": (0, 1),
        "Probability": (1, 2),
        "Feature engineering": (1, 3),
        "Regression": (2, 2),
        "Tree models": (2, 3),
        "Model evaluation": (2, 1),
        "Unsupervised learning": (3, 1.5),
        "Neural networks": (3, 3),
    }
    figure = go.Figure()
    for topic, prerequisites in PREREQUISITES.items():
        for prerequisite in prerequisites:
            start_x, start_y = positions[prerequisite]
            end_x, end_y = positions[topic]
            figure.add_trace(
                go.Scatter(
                    x=[start_x, end_x],
                    y=[start_y, end_y],
                    mode="lines",
                    line={"color": "#416579", "width": 2},
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
    figure.add_trace(
        go.Scatter(
            x=[positions[topic][0] for topic in positions],
            y=[positions[topic][1] for topic in positions],
            text=list(positions),
            mode="markers+text",
            textposition="top center",
            marker={"size": 16, "color": "#20cddd"},
            hovertext=list(positions),
            hoverinfo="text",
            showlegend=False,
        )
    )
    figure.update_layout(
        title="Validated prerequisite DAG",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis={"visible": False},
        yaxis={"visible": False},
    )
    st.plotly_chart(figure, width="stretch")
    st.caption(
        "A module is eligible only when every listed prerequisite is synthetically mastered."
    )

with workflow_tab:
    st.subheader("Assessment-to-pathway workflow")
    st.markdown(
        """
        1. Generate fictional learner/topic assessments in prerequisite order.
        2. Fit scaled logistic regression and one-hot topic encoding.
        3. Split by learner ID so one learner cannot appear in both train and test.
        4. Compare holdout ROC-AUC and Brier score with a prior-probability baseline.
        5. Recommend the highest-readiness unmastered topic whose prerequisites are complete.
        """
    )
    st.info(
        f"Prior-baseline holdout Brier score: {metrics['baseline_brier']:.3f}. "
        "Assessment outcomes and recommendations are synthetic and are not employee evaluations."
    )

st.download_button(
    "Download synthetic learner-topic analysis",
    data=scored.to_csv(index=False).encode("utf-8"),
    file_name="synthetic_analyst_skill_readiness.csv",
    mime="text/csv",
)
st.caption("All learner identifiers, assessments, study hours, and mastery outcomes are synthetic.")
