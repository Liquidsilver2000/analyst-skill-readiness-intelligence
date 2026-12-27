"""Synthetic assessment-based mastery modeling and prerequisite-aware next steps."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PREREQUISITES = {
    "Python foundations": set(),
    "Statistics": set(),
    "Linear algebra": set(),
    "Probability": {"Statistics"},
    "Feature engineering": {"Python foundations"},
    "Regression": {"Statistics", "Linear algebra", "Probability"},
    "Tree models": {"Feature engineering", "Statistics"},
    "Model evaluation": {"Statistics", "Probability"},
    "Unsupervised learning": {"Statistics", "Linear algebra"},
    "Neural networks": {"Python foundations", "Linear algebra", "Probability"},
}
TOPIC_ORDER = list(PREREQUISITES)
NUMERIC_FEATURES = [
    "assessment_score",
    "practice_hours",
    "prerequisites_complete",
    "topic_difficulty",
]
TARGET = "synthetic_mastered"


def generate_readiness_data(
    n_learners: int = 450, random_state: int = 42
) -> pd.DataFrame:
    """Generate fictional assessment histories in prerequisite order."""
    if n_learners < 100:
        raise ValueError("n_learners must be at least 100.")
    rng = np.random.default_rng(random_state)
    difficulties = dict(zip(TOPIC_ORDER, rng.uniform(0.2, 1.0, len(TOPIC_ORDER))))
    rows: list[dict[str, object]] = []
    for learner_index in range(n_learners):
        mastered_topics: set[str] = set()
        learner_ability = rng.normal(0, 0.65)
        learner_id = f"LEARNER-{learner_index + 1:04d}"
        for topic in TOPIC_ORDER:
            prerequisites_complete = float(PREREQUISITES[topic].issubset(mastered_topics))
            assessment = float(np.clip(rng.normal(62 + learner_ability * 10, 16), 0, 100))
            practice = float(rng.gamma(2.0, 2.3))
            difficulty = float(difficulties[topic])
            log_odds = (
                -1.0
                + (assessment - 50) / 18
                + practice * 0.16
                + prerequisites_complete * 0.7
                - difficulty * 0.25
            )
            probability = 1 / (1 + np.exp(-np.clip(log_odds, -10, 10)))
            mastered = bool(rng.random() < probability)
            if mastered:
                mastered_topics.add(topic)
            rows.append(
                {
                    "learner_id": learner_id,
                    "topic": topic,
                    "assessment_score": round(assessment, 2),
                    "practice_hours": round(practice, 2),
                    "prerequisites_complete": int(prerequisites_complete),
                    "topic_difficulty": round(difficulty, 3),
                    TARGET: int(mastered),
                }
            )
    return pd.DataFrame(rows)


def _pipeline() -> Pipeline:
    columns = ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("topic", OneHotEncoder(handle_unknown="ignore"), ["topic"]),
        ]
    )
    return make_pipeline(columns, LogisticRegression(max_iter=500, random_state=42))


def train_readiness_model(
    data: pd.DataFrame, random_state: int = 42
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Evaluate on learners held out as groups, then fit for scenario scoring."""
    features = NUMERIC_FEATURES + ["topic"]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=random_state)
    train_index, test_index = next(
        splitter.split(data[features], data[TARGET], groups=data["learner_id"])
    )
    train, test = data.iloc[train_index], data.iloc[test_index]
    model = _pipeline()
    model.fit(train[features], train[TARGET])
    probability = model.predict_proba(test[features])[:, 1]
    baseline = DummyClassifier(strategy="prior").fit(train[features], train[TARGET])
    baseline_probability = baseline.predict_proba(test[features])[:, 1]
    metrics = {
        "holdout_roc_auc": float(roc_auc_score(test[TARGET], probability)),
        "holdout_brier": float(brier_score_loss(test[TARGET], probability)),
        "baseline_brier": float(brier_score_loss(test[TARGET], baseline_probability)),
    }
    final_model = _pipeline()
    final_model.fit(data[features], data[TARGET])
    scored = data.copy()
    scored["mastery_probability"] = final_model.predict_proba(data[features])[:, 1]
    return scored, metrics


def recommend_next_module(profile: pd.DataFrame) -> tuple[str, float] | None:
    """Return the highest-readiness unmastered module with all prerequisites met."""
    mastered = set(profile.loc[profile[TARGET] == 1, "topic"])
    eligible = [
        row
        for row in profile.to_dict("records")
        if row["topic"] not in mastered
        and PREREQUISITES[row["topic"]].issubset(mastered)
    ]
    if not eligible:
        return None
    selected = max(eligible, key=lambda row: row["mastery_probability"])
    return str(selected["topic"]), float(selected["mastery_probability"])
