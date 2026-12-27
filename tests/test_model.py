import pandas as pd

from src.model import (
    PREREQUISITES,
    TARGET,
    generate_readiness_data,
    recommend_next_module,
    train_readiness_model,
)


def test_synthetic_learner_topics_are_reproducible_and_prerequisites_are_acyclic():
    first = generate_readiness_data(120, random_state=3)
    second = generate_readiness_data(120, random_state=3)
    assert first.equals(second)
    assert first.groupby("learner_id")["topic"].nunique().eq(len(PREREQUISITES)).all()
    assert all(parent in PREREQUISITES for parents in PREREQUISITES.values() for parent in parents)
    pending = set(PREREQUISITES)
    resolved = set()
    while pending:
        ready = {
            topic for topic in pending if PREREQUISITES[topic].issubset(resolved)
        }
        assert ready
        resolved.update(ready)
        pending.difference_update(ready)


def test_group_holdout_metrics_and_scores_are_valid():
    data = generate_readiness_data(160, random_state=10)
    scored, metrics = train_readiness_model(data, random_state=10)
    assert len(scored) == len(data)
    assert scored["mastery_probability"].between(0, 1).all()
    assert 0 <= metrics["holdout_roc_auc"] <= 1
    assert 0 <= metrics["holdout_brier"] <= 1


def test_next_module_requires_all_prerequisites_to_be_mastered():
    profile = pd.DataFrame(
        [
            {
                "topic": topic,
                TARGET: 0,
                "mastery_probability": 0.7,
            }
            for topic in PREREQUISITES
        ]
    )
    recommendation = recommend_next_module(profile)
    assert recommendation is not None
    topic, _ = recommendation
    assert PREREQUISITES[topic] == set()
