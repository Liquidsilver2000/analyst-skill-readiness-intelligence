# Technical documentation

Generate learner/topic records in the declared prerequisite order so prerequisite completion reflects earlier synthetic outcomes. Numeric features are standardized and topic is one-hot encoded for logistic regression. `GroupShuffleSplit` holds out complete learner IDs to prevent within-learner leakage. The app reports holdout ROC-AUC/Brier and prior-baseline Brier, then refits on the synthetic dataset for profile scoring. A next module must be unmastered and have all prerequisites mastered.

The DAG is fixed and tested. The synthetic target is not an observed educational outcome. Run `pytest -q`, `ruff check .`, and `streamlit run app.py` in the local Python environment.
