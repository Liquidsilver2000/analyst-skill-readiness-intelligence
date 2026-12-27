# Analyst Skill Readiness & Learning Pathway Intelligence

A local synthetic learning workbench that estimates topic-mastery likelihood and recommends an unmastered module only when its prerequisite topics are complete.

## Business problem and objectives

Static prerequisite maps do not indicate which next topic may be learnable. This demo combines an explicit DAG with fictional assessment evidence while keeping results separate from employment decisions.

- Generate seed-controlled learner/topic assessments and practice hours.
- Fit logistic regression and compare a learner-group holdout with a prior baseline.
- Prevent learner overlap across the training and evaluation partitions.
- Recommend the highest-readiness unmastered topic with all prerequisites mastered.

## Technical methodology and evaluation

Numeric assessment/practice features are scaled and topic is one-hot encoded. `GroupShuffleSplit` holds out entire learner IDs; runtime ROC-AUC and Brier score are compared with prior-baseline Brier score. The final model is refit to score the synthetic cohort.

## Architecture and technology

See [architecture.mmd](assets/diagrams/architecture.mmd). The app uses Python, pandas, NumPy, scikit-learn, Streamlit, and Plotly.

## Application screenshot

![Analyst Skill Readiness Intelligence application](assets/screenshots/application.png)

*Overview: synthetic learner controls, readiness metrics, and estimated skill mastery.*

![Prerequisite pathway](assets/screenshots/02_analytical_workflow.png)

*Prerequisite pathway: visualizes the generated learning sequence and skill dependencies.*

Captured from the authorized local Streamlit preview. No production deployment is represented.

## Repository structure

`app.py` provides the learner and DAG views; `src/model.py` generates outcomes, trains the model, and applies prerequisites; `tests/` cover reproducibility, metrics, and recommendation gates; `docs/` contains project references.

## Installation and local execution

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
streamlit run app.py
```

Use Python 3.11–3.13. No API or external learner record is required.

## Synthetic data, limitations, and responsible use

Learners, assessments, study hours, topic difficulty, and mastery labels are fictional. The DAG is illustrative, model scores are not validated against real learning outcomes, and this tool must not be used for employee performance, promotion, hiring, or compensation decisions.

## Testing and quality checks

Run `pytest -q`, `ruff check .`, and `uv audit --locked`.

## Future enhancements

Add learner-reviewed topic maps, temporal assessment validation, mastery calibration, and accessibility-tested pathway alternatives.

Author: Sital Nayee
