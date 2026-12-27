# Model card — synthetic mastery model

**Intended use:** Educational demonstration of group-held-out topic-mastery estimation and prerequisite-aware module selection.

**Inappropriate use:** Hiring, performance review, promotion, compensation, or claims about real analyst skill.

**Data:** Fictional assessments, practice hours, topic difficulty, prerequisite completion, and simulated mastery.

**Method and evaluation:** Scaled logistic regression with topic one-hot encoding. Entire learner IDs are held out; ROC-AUC and Brier are compared with a prior baseline.

**Limitations and ethics:** Synthetic performance is not evidence of learning validity. Learner behavior and course sequencing are simplified; the DAG is illustrative. Do not make employment or educational access decisions from scores.
