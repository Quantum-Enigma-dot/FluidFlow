from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def build_model_pipelines(random_state: int = 42) -> dict[str, Pipeline]:
    logistic = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    multi_class="multinomial",
                    random_state=random_state,
                ),
            ),
        ]
    )

    decision_tree = Pipeline(
        steps=[
            (
                "classifier",
                DecisionTreeClassifier(
                    max_depth=8,
                    min_samples_leaf=5,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            )
        ]
    )

    return {
        "logistic_regression": logistic,
        "decision_tree": decision_tree,
    }
