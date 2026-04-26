from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


@dataclass
class ModelEvaluation:
    accuracy: float
    confusion_matrix: list[list[int]]
    classification_report: dict[str, Any]
    predictions_vs_actual: pd.DataFrame


def evaluate_predictions(
    y_true: pd.Series,
    y_pred: pd.Series,
    labels: list[str],
) -> ModelEvaluation:
    accuracy = float(accuracy_score(y_true, y_pred))
    matrix = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)

    predictions_df = pd.DataFrame(
        {
            "actual": y_true.to_list(),
            "predicted": y_pred.to_list(),
            "is_match": (y_true == y_pred).to_list(),
        }
    )

    return ModelEvaluation(
        accuracy=accuracy,
        confusion_matrix=matrix,
        classification_report=report,
        predictions_vs_actual=predictions_df,
    )


def evaluate_model(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    labels: list[str],
) -> ModelEvaluation:
    predictions = pd.Series(model.predict(X_test), index=y_test.index)
    return evaluate_predictions(y_true=y_test, y_pred=predictions, labels=labels)
