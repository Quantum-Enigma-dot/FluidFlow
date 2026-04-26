from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from app.analysis.compare import compare_physics_vs_ml
from app.core.config import get_settings
from app.data.generate_dataset import SyntheticDatasetConfig, generate_synthetic_dataset, save_dataset
from app.data.load_dataset import load_dataset
from app.ml.evaluate import ModelEvaluation, evaluate_model
from app.ml.pipeline import build_model_pipelines
from app.ml.registry import save_metadata, save_model
from app.physics.reynolds import compute_reynolds_number
from app.visualization.plots import (
    plot_confusion_matrix_chart,
    plot_flow_classification_regions,
    plot_model_performance_chart,
    plot_reynolds_distribution,
)


LABELS = ["Laminar", "Transitional", "Turbulent"]


def _convert_json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _convert_json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_convert_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _compute_reynolds_from_features(df: pd.DataFrame) -> pd.Series:
    return df.apply(
        lambda row: compute_reynolds_number(
            density=float(row["density"]),
            velocity=float(row["velocity"]),
            diameter=float(row["diameter"]),
            viscosity=float(row["viscosity"]),
        ),
        axis=1,
    )


def train_from_dataframe(df: pd.DataFrame, random_state: int = 42) -> dict[str, Any]:
    settings = get_settings()

    X = df[list(settings.feature_columns)].copy()
    y = df[settings.target_column].astype(str).copy()

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.40,
        random_state=random_state,
        stratify=y,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=random_state,
        stratify=y_temp,
    )

    pipelines = build_model_pipelines(random_state=random_state)
    fitted_models: dict[str, Any] = {}
    validation_scores: dict[str, float] = {}

    for model_name, pipeline in pipelines.items():
        model = pipeline.fit(X_train, y_train)
        val_pred = pd.Series(model.predict(X_val), index=y_val.index)
        validation_scores[model_name] = float(accuracy_score(y_val, val_pred))
        fitted_models[model_name] = model

    best_model_name = max(validation_scores, key=validation_scores.get)
    best_model = fitted_models[best_model_name]

    # Refit best model on train+validation for stronger final test performance.
    X_train_full = pd.concat([X_train, X_val], axis=0)
    y_train_full = pd.concat([y_train, y_val], axis=0)
    best_model.fit(X_train_full, y_train_full)

    test_evaluation: ModelEvaluation = evaluate_model(
        model=best_model,
        X_test=X_test,
        y_test=y_test,
        labels=LABELS,
    )

    test_frame = X_test.copy()
    test_frame["flow_type"] = y_test
    test_frame["reynolds_number"] = _compute_reynolds_from_features(test_frame)
    test_frame["ml_prediction"] = test_evaluation.predictions_vs_actual["predicted"].to_numpy()

    if hasattr(best_model, "predict_proba"):
        proba = best_model.predict_proba(X_test)
        test_frame["ml_confidence"] = proba.max(axis=1)
    else:
        test_frame["ml_confidence"] = 1.0

    comparison_df, comparison_summary = compare_physics_vs_ml(
        test_frame,
        physics_col="flow_type",
        ml_col="ml_prediction",
        reynolds_col="reynolds_number",
        confidence_col="ml_confidence",
    )

    return {
        "best_model": best_model,
        "best_model_name": best_model_name,
        "validation_scores": validation_scores,
        "evaluation": test_evaluation,
        "labels": LABELS,
        "test_comparison": comparison_df,
        "comparison_summary": comparison_summary,
        "dataset_size": int(len(df)),
    }


def build_training_metadata(
    result: dict[str, Any],
    dataset_path: Path,
    random_state: int,
) -> dict[str, Any]:
    evaluation: ModelEvaluation = result["evaluation"]

    return {
        "project": "Fluid Flow Classification System using Python",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "best_model_name": result["best_model_name"],
        "validation_scores": _convert_json_safe(result["validation_scores"]),
        "test_accuracy": float(evaluation.accuracy),
        "confusion_matrix": _convert_json_safe(evaluation.confusion_matrix),
        "labels": result["labels"],
        "feature_columns": list(get_settings().feature_columns),
        "target_column": get_settings().target_column,
        "dataset_path": str(dataset_path),
        "dataset_size": int(result["dataset_size"]),
        "random_state": int(random_state),
        "reynolds_thresholds": {
            "laminar_max": get_settings().laminar_max_re,
            "turbulent_min": get_settings().turbulent_min_re,
        },
    }


def run_training_pipeline(
    dataset_path: str | Path | None = None,
    n_samples: int = 3000,
    random_state: int = 42,
    save_artifacts_to_disk: bool = True,
) -> dict[str, Any]:
    settings = get_settings()

    if dataset_path is not None and Path(dataset_path).exists():
        resolved_dataset_path = Path(dataset_path)
        dataset = load_dataset(resolved_dataset_path)
    else:
        dataset = generate_synthetic_dataset(
            SyntheticDatasetConfig(n_samples=n_samples, random_state=random_state)
        )
        resolved_dataset_path = save_dataset(dataset, settings.default_dataset_path)

    result = train_from_dataframe(dataset, random_state=random_state)

    model_path = settings.model_artifact_path
    metadata_path = settings.model_metadata_path

    if save_artifacts_to_disk:
        save_model(result["best_model"], model_path)
        metadata = build_training_metadata(result, resolved_dataset_path, random_state)
        save_metadata(metadata, metadata_path)

        settings.reports_dir.mkdir(parents=True, exist_ok=True)
        settings.figures_dir.mkdir(parents=True, exist_ok=True)

        evaluation: ModelEvaluation = result["evaluation"]
        result["test_comparison"].to_csv(
            settings.reports_dir / "predictions_vs_actual.csv",
            index=False,
        )

        pd.DataFrame(
            [{
                "best_model": result["best_model_name"],
                "test_accuracy": evaluation.accuracy,
                **result["validation_scores"],
            }]
        ).to_csv(settings.reports_dir / "model_summary.csv", index=False)

        plot_reynolds_distribution(dataset, settings.figures_dir / "reynolds_distribution.png")
        plot_flow_classification_regions(dataset, settings.figures_dir / "flow_regions.png")
        plot_confusion_matrix_chart(
            evaluation.confusion_matrix,
            result["labels"],
            settings.figures_dir / "confusion_matrix.png",
        )
        plot_model_performance_chart(
            result["validation_scores"],
            settings.figures_dir / "model_performance.png",
        )

    return {
        **result,
        "dataset": dataset,
        "dataset_path": resolved_dataset_path,
        "model_path": model_path,
        "metadata_path": metadata_path,
    }
