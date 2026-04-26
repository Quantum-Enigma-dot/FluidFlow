from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import Any

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile

from app.analysis.compare import compare_physics_vs_ml
from app.api.schemas import (
    BatchPredictionItem,
    BatchPredictionResponse,
    BatchPredictionSummary,
    ChartPayloadResponse,
    ModelMetricsResponse,
    PhysicalInput,
    PredictionResponse,
    TrainResponse,
)
from app.core.config import get_settings
from app.data.generate_dataset import generate_synthetic_dataset
from app.data.load_dataset import enrich_dataset_with_physics, validate_dataset_columns
from app.ml.train import run_training_pipeline, train_from_dataframe
from app.physics.reynolds import compute_and_classify
from app.physics.validators import PhysicalParameters, validate_physical_inputs
from app.visualization.plots import build_flow_region_payload, build_reynolds_distribution_payload


@dataclass
class RuntimeState:
    model: Any
    model_name: str
    dataset: pd.DataFrame
    validation_scores: dict[str, float]
    test_accuracy: float
    confusion_matrix: list[list[int]]
    classification_report: dict[str, Any]


_runtime_state: RuntimeState | None = None


def set_runtime_state(state: RuntimeState) -> None:
    global _runtime_state
    _runtime_state = state


def get_runtime_state() -> RuntimeState:
    if _runtime_state is None:
        raise HTTPException(status_code=503, detail="Model runtime is not initialized.")
    return _runtime_state


router = APIRouter()


def _compute_probabilities(model, features: pd.DataFrame, predicted_label: str) -> dict[str, float]:
    if not hasattr(model, "predict_proba"):
        return {predicted_label: 1.0}

    proba = model.predict_proba(features)[0]
    labels = [str(label) for label in model.classes_]
    return {label: float(score) for label, score in zip(labels, proba)}


@router.post("/predict", response_model=PredictionResponse)
def predict_flow(payload: PhysicalInput) -> PredictionResponse:
    runtime = get_runtime_state()

    params = PhysicalParameters(
        density=float(payload.density),
        velocity=float(payload.velocity),
        diameter=float(payload.diameter),
        viscosity=float(payload.viscosity),
    )
    validate_physical_inputs(params)

    reynolds_number, physics_flow = compute_and_classify(
        density=params.density,
        velocity=params.velocity,
        diameter=params.diameter,
        viscosity=params.viscosity,
    )

    features = pd.DataFrame(
        [
            {
                "density": params.density,
                "velocity": params.velocity,
                "diameter": params.diameter,
                "viscosity": params.viscosity,
            }
        ]
    )

    ml_prediction = str(runtime.model.predict(features)[0])
    probabilities = _compute_probabilities(runtime.model, features, ml_prediction)
    agreement = ml_prediction == physics_flow

    return PredictionResponse(
        reynolds_number=float(reynolds_number),
        physics_flow_type=physics_flow,
        ml_flow_type=ml_prediction,
        agreement=agreement,
        ml_probabilities=probabilities,
        message="Physics and ML predictions are consistent."
        if agreement
        else "Physics and ML disagree; check transitional-region behavior.",
    )


@router.post("/upload-csv", response_model=BatchPredictionResponse)
async def upload_and_predict(file: UploadFile = File(...)) -> BatchPredictionResponse:
    runtime = get_runtime_state()

    if not file.filename:
        raise HTTPException(status_code=400, detail="File name is missing.")
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")

    content = await file.read()
    try:
        uploaded_df = pd.read_csv(BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}") from exc

    try:
        validate_dataset_columns(uploaded_df)
        uploaded_df = enrich_dataset_with_physics(uploaded_df)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    features = uploaded_df[list(get_settings().feature_columns)]
    uploaded_df["ml_prediction"] = runtime.model.predict(features)

    if hasattr(runtime.model, "predict_proba"):
        probability_matrix = runtime.model.predict_proba(features)
        uploaded_df["ml_confidence"] = probability_matrix.max(axis=1)
    else:
        uploaded_df["ml_confidence"] = 1.0

    comparison_df, summary = compare_physics_vs_ml(
        uploaded_df,
        physics_col="flow_type",
        ml_col="ml_prediction",
        reynolds_col="reynolds_number",
        confidence_col="ml_confidence",
    )

    runtime.dataset = uploaded_df.copy()

    items: list[BatchPredictionItem] = []
    for row_idx, row in enumerate(comparison_df.itertuples(index=False), start=1):
        items.append(
            BatchPredictionItem(
                row_index=row_idx,
                density=float(row.density),
                velocity=float(row.velocity),
                diameter=float(row.diameter),
                viscosity=float(row.viscosity),
                reynolds_number=float(row.reynolds_number),
                physics_flow_type=str(row.flow_type),
                ml_flow_type=str(row.ml_prediction),
                agreement=bool(row.agreement),
                ml_confidence=float(row.ml_confidence),
                mismatch_reason=str(row.mismatch_reason),
            )
        )

    summary_model = BatchPredictionSummary(
        total_samples=int(summary["total_samples"]),
        matches=int(summary["matches"]),
        mismatches=int(summary["mismatches"]),
        agreement_rate=float(summary["agreement_rate"]),
        mismatch_breakdown={str(k): int(v) for k, v in summary["mismatch_breakdown"].items()},
    )

    return BatchPredictionResponse(summary=summary_model, results=items)


@router.get("/metrics", response_model=ModelMetricsResponse)
def get_model_metrics() -> ModelMetricsResponse:
    runtime = get_runtime_state()
    return ModelMetricsResponse(
        best_model_name=runtime.model_name,
        validation_scores=runtime.validation_scores,
        test_accuracy=runtime.test_accuracy,
        confusion_matrix=runtime.confusion_matrix,
        classification_report=runtime.classification_report,
    )


@router.get("/charts/reynolds-distribution", response_model=ChartPayloadResponse)
def get_reynolds_distribution_chart() -> ChartPayloadResponse:
    runtime = get_runtime_state()
    payload = build_reynolds_distribution_payload(runtime.dataset)
    return ChartPayloadResponse(payload=payload)


@router.get("/charts/flow-regions", response_model=ChartPayloadResponse)
def get_flow_regions_chart() -> ChartPayloadResponse:
    runtime = get_runtime_state()
    payload = build_flow_region_payload(runtime.dataset)
    return ChartPayloadResponse(payload=payload)


@router.post("/train/default", response_model=TrainResponse)
def train_default_dataset() -> TrainResponse:
    training_result = run_training_pipeline(
        dataset_path=None,
        n_samples=3000,
        random_state=42,
        save_artifacts_to_disk=True,
    )

    evaluation = training_result["evaluation"]
    set_runtime_state(
        RuntimeState(
            model=training_result["best_model"],
            model_name=training_result["best_model_name"],
            dataset=training_result["dataset"],
            validation_scores=training_result["validation_scores"],
            test_accuracy=float(evaluation.accuracy),
            confusion_matrix=training_result["evaluation"].confusion_matrix,
            classification_report=training_result["evaluation"].classification_report,
        )
    )

    return TrainResponse(
        best_model_name=training_result["best_model_name"],
        dataset_rows=int(len(training_result["dataset"])),
        test_accuracy=float(evaluation.accuracy),
        model_path=str(training_result["model_path"]),
        metadata_path=str(training_result["metadata_path"]),
    )
