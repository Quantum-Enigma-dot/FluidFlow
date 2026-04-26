from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes_predict import RuntimeState, router as prediction_router, set_runtime_state
from app.api.schemas import HealthResponse
from app.core.config import get_settings, parse_allowed_origins
from app.data.load_dataset import load_dataset
from app.ml.registry import load_metadata, load_model
from app.ml.train import run_training_pipeline


settings = get_settings()
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Classifies fluid flow into Laminar, Transitional, or Turbulent "
        "using both Reynolds-number physics and machine learning."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://fluid-flow-hgewvu65t-ismail-s-projects-e24048a2.vercel.app"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def bootstrap_runtime() -> None:
    settings = get_settings()

    try:
        if settings.model_artifact_path.exists() and settings.default_dataset_path.exists():
            model = load_model(settings.model_artifact_path)
            metadata = load_metadata(settings.model_metadata_path)
            dataset = load_dataset(settings.default_dataset_path)

            set_runtime_state(
                RuntimeState(
                    model=model,
                    model_name=str(metadata.get("best_model_name", "loaded_model")),
                    dataset=dataset,
                    validation_scores={
                        str(k): float(v)
                        for k, v in metadata.get("validation_scores", {}).items()
                    },
                    test_accuracy=float(metadata.get("test_accuracy", 0.0)),
                    confusion_matrix=[
                        [int(v) for v in row]
                        for row in metadata.get("confusion_matrix", [[0, 0, 0], [0, 0, 0], [0, 0, 0]])
                    ],
                    classification_report={},
                )
            )
            return
    except Exception:
        # Fall back to fresh training path.
        pass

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
            confusion_matrix=evaluation.confusion_matrix,
            classification_report=evaluation.classification_report,
        )
    )


@app.get("/", tags=["system"])
def root() -> dict[str, str]:
    return {
        "message": "Fluid Flow Classification API is running.",
        "docs": "/docs",
    }


@app.get(f"{settings.api_prefix}/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    from app.api.routes_predict import get_runtime_state

    runtime = get_runtime_state()
    return HealthResponse(
        status="ok",
        model_loaded=runtime.model is not None,
        dataset_rows=int(len(runtime.dataset)),
        message="Runtime initialized and ready for predictions.",
    )


app.include_router(prediction_router, prefix=settings.api_prefix, tags=["classification"])
