from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.api.routes_predict import RuntimeState, set_runtime_state
from app.main import app
from app.ml.train import run_training_pipeline


@pytest.fixture(scope="session")
def trained_runtime() -> RuntimeState:
    training_result = run_training_pipeline(
        dataset_path=None,
        n_samples=700,
        random_state=11,
        save_artifacts_to_disk=False,
    )

    evaluation = training_result["evaluation"]
    runtime = RuntimeState(
        model=training_result["best_model"],
        model_name=training_result["best_model_name"],
        dataset=training_result["dataset"],
        validation_scores=training_result["validation_scores"],
        test_accuracy=float(evaluation.accuracy),
        confusion_matrix=evaluation.confusion_matrix,
        classification_report=evaluation.classification_report,
    )
    set_runtime_state(runtime)
    return runtime


@pytest.fixture
def client(trained_runtime: RuntimeState):
    with TestClient(app) as test_client:
        yield test_client
