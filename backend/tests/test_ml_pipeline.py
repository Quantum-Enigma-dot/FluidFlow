from __future__ import annotations

from pathlib import Path

from app.core.config import get_settings
from app.data.generate_dataset import SyntheticDatasetConfig, generate_synthetic_dataset
from app.ml.registry import load_model, save_model
from app.ml.train import train_from_dataframe


def test_training_pipeline_returns_expected_keys() -> None:
    dataset = generate_synthetic_dataset(SyntheticDatasetConfig(n_samples=900, random_state=7))
    result = train_from_dataframe(dataset, random_state=7)

    assert "best_model_name" in result
    assert "evaluation" in result
    assert "validation_scores" in result
    assert "comparison_summary" in result
    assert result["best_model_name"] in {"logistic_regression", "decision_tree"}


def test_training_accuracy_is_reasonable() -> None:
    dataset = generate_synthetic_dataset(SyntheticDatasetConfig(n_samples=1200, random_state=17))
    result = train_from_dataframe(dataset, random_state=17)

    accuracy = result["evaluation"].accuracy
    # Transitional-regime ambiguity can reduce held-out accuracy even with valid models.
    assert 0.65 <= accuracy <= 1.0


def test_feature_columns_exclude_reynolds() -> None:
    settings = get_settings()
    assert "reynolds_number" not in settings.feature_columns


def test_saved_model_can_be_loaded(tmp_path: Path) -> None:
    dataset = generate_synthetic_dataset(SyntheticDatasetConfig(n_samples=600, random_state=33))
    result = train_from_dataframe(dataset, random_state=33)

    path = tmp_path / "model.joblib"
    save_model(result["best_model"], path)
    loaded = load_model(path)

    sample = dataset[list(get_settings().feature_columns)].head(5)
    original_pred = result["best_model"].predict(sample)
    loaded_pred = loaded.predict(sample)

    assert original_pred.tolist() == loaded_pred.tolist()
