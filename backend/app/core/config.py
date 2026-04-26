from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import os


@dataclass(frozen=True)
class Settings:
    app_name: str = os.getenv("APP_NAME", "Fluid Flow Classification API")
    app_version: str = os.getenv("APP_VERSION", "1.0.0")
    api_prefix: str = os.getenv("API_PREFIX", "/api/v1")

    laminar_max_re: float = float(os.getenv("LAMINAR_MAX_RE", "2300"))
    turbulent_min_re: float = float(os.getenv("TURBULENT_MIN_RE", "4000"))

    model_artifact_path: Path = Path(
        os.getenv("MODEL_ARTIFACT_PATH", "artifacts/models/best_model.joblib")
    )
    model_metadata_path: Path = Path(
        os.getenv("MODEL_METADATA_PATH", "artifacts/models/model_metadata.json")
    )
    default_dataset_path: Path = Path(
        os.getenv("DEFAULT_DATASET_PATH", "data/processed/fluid_flow_dataset.csv")
    )
    allowed_origins_raw: str = os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
    )

    artifacts_dir: Path = Path("artifacts")
    figures_dir: Path = Path("artifacts/figures")
    reports_dir: Path = Path("artifacts/reports")

    feature_columns: tuple[str, ...] = (
        "density",
        "velocity",
        "diameter",
        "viscosity",
    )
    target_column: str = "flow_type"
    reynolds_column: str = "reynolds_number"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def parse_allowed_origins(raw_value: str) -> list[str]:
    origins = [origin.strip() for origin in raw_value.split(",") if origin.strip()]
    return origins or ["*"]
