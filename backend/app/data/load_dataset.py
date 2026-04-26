from __future__ import annotations

from pathlib import Path

import pandas as pd

from app.core.config import get_settings
from app.physics.reynolds import classify_flow_by_reynolds, compute_reynolds_number


REQUIRED_COLUMNS = {
    "density",
    "velocity",
    "diameter",
    "viscosity",
}


def validate_dataset_columns(df: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        missing_values = ", ".join(sorted(missing))
        raise ValueError(f"Dataset is missing required columns: {missing_values}")


def enrich_dataset_with_physics(df: pd.DataFrame) -> pd.DataFrame:
    enriched = df.copy()

    if "reynolds_number" not in enriched.columns:
        enriched["reynolds_number"] = enriched.apply(
            lambda row: compute_reynolds_number(
                density=float(row["density"]),
                velocity=float(row["velocity"]),
                diameter=float(row["diameter"]),
                viscosity=float(row["viscosity"]),
            ),
            axis=1,
        )

    if "flow_type" not in enriched.columns:
        enriched["flow_type"] = enriched["reynolds_number"].apply(classify_flow_by_reynolds)

    return enriched


def load_dataset(file_path: str | Path) -> pd.DataFrame:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)
    validate_dataset_columns(df)
    df = enrich_dataset_with_physics(df)
    return df


def load_default_dataset() -> pd.DataFrame:
    settings = get_settings()
    return load_dataset(settings.default_dataset_path)
