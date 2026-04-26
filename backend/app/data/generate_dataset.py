from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.physics.reynolds import classify_flow_by_reynolds, compute_reynolds_number


@dataclass(frozen=True)
class SyntheticDatasetConfig:
    n_samples: int = 3000
    random_state: int = 42
    laminar_ratio: float = 0.30
    transitional_ratio: float = 0.20
    turbulent_ratio: float = 0.50


def _sample_physical_parameters(rng: np.random.Generator) -> tuple[float, float, float, float]:
    """Sample physically plausible SI parameters with broad coverage."""
    density = rng.uniform(0.8, 1600.0)
    velocity = 10 ** rng.uniform(-2.0, 1.3)
    diameter = 10 ** rng.uniform(-3.2, -0.05)
    viscosity = 10 ** rng.uniform(-4.5, -0.2)
    return float(density), float(velocity), float(diameter), float(viscosity)


def _target_counts(config: SyntheticDatasetConfig) -> dict[str, int]:
    laminar = int(config.n_samples * config.laminar_ratio)
    transitional = int(config.n_samples * config.transitional_ratio)
    turbulent = config.n_samples - laminar - transitional
    return {
        "Laminar": laminar,
        "Transitional": transitional,
        "Turbulent": turbulent,
    }


def _generate_class_samples(
    target_flow: str,
    target_count: int,
    rng: np.random.Generator,
) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    max_attempts = max(20000, target_count * 500)
    attempts = 0

    while len(rows) < target_count and attempts < max_attempts:
        attempts += 1
        density, velocity, diameter, viscosity = _sample_physical_parameters(rng)
        re = compute_reynolds_number(density, velocity, diameter, viscosity)
        flow_type = classify_flow_by_reynolds(re)

        if flow_type != target_flow:
            continue

        rows.append(
            {
                "density": density,
                "velocity": velocity,
                "diameter": diameter,
                "viscosity": viscosity,
                "reynolds_number": re,
                "flow_type": flow_type,
            }
        )

    if len(rows) < target_count:
        raise RuntimeError(
            f"Could not generate enough samples for {target_flow}. "
            f"Generated {len(rows)} / {target_count}."
        )

    return rows


def generate_synthetic_dataset(config: SyntheticDatasetConfig | None = None) -> pd.DataFrame:
    config = config or SyntheticDatasetConfig()
    rng = np.random.default_rng(config.random_state)
    counts = _target_counts(config)

    all_rows: list[dict[str, float | str]] = []
    for flow, count in counts.items():
        all_rows.extend(_generate_class_samples(flow, count, rng))

    df = pd.DataFrame(all_rows)
    df = df.sample(frac=1.0, random_state=config.random_state).reset_index(drop=True)
    return df


def save_dataset(df: pd.DataFrame, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def generate_and_save_default_dataset() -> Path:
    settings = get_settings()
    dataset = generate_synthetic_dataset()
    return save_dataset(dataset, settings.default_dataset_path)
