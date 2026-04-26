from __future__ import annotations

from typing import Any

import pandas as pd

from app.core.config import get_settings


def _mismatch_reason(reynolds_number: float, confidence: float | None = None) -> str:
    settings = get_settings()
    nearest_boundary_distance = min(
        abs(reynolds_number - settings.laminar_max_re),
        abs(reynolds_number - settings.turbulent_min_re),
    )

    if nearest_boundary_distance <= 250:
        return "Boundary proximity"
    if confidence is not None and confidence < 0.60:
        return "Low model confidence"
    return "Feature interaction mismatch"


def compare_physics_vs_ml(
    df: pd.DataFrame,
    physics_col: str = "flow_type",
    ml_col: str = "ml_prediction",
    reynolds_col: str = "reynolds_number",
    confidence_col: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if physics_col not in df.columns:
        raise ValueError(f"Missing required column: {physics_col}")
    if ml_col not in df.columns:
        raise ValueError(f"Missing required column: {ml_col}")
    if reynolds_col not in df.columns:
        raise ValueError(f"Missing required column: {reynolds_col}")

    comparison = df.copy()
    comparison["agreement"] = comparison[physics_col] == comparison[ml_col]

    if confidence_col and confidence_col in comparison.columns:
        comparison["mismatch_reason"] = comparison.apply(
            lambda row: "Match"
            if row["agreement"]
            else _mismatch_reason(float(row[reynolds_col]), float(row[confidence_col])),
            axis=1,
        )
    else:
        comparison["mismatch_reason"] = comparison.apply(
            lambda row: "Match"
            if row["agreement"]
            else _mismatch_reason(float(row[reynolds_col]), None),
            axis=1,
        )

    mismatch_df = comparison.loc[~comparison["agreement"]].copy()
    agreement_rate = float(comparison["agreement"].mean()) if len(comparison) else 0.0

    summary = {
        "total_samples": int(len(comparison)),
        "matches": int(comparison["agreement"].sum()),
        "mismatches": int((~comparison["agreement"]).sum()),
        "agreement_rate": agreement_rate,
        "mismatch_breakdown": {
            str(key): int(value)
            for key, value in mismatch_df["mismatch_reason"].value_counts().to_dict().items()
        },
    }

    return comparison, summary
