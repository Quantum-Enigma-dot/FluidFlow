from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from app.core.config import get_settings

FLOW_COLORS = {
    "Laminar": "#1f77b4",
    "Transitional": "#f59e0b",
    "Turbulent": "#d62728",
}


def _ensure_output_path(output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_reynolds_distribution(df: pd.DataFrame, output_path: str | Path) -> Path:
    settings = get_settings()
    path = _ensure_output_path(output_path)

    plt.figure(figsize=(10, 5))
    plt.hist(df["reynolds_number"], bins=40, color="#2563eb", alpha=0.8, edgecolor="white")
    plt.axvline(settings.laminar_max_re, color="#f59e0b", linestyle="--", linewidth=2, label="Laminar max")
    plt.axvline(
        settings.turbulent_min_re,
        color="#dc2626",
        linestyle="--",
        linewidth=2,
        label="Turbulent min",
    )
    plt.title("Reynolds Number Distribution")
    plt.xlabel("Reynolds Number")
    plt.ylabel("Count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()

    return path


def plot_flow_classification_regions(df: pd.DataFrame, output_path: str | Path) -> Path:
    path = _ensure_output_path(output_path)

    fig, ax = plt.subplots(figsize=(10, 6))
    for flow_type, color in FLOW_COLORS.items():
        subset = df[df["flow_type"] == flow_type]
        if subset.empty:
            continue
        ax.scatter(
            subset["diameter"],
            subset["velocity"],
            alpha=0.55,
            s=16,
            label=flow_type,
            color=color,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("Flow Classification Regions (Diameter vs Velocity)")
    ax.set_xlabel("Diameter (m)")
    ax.set_ylabel("Velocity (m/s)")
    ax.legend()
    ax.grid(alpha=0.2, linestyle=":")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)

    return path


def plot_confusion_matrix_chart(
    matrix: list[list[int]],
    labels: list[str],
    output_path: str | Path,
) -> Path:
    path = _ensure_output_path(output_path)

    fig, ax = plt.subplots(figsize=(7, 6))
    matrix_np = np.array(matrix)
    im = ax.imshow(matrix_np, cmap="Blues")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    for i in range(matrix_np.shape[0]):
        for j in range(matrix_np.shape[1]):
            ax.text(j, i, int(matrix_np[i, j]), ha="center", va="center", color="black")

    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)

    return path


def plot_model_performance_chart(
    model_scores: dict[str, float],
    output_path: str | Path,
) -> Path:
    path = _ensure_output_path(output_path)

    names = list(model_scores.keys())
    values = [float(model_scores[name]) for name in names]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(names, values, color=["#2563eb", "#f59e0b", "#10b981", "#d946ef"][: len(names)])
    plt.ylim(0, 1)
    plt.title("Model Accuracy Comparison")
    plt.ylabel("Accuracy")

    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value:.3f}", ha="center")

    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()

    return path


def build_reynolds_distribution_payload(df: pd.DataFrame, bins: int = 30) -> dict[str, Any]:
    settings = get_settings()
    counts, edges = np.histogram(df["reynolds_number"].to_numpy(), bins=bins)

    payload_bins = []
    for idx, count in enumerate(counts):
        payload_bins.append(
            {
                "bin_start": float(edges[idx]),
                "bin_end": float(edges[idx + 1]),
                "count": int(count),
            }
        )

    return {
        "bins": payload_bins,
        "thresholds": {
            "laminar_max": settings.laminar_max_re,
            "turbulent_min": settings.turbulent_min_re,
        },
    }


def build_flow_region_payload(df: pd.DataFrame, max_points: int = 2000) -> dict[str, Any]:
    sampled = df.sample(n=min(max_points, len(df)), random_state=42).copy() if len(df) else df.copy()
    points = [
        {
            "density": float(row.density),
            "velocity": float(row.velocity),
            "diameter": float(row.diameter),
            "viscosity": float(row.viscosity),
            "reynolds_number": float(row.reynolds_number),
            "flow_type": str(row.flow_type),
        }
        for row in sampled.itertuples(index=False)
    ]

    return {"points": points, "count": len(points)}
