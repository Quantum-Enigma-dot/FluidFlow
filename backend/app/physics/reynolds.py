from __future__ import annotations

from typing import Literal

from app.core.config import get_settings

FlowType = Literal["Laminar", "Transitional", "Turbulent"]


def compute_reynolds_number(
    density: float,
    velocity: float,
    diameter: float,
    viscosity: float,
) -> float:
    """Compute Reynolds number using Re = (rho * V * D) / mu."""
    if viscosity == 0:
        raise ValueError("Viscosity must be non-zero.")
    return (density * velocity * diameter) / viscosity


def classify_flow_by_reynolds(reynolds_number: float) -> FlowType:
    """Classify flow regime from Reynolds number for internal pipe flow."""
    settings = get_settings()
    if reynolds_number <= settings.laminar_max_re:
        return "Laminar"
    if reynolds_number < settings.turbulent_min_re:
        return "Transitional"
    return "Turbulent"


def compute_and_classify(
    density: float,
    velocity: float,
    diameter: float,
    viscosity: float,
) -> tuple[float, FlowType]:
    reynolds_number = compute_reynolds_number(
        density=density,
        velocity=velocity,
        diameter=diameter,
        viscosity=viscosity,
    )
    return reynolds_number, classify_flow_by_reynolds(reynolds_number)
