from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PhysicalParameters:
    density: float
    velocity: float
    diameter: float
    viscosity: float


def validate_physical_inputs(params: PhysicalParameters) -> None:
    """Validate physical fluid-flow inputs in SI units."""
    if params.density <= 0:
        raise ValueError("Density must be greater than 0 kg/m^3.")
    if params.velocity <= 0:
        raise ValueError("Velocity must be greater than 0 m/s.")
    if params.diameter <= 0:
        raise ValueError("Diameter must be greater than 0 m.")
    if params.viscosity <= 0:
        raise ValueError("Viscosity must be greater than 0 Pa.s.")

    # Practical engineering ranges to catch clear data-entry mistakes.
    if params.density > 20000:
        raise ValueError("Density is outside expected range (0-20000 kg/m^3).")
    if params.velocity > 200:
        raise ValueError("Velocity is outside expected range (0-200 m/s).")
    if params.diameter > 5:
        raise ValueError("Diameter is outside expected range (0-5 m).")
    if params.viscosity > 20:
        raise ValueError("Viscosity is outside expected range (0-20 Pa.s).")
