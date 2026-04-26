from __future__ import annotations

import pytest

from app.physics.reynolds import classify_flow_by_reynolds, compute_reynolds_number
from app.physics.validators import PhysicalParameters, validate_physical_inputs


def test_compute_reynolds_number_expected_value() -> None:
    reynolds = compute_reynolds_number(
        density=1000,
        velocity=2.0,
        diameter=0.05,
        viscosity=0.001,
    )
    assert reynolds == pytest.approx(100000.0)


def test_flow_classification_threshold_edges() -> None:
    assert classify_flow_by_reynolds(2299) == "Laminar"
    assert classify_flow_by_reynolds(2300) == "Laminar"
    assert classify_flow_by_reynolds(2301) == "Transitional"
    assert classify_flow_by_reynolds(3999) == "Transitional"
    assert classify_flow_by_reynolds(4000) == "Turbulent"


def test_validate_physical_inputs_happy_path() -> None:
    params = PhysicalParameters(
        density=998.2,
        velocity=1.5,
        diameter=0.03,
        viscosity=0.001,
    )
    validate_physical_inputs(params)


def test_validate_physical_inputs_reject_negative_density() -> None:
    params = PhysicalParameters(
        density=-1000,
        velocity=1.5,
        diameter=0.03,
        viscosity=0.001,
    )
    with pytest.raises(ValueError):
        validate_physical_inputs(params)
