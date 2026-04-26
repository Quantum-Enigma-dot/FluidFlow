from __future__ import annotations

from typing import Any, Dict, List, Literal

from pydantic import BaseModel, Field, PositiveFloat

FlowType = Literal["Laminar", "Transitional", "Turbulent"]


class PhysicalInput(BaseModel):
    density: PositiveFloat = Field(..., description="Density in kg/m^3")
    velocity: PositiveFloat = Field(..., description="Velocity in m/s")
    diameter: PositiveFloat = Field(..., description="Diameter in m")
    viscosity: PositiveFloat = Field(..., description="Dynamic viscosity in Pa.s")


class PredictionResponse(BaseModel):
    reynolds_number: float
    physics_flow_type: FlowType
    ml_flow_type: FlowType
    agreement: bool
    ml_probabilities: Dict[str, float]
    message: str


class BatchPredictionItem(BaseModel):
    row_index: int
    density: float
    velocity: float
    diameter: float
    viscosity: float
    reynolds_number: float
    physics_flow_type: FlowType
    ml_flow_type: FlowType
    agreement: bool
    ml_confidence: float
    mismatch_reason: str


class BatchPredictionSummary(BaseModel):
    total_samples: int
    matches: int
    mismatches: int
    agreement_rate: float
    mismatch_breakdown: Dict[str, int]


class BatchPredictionResponse(BaseModel):
    summary: BatchPredictionSummary
    results: List[BatchPredictionItem]


class ModelMetricsResponse(BaseModel):
    best_model_name: str
    validation_scores: Dict[str, float]
    test_accuracy: float
    confusion_matrix: List[List[int]]
    classification_report: Dict[str, Any]


class ChartPayloadResponse(BaseModel):
    payload: Dict[str, Any]


class TrainResponse(BaseModel):
    best_model_name: str
    dataset_rows: int
    test_accuracy: float
    model_path: str
    metadata_path: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    dataset_rows: int
    message: str
