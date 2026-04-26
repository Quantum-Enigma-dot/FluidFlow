export type FlowType = "Laminar" | "Transitional" | "Turbulent";

export interface PredictionRequest {
  density: number;
  velocity: number;
  diameter: number;
  viscosity: number;
}

export interface PredictionResponse {
  reynolds_number: number;
  physics_flow_type: FlowType;
  ml_flow_type: FlowType;
  agreement: boolean;
  ml_probabilities: Record<string, number>;
  message: string;
}

export interface BatchPredictionItem {
  row_index: number;
  density: number;
  velocity: number;
  diameter: number;
  viscosity: number;
  reynolds_number: number;
  physics_flow_type: FlowType;
  ml_flow_type: FlowType;
  agreement: boolean;
  ml_confidence: number;
  mismatch_reason: string;
}

export interface BatchPredictionSummary {
  total_samples: number;
  matches: number;
  mismatches: number;
  agreement_rate: number;
  mismatch_breakdown: Record<string, number>;
}

export interface BatchPredictionResponse {
  summary: BatchPredictionSummary;
  results: BatchPredictionItem[];
}

export interface ModelMetricsResponse {
  best_model_name: string;
  validation_scores: Record<string, number>;
  test_accuracy: number;
  confusion_matrix: number[][];
  classification_report: Record<string, unknown>;
}

export interface ReynoldsDistributionBin {
  bin_start: number;
  bin_end: number;
  count: number;
}

export interface ReynoldsDistributionPayload {
  bins: ReynoldsDistributionBin[];
  thresholds: {
    laminar_max: number;
    turbulent_min: number;
  };
}

export interface FlowRegionPoint {
  density: number;
  velocity: number;
  diameter: number;
  viscosity: number;
  reynolds_number: number;
  flow_type: FlowType;
}

export interface FlowRegionPayload {
  points: FlowRegionPoint[];
  count: number;
}

export interface ChartPayloadResponse<T> {
  payload: T;
}

export interface TrainResponse {
  best_model_name: string;
  dataset_rows: number;
  test_accuracy: number;
  model_path: string;
  metadata_path: string;
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  dataset_rows: number;
  message: string;
}
