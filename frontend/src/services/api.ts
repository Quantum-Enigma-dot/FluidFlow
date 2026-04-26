import {
  BatchPredictionResponse,
  ChartPayloadResponse,
  FlowRegionPayload,
  HealthResponse,
  ModelMetricsResponse,
  PredictionRequest,
  PredictionResponse,
  ReynoldsDistributionPayload,
  TrainResponse,
} from "../types/contracts";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "/api/v1";

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });

  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || `Request failed with status ${response.status}`);
  }

  return (await response.json()) as T;
}

export async function getHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/health");
}

export async function trainDefaultModel(): Promise<TrainResponse> {
  return requestJson<TrainResponse>("/train/default", {
    method: "POST",
  });
}

export async function predictFlow(payload: PredictionRequest): Promise<PredictionResponse> {
  return requestJson<PredictionResponse>("/predict", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function uploadCsv(file: File): Promise<BatchPredictionResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(`${API_BASE}/upload-csv`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || `Upload failed with status ${response.status}`);
  }

  return (await response.json()) as BatchPredictionResponse;
}

export async function getModelMetrics(): Promise<ModelMetricsResponse> {
  return requestJson<ModelMetricsResponse>("/metrics");
}

export async function getReynoldsDistribution(): Promise<ReynoldsDistributionPayload> {
  const result = await requestJson<ChartPayloadResponse<ReynoldsDistributionPayload>>(
    "/charts/reynolds-distribution"
  );
  return result.payload;
}

export async function getFlowRegions(): Promise<FlowRegionPayload> {
  const result = await requestJson<ChartPayloadResponse<FlowRegionPayload>>(
    "/charts/flow-regions"
  );
  return result.payload;
}
