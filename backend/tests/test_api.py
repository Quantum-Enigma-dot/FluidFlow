from __future__ import annotations

from io import StringIO

import pandas as pd


def test_predict_endpoint(client) -> None:
    response = client.post(
        "/api/v1/predict",
        json={
            "density": 1000,
            "velocity": 2.0,
            "diameter": 0.05,
            "viscosity": 0.001,
        },
    )
    assert response.status_code == 200

    body = response.json()
    assert "reynolds_number" in body
    assert "physics_flow_type" in body
    assert "ml_flow_type" in body


def test_upload_csv_endpoint(client) -> None:
    csv_df = pd.DataFrame(
        {
            "density": [1000, 870, 1.2],
            "velocity": [0.05, 4.0, 12.0],
            "diameter": [0.01, 0.08, 0.2],
            "viscosity": [0.003, 0.0015, 0.00002],
        }
    )
    csv_text = csv_df.to_csv(index=False)

    response = client.post(
        "/api/v1/upload-csv",
        files={"file": ("batch.csv", csv_text, "text/csv")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["summary"]["total_samples"] == 3
    assert len(body["results"]) == 3


def test_metrics_endpoint(client) -> None:
    response = client.get("/api/v1/metrics")
    assert response.status_code == 200
    body = response.json()

    assert "best_model_name" in body
    assert "test_accuracy" in body
    assert "confusion_matrix" in body


def test_chart_endpoints(client) -> None:
    dist_response = client.get("/api/v1/charts/reynolds-distribution")
    flow_response = client.get("/api/v1/charts/flow-regions")

    assert dist_response.status_code == 200
    assert flow_response.status_code == 200
    assert "payload" in dist_response.json()
    assert "payload" in flow_response.json()
