import { PredictionResponse } from "../types/contracts";
import { formatScientific, toFlowClass } from "../utils/format";

interface PredictionPanelProps {
  prediction: PredictionResponse | null;
}

export function PredictionPanel({ prediction }: PredictionPanelProps) {
  if (!prediction) {
    return (
      <section className="card prediction-card">
        <h2>Prediction Output</h2>
        <p className="empty-state">
          Submit manual parameters to view Reynolds number, physics-based class, and ML prediction.
        </p>
      </section>
    );
  }

  return (
    <section className="card prediction-card">
      <div className="card-title-row">
        <h2>Prediction Output</h2>
        <span className={`chip ${prediction.agreement ? "chip-match" : "chip-mismatch"}`}>
          {prediction.agreement ? "Agreement" : "Mismatch"}
        </span>
      </div>

      <div className="result-grid">
        <article className="result-item">
          <h3>Reynolds Number</h3>
          <p className="result-number">{formatScientific(prediction.reynolds_number)}</p>
        </article>

        <article className="result-item">
          <h3>Physics Class</h3>
          <p className={`flow-pill ${toFlowClass(prediction.physics_flow_type)}`}>
            {prediction.physics_flow_type}
          </p>
        </article>

        <article className="result-item">
          <h3>ML Prediction</h3>
          <p className={`flow-pill ${toFlowClass(prediction.ml_flow_type)}`}>{prediction.ml_flow_type}</p>
        </article>
      </div>

      <div className="probability-panel">
        <h3>Class Probabilities</h3>
        {Object.entries(prediction.ml_probabilities).map(([key, value]) => (
          <div key={key} className="probability-row">
            <span>{key}</span>
            <div className="probability-bar-wrap">
              <div className="probability-bar" style={{ width: `${(value * 100).toFixed(1)}%` }} />
            </div>
            <span>{(value * 100).toFixed(1)}%</span>
          </div>
        ))}
      </div>

      <p className="prediction-message">{prediction.message}</p>
    </section>
  );
}
