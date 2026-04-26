import { useMemo, useState } from "react";
import { BatchPredictionResponse } from "../types/contracts";
import { formatPercentage } from "../utils/format";

interface CsvUploadPanelProps {
  loading: boolean;
  batchResult: BatchPredictionResponse | null;
  onUpload: (file: File) => Promise<void>;
}

export function CsvUploadPanel({ loading, batchResult, onUpload }: CsvUploadPanelProps) {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);

  const topRows = useMemo(() => batchResult?.results.slice(0, 12) ?? [], [batchResult]);

  return (
    <section className="card upload-card">
      <div className="card-title-row">
        <h2>CSV Batch Evaluation</h2>
        <span className="chip">Bonus</span>
      </div>

      <p className="card-subtitle">
        Upload a CSV with columns: density, velocity, diameter, viscosity. The backend enriches Reynolds
        values, predicts classes, and computes mismatch statistics.
      </p>

      <div className="upload-controls">
        <input
          type="file"
          accept=".csv"
          onChange={(event) => setSelectedFile(event.target.files?.[0] ?? null)}
        />
        <button
          type="button"
          className="secondary-btn"
          disabled={!selectedFile || loading}
          onClick={async () => {
            if (!selectedFile) {
              return;
            }
            await onUpload(selectedFile);
          }}
        >
          {loading ? "Uploading..." : "Upload and Compare"}
        </button>
      </div>

      {batchResult && (
        <>
          <div className="summary-strip">
            <span>Total: {batchResult.summary.total_samples}</span>
            <span>Matches: {batchResult.summary.matches}</span>
            <span>Mismatches: {batchResult.summary.mismatches}</span>
            <span>Agreement: {formatPercentage(batchResult.summary.agreement_rate)}</span>
          </div>

          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>#</th>
                  <th>Physics</th>
                  <th>ML</th>
                  <th>Re</th>
                  <th>Confidence</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {topRows.map((item) => (
                  <tr key={item.row_index}>
                    <td>{item.row_index}</td>
                    <td>{item.physics_flow_type}</td>
                    <td>{item.ml_flow_type}</td>
                    <td>{item.reynolds_number.toFixed(2)}</td>
                    <td>{formatPercentage(item.ml_confidence)}</td>
                    <td>{item.agreement ? "Match" : item.mismatch_reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </section>
  );
}
