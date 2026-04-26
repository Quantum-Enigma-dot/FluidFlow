import { useEffect, useState } from "react";
import { ChartsPanel } from "./components/ChartsPanel";
import { CsvUploadPanel } from "./components/CsvUploadPanel";
import { ParameterForm } from "./components/ParameterForm";
import { PredictionPanel } from "./components/PredictionPanel";
import {
  getFlowRegions,
  getHealth,
  getReynoldsDistribution,
  predictFlow,
  trainDefaultModel,
  uploadCsv,
} from "./services/api";
import {
  BatchPredictionResponse,
  FlowRegionPayload,
  PredictionRequest,
  PredictionResponse,
  ReynoldsDistributionPayload,
} from "./types/contracts";

const INITIAL_FORM: PredictionRequest = {
  density: 998.2,
  velocity: 2.5,
  diameter: 0.05,
  viscosity: 0.001,
};

function App() {
  const [formValues, setFormValues] = useState<PredictionRequest>(INITIAL_FORM);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [batchResult, setBatchResult] = useState<BatchPredictionResponse | null>(null);
  const [distribution, setDistribution] = useState<ReynoldsDistributionPayload | null>(null);
  const [regions, setRegions] = useState<FlowRegionPayload | null>(null);

  const [isInitializing, setIsInitializing] = useState(true);
  const [isPredicting, setIsPredicting] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string>("");

  async function refreshDashboardData() {
    const [distributionData, regionData] = await Promise.all([
      getReynoldsDistribution(),
      getFlowRegions(),
    ]);
    setDistribution(distributionData);
    setRegions(regionData);
  }

  useEffect(() => {
    async function bootstrap() {
      setIsInitializing(true);
      setErrorMessage("");

      try {
        await getHealth();
        await refreshDashboardData();
      } catch {
        try {
          await trainDefaultModel();
          await refreshDashboardData();
        } catch (error) {
          setErrorMessage(String(error));
        }
      } finally {
        setIsInitializing(false);
      }
    }

    void bootstrap();
  }, []);

  async function handlePredictSubmit() {
    setIsPredicting(true);
    setErrorMessage("");

    try {
      const result = await predictFlow(formValues);
      setPrediction(result);
    } catch (error) {
      setErrorMessage(String(error));
    } finally {
      setIsPredicting(false);
    }
  }

  async function handleCsvUpload(file: File) {
    setIsUploading(true);
    setErrorMessage("");

    try {
      const result = await uploadCsv(file);
      setBatchResult(result);
      await refreshDashboardData();
    } catch (error) {
      setErrorMessage(String(error));
    } finally {
      setIsUploading(false);
    }
  }

  return (
    <div className="app-shell">
      <div className="aurora aurora-a" />
      <div className="aurora aurora-b" />

      <header className="hero">
        <p className="kicker">Advanced Engineering Project</p>
        <h1>Fluid Flow Classification System using Python</h1>
        <p className="hero-subtitle">
          Dual-engine inference with Reynolds-number physics and machine learning for Laminar,
          Transitional, and Turbulent flow regimes.
        </p>
      </header>

      {errorMessage && <div className="error-banner">{errorMessage}</div>}

      <main className="main-grid">
        <div className="left-column">
          <ParameterForm
            values={formValues}
            loading={isPredicting || isInitializing}
            onValueChange={(field, value) => setFormValues((prev) => ({ ...prev, [field]: value }))}
            onSubmit={handlePredictSubmit}
          />
          <CsvUploadPanel
            loading={isUploading || isInitializing}
            batchResult={batchResult}
            onUpload={handleCsvUpload}
          />
        </div>

        <div className="right-column">
          <PredictionPanel prediction={prediction} />
          <ChartsPanel distribution={distribution} regions={regions} />
        </div>
      </main>

      {isInitializing && <div className="loading-overlay">Initializing model runtime...</div>}

      <footer className="footer">
        Reynolds equation: Re = (rho * V * D) / mu | Thresholds: Laminar &lt;= 2300, Transitional 2300-4000,
        Turbulent &gt;= 4000
      </footer>
    </div>
  );
}

export default App;
