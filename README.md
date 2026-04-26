# Fluid Flow Classification System using Python

A complete engineering + data-science project that classifies internal pipe flow into:

- Laminar
- Transitional
- Turbulent

using two parallel approaches:

1. Physics-based classification from Reynolds number
2. Machine learning classification from physical parameters

This repository is designed as a modular, course-submission quality project with backend services, ML pipeline, visualization, and a Vite frontend dashboard.

## Project Objectives

- Compute Reynolds number from fluid properties.
- Classify flow regime by standard thresholds.
- Generate/load datasets with 100+ samples (default synthetic generation is 3000).
- Train and evaluate multiple scikit-learn models.
- Compare physics vs ML predictions and analyze mismatches.
- Provide an interactive frontend UI for manual prediction and CSV upload.

## Reynolds Number Theory

For internal pipe flow:

Re = (rho * V * D) / mu

Where:

- rho: density (kg/m^3)
- V: velocity (m/s)
- D: pipe diameter (m)
- mu: dynamic viscosity (Pa.s)

Classification thresholds:

- Laminar: Re <= 2300
- Transitional: 2300 < Re < 4000
- Turbulent: Re >= 4000

## System Architecture

```text
backend/
  app/
    physics/         # Reynolds computation + physics rules
    data/            # Synthetic generation + CSV loading
    ml/              # Training, evaluation, model registry
    analysis/        # Physics vs ML mismatch analysis
    visualization/   # Matplotlib plots + chart payload builders
    api/             # FastAPI schemas and endpoints
    main.py          # API entrypoint + startup bootstrap
  scripts/           # Training/export script
  tests/             # Physics, ML, API tests

frontend/
  src/
    components/      # Form, prediction panel, charts, CSV panel
    services/        # Typed API client
    types/           # Shared frontend contracts
    App.tsx          # Dashboard composition
```

## Dataset Design

The synthetic generator produces physically plausible SI parameter combinations:

- density in [0.8, 1600]
- velocity in logarithmic range roughly [0.01, 20]
- diameter in logarithmic range roughly [0.0006, 0.89]
- viscosity in logarithmic range roughly [3e-5, 0.63]

Target class ratios (default):

- 30% Laminar
- 20% Transitional
- 50% Turbulent

Generated dataset columns:

- density
- velocity
- diameter
- viscosity
- reynolds_number
- flow_type

## Machine Learning Module

Models trained:

- Logistic Regression (scaled, class-balanced)
- Decision Tree (class-balanced, controlled depth)

Pipeline behavior:

- Feature inputs: density, velocity, diameter, viscosity
- Leakage prevention: reynolds_number is never used as an ML feature
- Split strategy: train/validation/test with stratification
- Outputs:
  - Accuracy
  - Confusion matrix
  - Classification report
  - Predictions vs actual CSV

## Visualization Module

Generated charts:

- Reynolds number distribution histogram
- Flow classification region scatter plot
- Confusion matrix heatmap
- Model performance comparison chart

Charts are exported to:

- backend/artifacts/figures/

## Backend API

Base URL: /api/v1

Main endpoints:

- POST /predict
- POST /upload-csv
- GET /metrics
- GET /charts/reynolds-distribution
- GET /charts/flow-regions
- POST /train/default
- GET /health

## Frontend UI (Vite + React + TypeScript)

Features:

- Manual parameter input with numeric fields and interactive sliders
- Real-time display of Reynolds number, physics class, and ML prediction
- Distribution, region, and model performance charts
- CSV upload workflow with mismatch highlighting
- Responsive layout for desktop and mobile

## Setup and Run

## 1) Backend

```bash
cd backend
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

On first startup, if no model artifact exists, the API auto-generates data and trains a model.

Optional explicit training run:

```bash
cd backend
python -m scripts.train_and_export --samples 3000 --seed 42
```

## 2) Frontend

```bash
cd frontend
npm install
npm run dev
```

Frontend default: http://localhost:5173
Backend default: http://127.0.0.1:8000

If needed, configure frontend API URL via:

```bash
# frontend/.env
VITE_API_BASE_URL=http://127.0.0.1:8000/api/v1
```

## Run Tests

```bash
cd backend
pytest -v
```

## Deployment

You can deploy this project with either:

1. One platform deployment (Render for backend + frontend)
2. Split deployment (Render backend + Vercel frontend)

### Option A: One-Click Render Blueprint (Recommended)

This repository includes a blueprint file at [render.yaml](render.yaml) that defines both services.

Steps:

1. Push this project to GitHub.
2. In Render, select New > Blueprint.
3. Connect your repository and choose the branch.
4. Render reads [render.yaml](render.yaml) and creates:
  - fluid-flow-backend (Python Web Service)
  - fluid-flow-frontend (Static Site)
5. Deploy both services.
6. After first deploy, verify:
  - Backend health: https://<your-backend-domain>/api/v1/health
  - Frontend loads and can call backend APIs.

If Render assigns different domains than the default names, update these env vars in Render dashboard:

- ALLOWED_ORIGINS on backend service
- VITE_API_BASE_URL on frontend service

### Option B: Render Backend + Vercel Frontend

#### Backend (Render)

1. Create a Web Service with root directory backend.
2. Build command:

```bash
pip install -r requirements.txt
```

3. Start command:

```bash
uvicorn main:app --host 0.0.0.0 --port $PORT
```

4. Set backend env vars from [backend/.env.example](backend/.env.example).
5. Set ALLOWED_ORIGINS to your Vercel frontend URL.

#### Frontend (Vercel)

1. Import this repo in Vercel with root directory frontend.
2. Vercel config is already provided in [frontend/vercel.json](frontend/vercel.json).
3. Add environment variable:

```text
VITE_API_BASE_URL=https://<your-render-backend-domain>/api/v1
```

4. Deploy.

### Post-Deployment Validation

1. Open frontend URL.
2. Submit a manual prediction.
3. Upload [examples/sample_input.csv](examples/sample_input.csv).
4. Confirm no CORS errors in browser console.
5. Confirm backend endpoint [backend/app/main.py](backend/app/main.py) health route returns status ok.

## Sample Output Snippets

Single prediction response example:

```json
{
  "reynolds_number": 124775.0,
  "physics_flow_type": "Turbulent",
  "ml_flow_type": "Turbulent",
  "agreement": true,
  "ml_probabilities": {
    "Laminar": 0.00,
    "Transitional": 0.01,
    "Turbulent": 0.99
  },
  "message": "Physics and ML predictions are consistent."
}
```

Batch upload summary example:

```json
{
  "total_samples": 120,
  "matches": 111,
  "mismatches": 9,
  "agreement_rate": 0.925,
  "mismatch_breakdown": {
    "Boundary proximity": 6,
    "Feature interaction mismatch": 3
  }
}
```

## Comparison Logic

For each sample:

- Physics class is computed directly from Reynolds number.
- ML class is predicted by the trained model.
- Agreement is checked.
- Mismatch reason is categorized, especially near transition boundaries.

This makes the system useful not only for prediction, but also for interpretability and engineering diagnostics.

## Submission Notes

This project is intentionally structured as an engineering software system, not a single script:

- Layered architecture
- Modular reusable functions
- Reproducible training artifacts
- API + UI integration
- Automated tests
- Documentation with theory and execution steps
