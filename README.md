# AstroHealth

A full-stack astronaut health monitoring platform built for the NASA Space Apps Challenge. It combines a React dashboard with a suite of 16 PyTorch deep learning models that assess astronaut health across five areas: radiation exposure, psychological state, altered gravity, respiration, and nutrition.

This is a team project. This repository is my copy of the team codebase; my main contribution was the deep learning models in `models/`.

> **Work in progress:** the app runs locally and the full pipeline (form -> Express API -> FastAPI model service -> MongoDB report) works end to end, but it is not deployed. The models are technical prototypes trained on synthetic, rule-derived data. They are not clinically validated and must not be used for real medical decisions.

## What it does

An operator (or astronaut) enters health measurements through assessment forms grouped by body system:

- **Radiation** - dose measurements, blood counts, and biodosimetry assays (gamma-H2AX, micronucleus, comet assay)
- **Psychological** - sleep metrics, mood and stress scores, a full PHQ-9 depression screening, plus cognitive puzzles
- **Gravity** - bone density markers, muscle mass/strength, balance and orthostatic tolerance
- **Respiration** - PaO2, PaCO2, blood pH
- **Nutrition** - iron panel, hydration, and a 10-feature nutrition monitor

Each submission is validated by the Express backend, forwarded to the FastAPI model service, scored by every specialist model that has complete inputs, and stored as a timestamped report in MongoDB. Reports can be reviewed in a history view per astronaut.

## Architecture

```
frontend/   React 19 + Vite + Tailwind CSS 4 dashboard and assessment forms
backend/    Node 22 + Express 5 + Mongoose API; validates input, saves reports to MongoDB
models/     16 PyTorch specialist models, standalone interpreter, and FastAPI serving layer
api/        Vercel ASGI entrypoint that mounts the model service under /model
shared/     Single source of truth for measurement keys, labels, and units (used by all layers)
```

Request flow: browser -> Vite proxy -> Express (`/api/*`) -> FastAPI model service (`/api/*`) -> response saved as a report document in MongoDB -> returned to the frontend.

## Machine learning models

Each specialist is a small feed-forward PyTorch network (3 linear layers, 32 hidden units, ReLU) trained per organ system. Models run in two modes: softmax multi-class or multi-label sigmoid with thresholds. Checkpoints (`.pth`) ship with exact feature contracts, normalization stats, and label lists; the interpreter rejects missing or extra input features rather than guessing.

| Specialist | Area | Features | Held-out accuracy* |
| --- | --- | --- | --- |
| heart_vitals | Dashboard | 6 | 0.95 |
| cardiovascular | Dashboard | 5 | 0.86 |
| bone_health | Gravity | 7 | 0.96 |
| muscle_balance | Gravity | 6 | 0.96 |
| altered_gravity | Gravity | 6 | 0.40 |
| iron_hemoglobin | Nutrition | 3 | 0.77 |
| hydration | Nutrition | 1 | 0.70 |
| nutrition_monitor | Nutrition | 10 | 0.78 |
| respiration | Respiration | 3 | 0.87 |
| radiation_exposure | Radiation | 2 | 0.52 |
| radiation_biodosimetry | Radiation | 2 | 0.95 |
| immune_system | Radiation | 1 | 0.85 |
| sleep_quality | Psychological | 4 | 0.61 |
| kidney_bmp | Kidney BMP | 9 | 0.95 (micro-F1) |
| kidney_urinalysis | Kidney Urinalysis | 8 | 0.99 (micro-F1) |
| liver | Liver Function | 8 | 0.98 (micro-F1) |

\* These numbers come from the training audits in `models/reports/` and were measured on held-out splits of **synthetic, rule-derived datasets** (see `models/datasets/`). They show the models learned the labeling rules in the data; they are **not** clinical performance measures. Three further specialists (ECG, lipid panel, toxins) are documented but blocked because the required input features are not available.

## Running locally

You need Node 22, Python 3.12+, and a MongoDB connection string.

**1. Model service (FastAPI + PyTorch, CPU)**

```bash
python -m venv models/.venv
# Windows: models/.venv/Scripts/python -m pip install ...
models/.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
models/.venv/bin/python -m pip install -r models/requirements-api.txt
models/.venv/bin/python -m uvicorn models.api.main:app --host 127.0.0.1 --port 8000
```

Check `http://127.0.0.1:8000/health` (should report 16 loaded models) and `http://127.0.0.1:8000/docs` for Swagger UI.

**2. Backend (Express)**

```bash
cd backend
cp .env.example .env   # set MONGODB_URI and MODEL_API_URL=http://127.0.0.1:8000
npm install
node src/index.js      # listens on port 5000
```

**3. Frontend (Vite)**

```bash
cd frontend
npm install
npm run dev            # http://127.0.0.1:5173, proxies /api to the backend
```

**Standalone model inference** (no servers needed):

```bash
cd models
pip install -r requirements.txt
python interpreter.py --model respiration --input examples/respiration_input.json --output result.json
```

## Testing

- Backend: `cd backend && npm test` (mocked model HTTP and database writes, validated against the real Mongoose schema)
- Frontend: `cd frontend && npm test`, plus `npm run build` and `npm run lint`
- Model API: `models/tests/test_api.py`

## Deployment

`vercel.json` builds the frontend and exposes Express at `/api/*` and FastAPI at `/model/*` on Vercel. See `DEPLOYMENT.md` for the required environment variables.

## Team

Built by a team for the NASA Space Apps Challenge.

- **Mahmoud Aboasi** - deep learning models (`models/`): dataset preparation, training, evaluation, the standalone interpreter, and the FastAPI serving layer
- **[Teammate name]** - [contribution]
- **[Teammate name]** - [contribution]

## Disclaimer

AstroHealth is a hackathon prototype. The datasets are synthetic, the models are not clinically validated, and nothing in this project is medical advice.
