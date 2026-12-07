# SmogCast – Lahore AQI Forecasting (MLOps)

SmogCast forecasts Lahore's Air Quality Index **24h and 48h ahead** from hourly PM2.5 and weather history.
Milestone 1 is a fully reproducible core ML pipeline: ingestion → validation → features → baseline and main models → evaluation → model registry. It uses DVC for data/pipeline versioning and MLflow for experiment tracking, both hosted on **DagsHub** (free, no AWS).

- **GitHub:** https://github.com/RizwanArshad845/MLOPS-PROJECT
- **DagsHub (DVC remote):** https://dagshub.com/RizwanArshad845/ML_PRO
- **MLflow tracking server:** https://dagshub.com/RizwanArshad845/ML_PRO.mlflow
- **Live API (Render):** `https://smogcast-api-latest-1.onrender.com/docs` (free tier: sleeps after 15 min idle, first request takes ~50 s)
- **Live dashboard:** `https://smogcast-ui-latest.onrender.com`

Phase 2 productionizes the pipeline: FastAPI inference server, Streamlit UI, Docker/docker-compose, GitHub Actions CI/CD to GHCR + Render, Prometheus/Grafana monitoring, and Evidently drift detection with an automatic retraining trigger. Report: [docs/report/SmogCast_Phase2_Report.pdf](docs/report/SmogCast_Phase2_Report.pdf). See [docs/PHASE2_PLAN.md](docs/PHASE2_PLAN.md) and the architecture diagram in [docs/architecture.png](docs/architecture.png).

## Pipeline

```
ingest_aqi ─┐
            ├─> validate ─> featurize ─┬─> train_baselines ─┐
ingest_weather ┘                        ├─> train_gbm ───────┼─> evaluate (+ register in Staging)
                                        └─> train_patchtst ──┘
```

| Stage | What it does |
|---|---|
| `ingest_aqi` | Hourly PM2.5 from OpenAQ v3 ground sensors near Lahore, gaps filled from the Open-Meteo Air Quality API |
| `ingest_weather` | Hourly temperature, humidity, wind, pressure, precipitation from the Open-Meteo archive |
| `validate` | pandera schema/range checks, null fractions, hourly continuity, stuck-sensor detection → `reports/validation.json` (fails the pipeline on error) |
| `featurize` | PM2.5 → US-EPA AQI, lags, rolling stats, cyclic calendar features, 24h/48h targets, chronological split (test = Oct–Dec 2024 smog season) |
| `train_baselines` | Persistence and Ridge regression |
| `train_gbm` | XGBoost and LightGBM (comparison benchmark) |
| `train_patchtst` | **Main model:** multivariate PatchTST transformer (Hugging Face) |
| `evaluate` | Comparison table, `reports/metrics.json`, registers `smogcast-patchtst` in the MLflow Model Registry → **Staging** |

Metrics: MAE, RMSE, sMAPE and AQI-category accuracy per horizon. Every run logs params, metrics, plots and the model to MLflow, tagged with the git commit and data hashes.

## Setup

Requires Python 3.10+ (tested on 3.13). In PowerShell, activate the venv with `.venv\Scripts\Activate.ps1`.

```bash
git clone https://github.com/RizwanArshad845/MLOPS-PROJECT.git && cd MLOPS-PROJECT
python -m venv .venv && .venv\Scripts\activate      # Windows (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
copy .env.example .env                              # then fill in the keys
```

`.env` needs:
- `OPENAQ_API_KEY` – free key from explore.openaq.org (optional; without it only Open-Meteo PM2.5 is used)
- `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` – from the DagsHub repo's *Remote → Experiments* tab (the password is a DagsHub access token)

DVC remote credentials (stored locally, never committed):
```bash
dvc remote modify origin --local auth basic
dvc remote modify origin --local user <dagshub-username>
dvc remote modify origin --local password <dagshub-token>
```

## How to run

```bash
dvc pull            # get the versioned data/models from DagsHub (optional)
dvc repro           # run / reproduce the whole pipeline from scratch
dvc push            # upload new data + model versions to DagsHub
dvc dag             # pipeline diagram
dvc metrics show    # model comparison
```

All configuration (dates, splits, features, hyperparameters, registry stage) lives in `params.yaml`. Change a value and run `dvc repro`; only the affected stages re-run.

To experiment, change a value in `params.yaml` (for example `patchtst.epochs: 30`, or add a lag of 168), run `dvc repro`, check `dvc params diff` and `dvc metrics show`, then compare the runs in the DagsHub MLflow UI.

### Data validation checks (`src/validate/validate.py`)

| Check | Fails when |
|---|---|
| `schema_and_ranges` | Wrong data types, duplicate timestamps, values outside the ranges in `params.yaml` (e.g. humidity above 100) |
| `null_fraction` | Any column has more than 10% missing values (`pm25_openaq` is exempt: it is the optional source) |
| `hourly_continuity` | Timestamps out of order, or more than 10% of hours missing |
| `stuck_sensor` | The same OpenAQ reading repeats for more than 24 hours (`_longest_constant_run` finds the longest run) |

## Folder structure

```
├── data/                 # DVC-managed (git-ignored): raw/ and processed/
├── models/               # DVC-managed trained models
├── reports/              # validation.json, metrics/*.json, metrics.json, comparison.csv
├── .github/workflows/    # ci.yml (lint/test/build/push/deploy), drift-retrain.yml, live-snapshot.yml
├── monitoring/           # prometheus.yml, alert_rules.yml, grafana provisioning + dashboard
├── ui/                   # Streamlit app + Dockerfile
├── tests/                # pytest suite
├── scripts/              # load_test.py, build_grafana_dashboard.py
├── Dockerfile, docker-compose.yml
├── src/
│   ├── serving/          # api.py (FastAPI), model_loader.py, live.py (Open-Meteo window + snapshot fallback), publish_snapshot.py
│   ├── monitoring/       # drift.py (PSI), drift_report.py (Evidently + retrain trigger), roll_params.py
│   ├── ingest/           # aqi.py (OpenAQ + Open-Meteo AQ), weather.py, http.py (retrying client)
│   ├── validate/         # validate.py (pandera checks)
│   ├── features/         # build_features.py
│   ├── models/           # tabular.py (persistence/ridge/xgboost/lightgbm), patchtst.py, patchtst_pyfunc.py
│   ├── evaluate/         # metrics.py, evaluate.py (comparison + registry)
│   └── utils/            # common.py (params, MLflow setup, AQI conversion)
├── docs/PLAN.md          # project plan
├── dvc.yaml / dvc.lock   # pipeline definition / locked state
├── params.yaml
└── requirements.txt
```

## Using the registered model

```python
import mlflow
model = mlflow.pyfunc.load_model("models:/smogcast-patchtst/Staging")
forecast = model.predict(last_168_hours_df)   # -> 48 hourly AQI forecasts
```

## Phase 2 — serving, monitoring, CI/CD

### Run the whole stack (one command)

```bash
dvc pull models/patchtst          # trained model from DagsHub
docker compose up --build -d
```

| Service | URL | What |
|---|---|---|
| API | http://localhost:8000/docs | FastAPI + PatchTST |
| UI | http://localhost:8501 | Streamlit dashboard |
| Prometheus | http://localhost:9090 | scrapes `/metrics` every 5 s, alert rules in `monitoring/prometheus/alert_rules.yml` |
| Grafana | http://localhost:3000 | provisioned dashboard *SmogCast — Service & Model Health* (anonymous view, admin/admin) |

`python scripts/load_test.py --n 60` generates traffic so the dashboards fill up.

### API

| Endpoint | Description |
|---|---|
| `GET /health` | status, model source/version (503 if the model failed to load) |
| `POST /predict` | body `{"history": [168+ hourly rows of aqi, temperature_2m, relative_humidity_2m, wind_speed_10m, surface_pressure, precipitation, wind_u, wind_v]}` → 48 hourly AQI forecasts with EPA categories |
| `GET /predict/live` | builds the latest 168-hour window from Open-Meteo (same `series_from_frames` transform as training) and forecasts the next 48 h; falls back to the hourly snapshot when Open-Meteo rate-limits (`data_source` in the response says which) |
| `GET /drift` | PSI per input channel of the last request vs training data for the same month |
| `GET /metrics` | Prometheus metrics |

```bash
curl -s localhost:8000/predict/live | jq '.aqi_24h, .aqi_48h'
```
`docs/sample_window.csv` is a ready-made 168-hour window for `/predict` (and the UI's upload tab).

The model is loaded from `models/patchtst` (DVC) by default; `MODEL_SOURCE=registry` loads `models:/smogcast-patchtst/Staging` from the DagsHub MLflow registry instead.

### Monitoring, drift and retraining

- **Service health:** request rate, latency percentiles, status codes and errors (`prometheus-fastapi-instrumentator`).
- **Model health:** forecast AQI distribution, latest 1/24/48 h forecasts, inference time, failures by reason.
- **Data drift (online):** every request's window is scored with PSI against month-matched training data (`reports/reference_stats.json`, DVC stage `reference_stats`) → `smogcast_input_drift_psi`, `smogcast_drift_detected`.
- **Data drift (batch):** `python -m src.monitoring.drift_report --source live|logs` writes an Evidently report to `reports/drift/`. When ≥50% of the inputs drift it fires a GitHub `repository_dispatch` (`retrain`).
- **Structured logs:** `logs/predictions.jsonl` (one line per forecast) and `logs/inputs.jsonl`.
- **Live-data snapshot:** Open-Meteo's free API limits requests per IP, and free cloud hosts (Render) share egress IPs, so `/predict/live` often gets HTTP 429 there. `.github/workflows/live-snapshot.yml` runs hourly, builds the same 168 h window on a GitHub runner (`python -m src.serving.publish_snapshot`) and force-pushes it to the orphan `live-data` branch; the API reads it only when Open-Meteo fails and only if it is < 24 h old (GitHub runs scheduled workflows on a best-effort basis, often hours late).
- **Retraining:** `.github/workflows/drift-retrain.yml` runs weekly (or on dispatch/manual): Evidently drift check → if drift, roll the data window forward (`src.monitoring.roll_params`), `dvc repro` (re-ingest → validate → train → evaluate → register a new MLflow version), `dvc push`, commit the lock file, re-run CI/CD to redeploy.

### CI/CD (`.github/workflows/ci.yml`)

On every push: **ruff lint → pytest** (API, features, drift; a stub model keeps CI light). On `main`: `dvc pull` the model → **build & push** `ghcr.io/rizwanarshad845/smogcast-api` and `smogcast-ui` (tagged `sha-<commit>`) → smoke-test the API container → **deploy**: Render deploy hooks are called with `imgURL=ghcr.io/...:sha-<commit>`, so the cloud runs exactly the image CI tested (rollback = redeploy an older tag) → wait until the live `/health` reports the new version.

Secrets (GitHub environment `MLOPS PORJECT`): `DAGSHUB_USERNAME`, `DAGSHUB_TOKEN`, `RENDER_API_DEPLOY_HOOK`, `RENDER_UI_DEPLOY_HOOK`, optional `OPENAQ_API_KEY`; environment variable `RENDER_API_URL`. The GHCR packages must be public so Render can pull them. (Hugging Face Spaces was the first choice, but Docker Spaces are now a paid feature.)

### Tests

```bash
pip install --requirement requirements-dev.txt
ruff check . && pytest
```

## Team
Rizwan Arshad (23L-0681), Rameel Naveed (23L-0683)
