# Phase 2: Productionizing SmogCast (Lahore AQI forecasting)

## Context
Phase 1 built a DVC + DagsHub + MLflow pipeline. It ingests OpenAQ/Open-Meteo data, builds features, trains Ridge, XGBoost/LightGBM and PatchTST, and registers `smogcast-patchtst` (Staging). The instructor wants a **Transformer forecaster (PatchTST) as the main model**, so the API serves PatchTST.

Phase 2 needs:
- an API with `/predict` and `/health`
- a Streamlit UI
- Docker and docker-compose
- GitHub Actions CI/CD
- a free cloud deployment
- Prometheus/Grafana monitoring, drift detection and a retraining trigger
- a draw.io architecture diagram
- a 3–4 page PDF report and a zip file

**Decisions made:**
- Hosting: Hugging Face Spaces (Docker), on the free tier. **Changed:** Docker Spaces became paid, so the GHCR images are deployed to Render's free web services instead (deploy hook with `imgURL`).
- UI: Streamlit.
- Container registry: GHCR.
- Inputs: two modes, a manual 168-hour window and a live fetch.
- Model: PatchTST.

Prometheus and Grafana run in docker-compose on our machine. The cloud API exposes `/metrics`, so the same metrics are visible in the cloud too.

## Existing code to reuse
- `src/models/patchtst_pyfunc.py`:
  - `CHANNELS` (8 channels)
  - the `PatchTSTForecaster` loading and prediction logic. It needs the last 168 complete hourly rows, uses `models/patchtst/scaler.json`, and returns `horizon_h` and `aqi_forecast` clipped to 0–500.
- `src/utils/common.py`:
  - `pm25_to_aqi`, `aqi_category`, `load_params`, `setup_mlflow`
  - the path constants `ROOT` and `MODELS`
- `src/features/build_features.py`: `build_series`. I'll pull out a pure `series_from_frames(aqi_df, weather_df, p)` so the training pipeline and the live API compute AQI, `wind_u`/`wind_v` and the interpolation the same way. `build_series` will call it, so DVC outputs don't change.
- `src/ingest/http.py`: `session()` and `get_json()`, which retry failed requests.
- `src/ingest/aqi.py` (`fetch_openmeteo`) and `src/ingest/weather.py`: the same variables, called against Open-Meteo's live **forecast** and **air-quality** endpoints with `past_days=8` instead of the archive endpoint.

## Files to add

### 1. Serving layer: `src/serving/`
- **`model_loader.py`**
  - Loads PatchTST from the MLflow registry (`models:/smogcast-patchtst/Staging`) when the `MLFLOW_TRACKING_*` env vars are set.
  - Otherwise it falls back to the local `models/patchtst/` folder, which comes from `dvc pull` and is copied into the image.
  - It loads once, at startup.
- **`live.py`**
  - `fetch_recent_window()` gets about 192 hours of pm2_5 and weather data.
  - It then calls `series_from_frames`, keeps the last 168 complete rows and returns a DataFrame.
- **`api.py`** (FastAPI):
  - `GET /health` returns the status, whether the model is loaded, the model source (registry or local) and the version.
  - `POST /predict` takes `{"history": [{aqi, temperature_2m, …, wind_v} × 168]}`. Pydantic checks the length, missing values and ranges. It returns 48 hourly forecasts with `aqi_category`.
  - `GET /predict/live` fetches the current data and runs the same prediction.
  - `GET /metrics` serves Prometheus metrics through `prometheus-fastapi-instrumentator` (latency histogram, request counts by status, errors). It also adds custom metrics:
    - `smogcast_prediction_aqi` (histogram)
    - `smogcast_input_drift_psi{channel}` (gauge)
    - `smogcast_drift_detected` (gauge)
  - `GET /drift` reports drift for each channel.
  - Each prediction is written as a JSON line to `logs/predictions.jsonl`, giving structured logs.
- **`src/monitoring/drift.py`**
  - At startup, the reference statistics come from `data/processed/train.parquet` and are saved as `models/reference_stats.json` at build time.
  - After each request, it computes PSI for each channel over a rolling buffer of recent inputs. This uses only numpy, so the API image stays small.
  - The script `python -m src.monitoring.drift_report` writes an **Evidently** `DataDriftPreset` HTML report comparing the training data with the logged inputs, saved to `reports/drift/`. When the share of drifted columns is above a threshold, it calls a GitHub `repository_dispatch` (`event_type: retrain`) and the retraining workflow starts.

### 2. UI: `ui/app.py` (Streamlit)
- A "Live forecast" button calls `/predict/live`.
- It also accepts a CSV upload for `/predict`.
- It shows a Plotly line chart of the 48-hour forecast, colour bands for the AQI categories, and the health status.
- `API_URL` is read from an env var.

### 3. Containers
- **`requirements-serve.txt`**: fastapi, uvicorn, pydantic, prometheus-fastapi-instrumentator, pandas, numpy, requests, pyyaml, python-dotenv, transformers, safetensors, mlflow-skinny<3, and **CPU-only torch** (from `--extra-index-url https://download.pytorch.org/whl/cpu`), which keeps the image to roughly 1 GB.
- **`requirements-ui.txt`**: streamlit, requests, plotly, pandas.
- **`requirements-dev.txt`**: ruff, pytest, httpx, evidently.
- **`Dockerfile`** (API):
  - `python:3.11-slim`, a non-root user, and a `HEALTHCHECK` on `/health`.
  - Copies `src/`, `params.yaml` and `models/patchtst/` + `reference_stats.json`.
  - Runs `uvicorn src.serving.api:app --port ${PORT:-8000}`.
- **`ui/Dockerfile`**: Streamlit on port 8501.
- **`docker-compose.yml`**: four services, started with one command, `docker compose up --build`:
  - `api` on 8000
  - `ui` on 8501
  - `prometheus` on 9090
  - `grafana` on 3000, with provisioning
- **`monitoring/prometheus.yml`**: scrapes `api:8000/metrics` every 5 seconds and includes an alert rule file (`drift_detected == 1`, error rate > 5%, p95 latency > 2s).
- **`monitoring/grafana/provisioning/`**:
  - a Prometheus datasource
  - a dashboard JSON, "SmogCast Service & Model Health", with panels for request rate, p50/p95 latency, error rate, prediction AQI distribution, PSI per channel and drift status
  - anonymous viewer login so screenshots are easy

### 4. Tests: `tests/`, plus `pytest.ini` and `ruff.toml`
- **`test_api.py`**: uses TestClient with a stub predictor, so CI doesn't need the model. Covers:
  - `/health` returns 200
  - a valid `/predict` returns 48 rows with categories
  - the wrong length or a NaN gives a 422
  - `/metrics` exposes the custom metrics
- **`test_features.py`**: covers the `series_from_frames` wind components, `pm25_to_aqi` breakpoints and `aqi_category`.
- **`test_drift.py`**: identical distributions give a PSI of about 0, and shifted ones give a high PSI.
- **`test_model_smoke.py`**: is skipped when `models/patchtst` is missing. It runs the real model on a window from `test.parquet`.

### 5. CI/CD: `.github/workflows/`
- **`ci.yml`** runs on every push or PR:
  1. `lint`: `ruff check .`
  2. `test`: `pytest`
  3. `build-push`, only on `main`:
     - `dvc pull models/patchtst` with the DagsHub secrets
     - builds the reference stats
     - `docker/build-push-action` pushes to `ghcr.io/rizwanarshad845/smogcast-api:{sha,latest}` using `GITHUB_TOKEN`
  4. `deploy`, only on `main`:
     - `huggingface_hub upload_folder` pushes the API Space (Dockerfile, src, models and a Space README with `sdk: docker`, `app_port: 7860`) and the UI Space (Streamlit SDK, `API_URL` set to the API Space URL)
     - a smoke `curl` of `https://<user>-smogcast-api.hf.space/health`
- **`retrain.yml`** runs on `workflow_dispatch`, a weekly `schedule` cron, or `repository_dispatch: [retrain]`:
  1. `dvc pull`, then `dvc repro`, then `dvc push`
  2. MLflow logs the run and registers a new version
  3. commits `dvc.lock` and the metrics with `[skip ci]`
  4. fires the CI deploy
- **GitHub repo secrets the user must add:**
  - `DAGSHUB_USERNAME`, `DAGSHUB_TOKEN`
  - `HF_TOKEN` (write access)
  - `HF_USERNAME`

### 6. Cleanup before committing
The uncommitted changes in README.md and `src/validate/validate.py` look pasted in by accident.
- The DVC commands block moves into a proper README section.
- The ASCII table in `validate.py` moves into the README. Leaving it in `validate.py` would change the DVC dependency hash.
- New README sections: API usage, Docker, Monitoring, CI/CD, Deployment links and Retraining.

### 7. Architecture diagram: draw.io through Claude in Chrome
- I'll write the mxGraph XML myself and save it as `docs/architecture.drawio`.
- The diagram has five swimlanes, connected with arrows:
  - **Data/DVC:** OpenAQ/Open-Meteo, then DVC stages, then DagsHub storage
  - **MLflow registry:** DagsHub MLflow
  - **CI/CD:** GitHub, then Actions (lint, test, build, then GHCR, then HF Spaces), plus the retrain workflow
  - **Serving:** FastAPI container and Streamlit
  - **Monitoring:** Prometheus, Grafana, Evidently, and the drift loop back to retrain
- In Chrome, I'll open app.diagrams.net and import it with Arrange → Insert → Advanced → From Text / Extras → Edit Diagram.
- I'll adjust the layout, then export `docs/architecture.png` (and keep the `.drawio` source).

### 8. Report PDF and zip
- `docs/report/report.html` follows the course format:
  - title and team (23L-0681 Rizwan Arshad, 23L-0683 Rameel Naveed)
  - links to GitHub, DagsHub/MLflow, the HF API Space (`/docs`) and the UI Space
  - the architecture diagram
  - screenshots
  - a write-up of the whole project. It states honestly that PatchTST does about as well as persistence and why it is still the main model, per the instructor.
- It's rendered to `docs/report/SmogCast_Phase2_Report.pdf` (3–4 pages) with headless Chrome or the pdf skill.
- **Screenshots** go in `docs/screenshots/`. I'll take the browser ones through Chrome: the green Actions run, Grafana, Prometheus targets, the HF `/docs` response and the Streamlit UI. **You'll take** the screenshot of `docker compose ps` running in the terminal.
- `scripts/make_zip.ps1` builds `23L-0681_23L-0683_Phase2.zip` and leaves out `.git`, `venv`, `__pycache__`, `data/`, `models/`, `mlruns/`, `.env` and `.dvc/cache`.

## Order of work
0. Save this plan to the repo as `docs/PHASE2_PLAN.md`, next to the Phase 1 `docs/PLAN.md`.
1. Cleanup and refactor `series_from_frames`, then run `dvc repro` to confirm nothing changes.
2. Serving, then tests, then the UI.
3. Docker and compose, then the Prometheus/Grafana config, then verify everything locally.
4. Drift monitoring, the Evidently report and the retrain hook.
5. CI and deploy workflows. You'll create the HF Spaces and token and add the GitHub secrets (I'll give the exact steps). Then push and get CI green.
6. The draw.io diagram in Chrome.
7. Screenshots, the PDF report and the zip.

## Verification
- `ruff check .` and `pytest -q` pass locally.
- `docker compose up --build`:
  - `curl localhost:8000/health` returns 200.
  - `curl localhost:8000/predict/live` returns 48 forecasts.
  - Posting the test window to `/predict` works.
- Streamlit at :8501 renders the chart.
- Prometheus at :9090 shows the `api` target as UP.
- The Grafana dashboard at :3000 fills in after about 20 scripted requests (`scripts/load_test.py`).
- `python -m src.monitoring.drift_report` writes the HTML report. With `DRY_RUN=1` it logs the dispatch payload instead of sending it.
- On GitHub, all CI jobs are green, the GHCR image is published and the HF Space `/health` returns 200 publicly.
- The PDF opens with 3–4 pages and all links and screenshots. The zip has no excluded folders.
