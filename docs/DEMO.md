# Evaluation-day demo checklist

Prometheus and Grafana run **locally** in `docker compose`; Prometheus scrapes both the local API and the
live Render API, so cloud monitoring is shown from the laptop.

## The day before

1. `docker compose up -d --build` once: the first build downloads PyTorch (~10 min). After that the images
   are cached and start in seconds.
2. Make sure `models/patchtst/` exists (on a fresh machine: `dvc pull`, needs DagsHub credentials).
3. Do one full dry run of the steps below.

## On the day (~2 minutes)

1. Start **Docker Desktop** and wait for "Engine running".
2. In the project folder:
   ```bash
   docker compose up -d
   docker compose ps          # 4 containers running; api + ui "healthy"
   ```
3. Refresh the live-data fallback: GitHub → Actions → "Live data snapshot" → **Run workflow** (GitHub's
   hourly schedule is best-effort and can lag ~8 h).
4. Wake Render a minute early (free instances sleep after 15 min idle):
   - https://smogcast-api-latest-1.onrender.com/health
   - https://smogcast-ui-latest.onrender.com
5. Generate traffic so the graphs move:
   ```bash
   python scripts/load_test.py --url http://localhost:8000 --n 60
   ```
6. Show:

   | URL | What to point at |
   |---|---|
   | http://localhost:9090/targets | `smogcast-api` (local) and `smogcast-api-cloud` (Render) both **UP** |
   | http://localhost:9090/alerts | 5 alert rules: ApiDown, HighErrorRate, HighLatencyP95, InputDriftDetected, ModelNotLoaded |
   | http://localhost:9090/query | run a query live (below) |
   | http://localhost:3000 | Grafana dashboard; the **Deployment** dropdown switches local / cloud |
   | http://localhost:8000/metrics | raw metrics exposed by the API |
   | http://localhost:8501 | local Streamlit UI (same image as on Render) |

## Prometheus queries

```promql
up                                                   # is each API alive (1/0)
sum(smogcast_predictions_total) by (mode)            # forecasts served: manual vs live
rate(http_requests_total[1m])                        # requests per second
histogram_quantile(0.95, sum by (le) (rate(http_request_duration_seconds_bucket[5m])))   # p95 latency
smogcast_input_drift_psi                             # drift score (PSI) per input channel
smogcast_live_data_source_total                      # live window from open-meteo vs hourly-snapshot
```

## If something goes wrong

| Problem | Fix |
|---|---|
| Docker won't start / build fails | Demo the cloud: Render API + UI and the green GitHub Actions run; Grafana/Prometheus screenshots are in the report |
| Port already in use (e.g. 3000) | Stop the other app, or `docker compose down` then `docker compose up -d` |
| Grafana graphs empty | Re-run the load test, wait 10–20 s |
| Cloud target DOWN | Render was asleep: open its `/health` URL and wait ~50 s |
| Live forecast fails on Render | Open-Meteo rate-limits Render's shared IP; the API falls back to the hourly snapshot (`data_source` in the response). Use "Upload a 168-hour window" with the bundled sample if both fail |

Shut down afterwards: `docker compose down`.

## Likely questions

- **Why isn't Prometheus in the cloud?** Free hosts give one container per service and no persistent disk,
  so Prometheus's time-series storage would be wiped on every restart. Running it locally and scraping the
  cloud API gives the same monitoring without paid storage.
- **How does Prometheus get the data?** Pull model: it requests `/metrics` from each API every 5 s (30 s for
  the cloud target); the app never pushes.
- **What triggers retraining?** Weekly Evidently drift check (`drift-retrain.yml`): if ≥ 50 % of input
  channels drift, a `repository_dispatch` starts the retrain job → `dvc repro` → new MLflow version →
  commit → CI/CD redeploys.
