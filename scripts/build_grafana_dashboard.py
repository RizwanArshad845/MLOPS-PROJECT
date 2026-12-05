"""Generate monitoring/grafana/dashboards/smogcast.json (run after editing panels here)."""
import json
from pathlib import Path

DS = {"type": "prometheus", "uid": "prometheus"}
J = 'job=~"$job"'
_id = iter(range(1, 100))


def panel(title, kind, targets, x, y, w, h, unit=None, thresholds=None, **extra):
    fc = {"defaults": {"unit": unit} if unit else {}, "overrides": []}
    if thresholds:
        fc["defaults"]["thresholds"] = {"mode": "absolute", "steps": [
            {"color": c, "value": v} for v, c in thresholds]}
        fc["defaults"]["color"] = {"mode": "thresholds"}
    return {"id": next(_id), "type": kind, "title": title, "datasource": DS, "fieldConfig": fc,
            "gridPos": {"x": x, "y": y, "w": w, "h": h},
            "targets": [{"datasource": DS, "expr": e, "legendFormat": lf, "refId": chr(65 + i)}
                        for i, (e, lf) in enumerate(targets)], **extra}


OK_BAD = [(None, "red"), (1, "green")]
panels = [
    {"id": next(_id), "type": "row", "title": "Service health", "gridPos": {"x": 0, "y": 0, "w": 24, "h": 1}},
    panel("API up", "stat", [(f'up{{{J}}}', "{{job}}")], 0, 1, 4, 4, thresholds=OK_BAD,
          options={"colorMode": "background"}),
    panel("Model loaded", "stat", [(f'smogcast_model_loaded{{{J}}}', "{{job}}")], 4, 1, 4, 4,
          thresholds=OK_BAD, options={"colorMode": "background"}),
    panel("Forecasts served", "stat", [(f'sum(smogcast_predictions_total{{{J}}})', "total")], 8, 1, 4, 4),
    panel("Error rate (5xx, 5m)", "stat",
          [(f'100 * sum(rate(http_requests_total{{{J},status="5xx"}}[5m])) / '
            f'clamp_min(sum(rate(http_requests_total{{{J}}}[5m])), 1e-9)', "5xx %")], 12, 1, 4, 4,
          unit="percent", thresholds=[(None, "green"), (1, "orange"), (5, "red")]),
    panel("p95 /predict latency", "stat",
          [(f'histogram_quantile(0.95, sum by (le) (rate(http_request_duration_seconds_bucket'
            f'{{{J},handler=~"/predict.*"}}[5m])))', "p95")], 16, 1, 4, 4, unit="s",
          thresholds=[(None, "green"), (1, "orange"), (2, "red")]),
    panel("Input drift", "stat", [(f'max(smogcast_drift_detected{{{J}}})', "drift")], 20, 1, 4, 4,
          thresholds=[(None, "green"), (1, "red")], options={"colorMode": "background"},
          mappings=[{"type": "value", "options": {"0": {"text": "none"}, "1": {"text": "DRIFT"}}}]),
    panel("Request rate by endpoint (req/s)", "timeseries",
          [(f'sum by (handler) (rate(http_requests_total{{{J}}}[1m]))', "{{handler}}")], 0, 5, 12, 8,
          unit="reqps"),
    panel("Latency /predict (p50 / p95 / p99)", "timeseries",
          [(f'histogram_quantile({q}, sum by (le) (rate(http_request_duration_seconds_bucket'
            f'{{{J},handler=~"/predict.*"}}[1m])))', f"p{int(q * 100)}") for q in (0.5, 0.95, 0.99)],
          12, 5, 12, 8, unit="s"),
    panel("Responses by status", "timeseries",
          [(f'sum by (status) (rate(http_requests_total{{{J}}}[1m]))', "{{status}}")], 0, 13, 12, 8,
          unit="reqps"),
    panel("Model inference time (p95) & failures", "timeseries",
          [(f'histogram_quantile(0.95, sum by (le) (rate(smogcast_inference_seconds_bucket{{{J}}}[5m])))',
            "inference p95 (s)"),
           (f'sum by (reason) (increase(smogcast_prediction_failures_total{{{J}}}[5m]))', "failures: {{reason}}")],
          12, 13, 12, 8),
    {"id": next(_id), "type": "row", "title": "Model health & drift", "gridPos": {"x": 0, "y": 21, "w": 24, "h": 1}},
    panel("Latest forecast AQI (1h / 24h / 48h ahead)", "timeseries",
          [(f'max by (horizon_h) (smogcast_forecast_aqi{{{J}}})', "+{{horizon_h}}h")], 0, 22, 12, 8,
          thresholds=[(None, "green"), (100, "yellow"), (150, "orange"), (200, "red"), (300, "purple")]),
    panel("Input drift — PSI per channel (vs same month in training data)", "bargauge",
          [(f'max by (channel) (smogcast_input_drift_psi{{{J}}})', "{{channel}}")], 12, 22, 12, 8,
          thresholds=[(None, "green"), (0.1, "orange"), (0.25, "red")],
          options={"orientation": "horizontal", "displayMode": "gradient",
                   "reduceOptions": {"calcs": ["lastNotNull"]}}),
    panel("Predicted AQI distribution (forecast values, 15m)", "bargauge",
          [(f'sum by (le) (increase(smogcast_prediction_aqi_bucket{{{J}}}[15m]))', "≤ {{le}}")], 0, 30, 24, 7,
          options={"orientation": "vertical", "displayMode": "basic", "reduceOptions": {"calcs": ["lastNotNull"]}},
          ),
]
panels[-1]["targets"][0]["format"] = "heatmap"

dashboard = {
    "uid": "smogcast", "title": "SmogCast — Service & Model Health", "tags": ["smogcast", "mlops"],
    "timezone": "browser", "schemaVersion": 39, "version": 1, "refresh": "10s",
    "time": {"from": "now-30m", "to": "now"},
    "templating": {"list": [{
        "name": "job", "label": "Deployment", "type": "query", "datasource": DS,
        "query": {"query": "label_values(up, job)", "refId": "job"}, "definition": "label_values(up, job)",
        "includeAll": True, "multi": True, "current": {"text": "All", "value": "$__all"}, "refresh": 2}]},
    "panels": panels,
}
out = Path(__file__).resolve().parents[1] / "monitoring/grafana/dashboards/smogcast.json"
out.write_text(json.dumps(dashboard, indent=2) + "\n", encoding="utf-8", newline="\n")
print("wrote", out)
