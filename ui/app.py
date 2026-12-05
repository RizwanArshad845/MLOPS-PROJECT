"""SmogCast dashboard: live 48-hour AQI forecast for Lahore from the SmogCast API.

    API_URL=http://localhost:8000 streamlit run ui/app.py
"""
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
SAMPLE = Path(__file__).with_name("sample_window.csv")  # 168 h of real Lahore data, 2-8 Dec 2024
CHANNELS = ["aqi", "temperature_2m", "relative_humidity_2m", "wind_speed_10m", "surface_pressure",
            "precipitation", "wind_u", "wind_v"]
BANDS = [(0, 50, "Good", "#00e400"), (50, 100, "Moderate", "#ffff00"), (100, 150, "USG", "#ff7e00"),
         (150, 200, "Unhealthy", "#ff0000"), (200, 300, "Very Unhealthy", "#8f3f97"),
         (300, 500, "Hazardous", "#7e0023")]

st.set_page_config(page_title="SmogCast – Lahore AQI", page_icon="🌫️", layout="wide")
st.title("  SmogCast — Lahore 48-hour AQI forecast")
st.caption("PatchTST transformer · trained with DVC + MLflow on DagsHub · served by FastAPI")


@st.cache_data(ttl=30)
def _health_ok():
    r = requests.get(f"{API_URL}/health", timeout=60)
    r.raise_for_status()
    return r.json()  # raises on Render's HTML "waking up" page -> not cached


def health():
    try:
        return 200, _health_ok()
    except requests.HTTPError as e:
        return e.response.status_code, {"error": e.response.text[:200]}
    except (requests.RequestException, ValueError):
        return None, {"error": "API is starting up (free cloud instances sleep when idle) - refresh in about a minute"}


def chart(res: dict) -> go.Figure:
    fig = go.Figure()
    for lo, hi, name, color in BANDS:
        fig.add_hrect(y0=lo, y1=hi, fillcolor=color, opacity=0.12, line_width=0,
                      annotation_text=name, annotation_position="right")
    fc = pd.DataFrame(res["forecast"])
    x = pd.to_datetime(fc["timestamp"]) if fc["timestamp"].notna().all() else fc["horizon_h"]
    if res.get("history"):
        h = pd.DataFrame(res["history"])
        fig.add_trace(go.Scatter(x=pd.to_datetime(h["timestamp"]), y=h["aqi"], name="Observed (last 48h)",
                                 line=dict(color="#444", width=2)))
    fig.add_trace(go.Scatter(x=x, y=fc["aqi"], name="PatchTST forecast", line=dict(color="#d62728", width=3)))
    ymax = max(300, float(fc["aqi"].max()) + 30)
    fig.update_layout(height=460, yaxis=dict(title="US EPA AQI", range=[0, ymax]),
                      xaxis_title="time (UTC)" if res.get("issued_at") else "hours ahead",
                      legend=dict(orientation="h", y=1.08), margin=dict(l=10, r=10, t=30, b=10))
    return fig


def show(res: dict) -> None:
    c1, c2, c3, c4 = st.columns(4)
    fc = res["forecast"]
    c1.metric("AQI in 24h", f"{res['aqi_24h']:.0f}", fc[23]["category_label"], delta_color="off")
    c2.metric("AQI in 48h", f"{res['aqi_48h']:.0f}", fc[47]["category_label"], delta_color="off")
    c3.metric("Peak (48h)", f"{max(p['aqi'] for p in fc):.0f}")
    c4.metric("Input drift", "⚠️ detected" if res["drift_detected"] else "✅ none")
    st.plotly_chart(chart(res), width="stretch")
    with st.expander("Drift (PSI per input channel vs. training data for the same month)"):
        st.bar_chart(pd.Series(res["drift_psi"], name="PSI"))
    with st.expander("Raw forecast"):
        st.dataframe(pd.DataFrame(fc), width="stretch", hide_index=True)
    src = {"open-meteo": "Open-Meteo (live)", "hourly-snapshot": "hourly GitHub Actions snapshot of Open-Meteo"}
    data = f" · input data: {src.get(res['data_source'], res['data_source'])}" if res.get("data_source") else ""
    st.caption(f"model: {res['model_source']} v{res['model_version']} · issued at {res.get('issued_at') or 'n/a'}"
               f"{data}")


with st.sidebar:
    st.subheader("Service")
    code, h = health()
    if code == 200:
        st.success(f"API healthy · model {h['model_source']} v{h['model_version']}")
    else:
        st.warning(h["error"] if code is None else f"API unavailable ({code}): {h['error']}")
    st.code(API_URL, language=None)
    st.markdown(f"[Swagger docs]({API_URL}/docs) · [metrics]({API_URL}/metrics) · [drift]({API_URL}/drift)")

live_tab, manual_tab = st.tabs(["Live forecast", "Upload a 168-hour window"])

with live_tab:
    st.write("Fetches the latest 7 days of PM2.5 and weather for Lahore from Open-Meteo and forecasts the "
             "next 48 hours.")
    if st.button("Run live forecast", type="primary"):
        with st.spinner("Fetching live data and forecasting…"):
            try:
                r = requests.get(f"{API_URL}/predict/live", timeout=120)
                if r.ok:
                    st.session_state["live"] = r.json()
                else:
                    detail = r.json().get("detail", r.text) if "json" in r.headers.get("content-type", "") else r.text
                    st.error(f"Live forecast failed ({r.status_code}): {detail}")
                    if "429" in str(detail):
                        st.info("Open-Meteo's free API limits requests per IP, and shared cloud IPs often hit "
                                "the daily quota. Use the sample window in the next tab, or try again later.")
            except requests.RequestException as e:
                st.error(f"Forecast failed: {e}")
    if "live" in st.session_state:
        show(st.session_state["live"])

with manual_tab:
    st.write(f"CSV with at least 168 hourly rows (oldest first) and columns: `{', '.join(CHANNELS)}`.")
    up = st.file_uploader("CSV file", type="csv")
    use_sample = SAMPLE.exists() and st.checkbox("Use the bundled sample window (Lahore, 2-8 Dec 2024)",
                                                  value=up is None)
    if up is not None or use_sample:
        df = pd.read_csv(up if up is not None else SAMPLE)
        missing = [c for c in CHANNELS if c not in df]
        if missing:
            st.error(f"missing columns: {missing}")
        elif st.button("Forecast from file"):
            r = requests.post(f"{API_URL}/predict", json={"history": df[CHANNELS].to_dict("records")}, timeout=120)
            if r.ok:
                show(r.json())
            else:
                st.error(f"{r.status_code}: {r.text[:500]}")
