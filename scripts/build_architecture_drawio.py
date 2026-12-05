"""Generate docs/architecture.drawio (draw.io / diagrams.net mxGraph XML) for the SmogCast architecture.

    python scripts/build_architecture_drawio.py   # then open the file in app.diagrams.net and export PNG
"""
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "docs" / "architecture.drawio"
cells: list[str] = []
_id = iter(range(2, 10_000))

LANES = {  # name: (y, height, fill, stroke)
    "1 · Data & training pipeline (DVC + MLflow on DagsHub)": (20, 230, "#dae8fc", "#6c8ebf"),
    "2 · CI/CD (GitHub Actions)": (270, 170, "#d5e8d4", "#82b366"),
    "3 · Serving (Render free tier · same images in docker-compose locally)": (460, 200, "#fff2cc", "#d6b656"),
    "4 · Monitoring, drift & retraining": (680, 200, "#f8cecc", "#b85450"),
}
W = 1640


def _v(label: str) -> str:
    """HTML label: newlines become <br> (raw newlines in XML attributes collapse to spaces)."""
    return escape(label.replace(chr(10), "<br>"))


def lane(title, y, h, fill, stroke):
    cells.append(f'<mxCell id="{next(_id)}" value="{escape(title)}" style="swimlane;horizontal=0;startSize=34;'
                 f'fillColor={fill};strokeColor={stroke};fontStyle=1;fontSize=13;rounded=1;arcSize=3;'
                 f'swimlaneFillColor=#ffffff;" vertex="1" parent="1"><mxGeometry x="20" y="{y}" width="{W}" '
                 f'height="{h}" as="geometry"/></mxCell>')


def box(label, x, y, w=150, h=60, fill="#ffffff", stroke="#666666", shape="rounded=1;", bold=False):
    i = next(_id)
    cells.append(f'<mxCell id="{i}" value="{_v(label)}" style="{shape}whiteSpace=wrap;html=1;fillColor={fill};'
                 f'strokeColor={stroke};fontSize=11;{"fontStyle=1;" if bold else ""}" vertex="1" parent="1">'
                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    return i


def edge(a, b, label="", dashed=False, color="#333333", exit_=None, entry=None, pts=()):
    style = f"edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;fontSize=10;strokeColor={color};endArrow=block;"
    style += "dashed=1;" if dashed else ""
    if exit_:
        style += f"exitX={exit_[0]};exitY={exit_[1]};exitDx=0;exitDy=0;"
    if entry:
        style += f"entryX={entry[0]};entryY={entry[1]};entryDx=0;entryDy=0;"
    geo = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in pts)
    geo = f'<Array as="points">{geo}</Array>' if pts else ""
    cells.append(f'<mxCell id="{next(_id)}" value="{_v(label)}" style="{style}labelBackgroundColor=#ffffff;" '
                 f'edge="1" parent="1" source="{a}" target="{b}"><mxGeometry relative="1" as="geometry">{geo}'
                 f'</mxGeometry></mxCell>')


for t, (y, h, f, s) in LANES.items():
    lane(t, y, h, f, s)

DB = "shape=cylinder3;boundedLbl=1;backgroundOutline=1;size=8;"
CLOUD = "ellipse;shape=cloud;"
BLUE, GREEN, YEL, RED, PURPLE = "#dae8fc", "#d5e8d4", "#fff2cc", "#f8cecc", "#e1d5e7"

# ---- lane 1: data & training --------------------------------------------------------------------------
src = box("OpenAQ v3 + Open-Meteo\n(PM2.5, weather archive)", 75, 70, 160, 70, "#f5f5f5", "#666666", CLOUD)
ing = box("ingest_aqi / ingest_weather", 270, 45, 140, 45, BLUE, "#6c8ebf")
val = box("validate\n(schema, ranges, gaps)", 270, 110, 140, 45, BLUE, "#6c8ebf")
fea = box("featurize + split\n(PM2.5→AQI, wind u/v,\n168 h windows)", 440, 70, 150, 70, BLUE, "#6c8ebf")
trn = box("train: Ridge · XGBoost/LightGBM · LSTM\n<b>PatchTST transformer (main)</b>", 620, 55, 210, 60, BLUE,
          "#6c8ebf")
evl = box("evaluate\n(MAE/RMSE/sMAPE @ 1–48 h\nvs persistence)", 620, 140, 210, 55, BLUE, "#6c8ebf")
ref = box("reference_stats\n(month-matched PSI bins)", 860, 140, 150, 55, BLUE, "#6c8ebf")
dag = box("DagsHub storage\n(DVC remote: data, models)", 1060, 50, 170, 70, PURPLE, "#9673a6", DB)
mlf = box("MLflow tracking + registry\nsmogcast-patchtst (Staging)", 1280, 50, 190, 70, PURPLE, "#9673a6", DB)
repo = box("dvc.yaml · params.yaml\ndvc.lock (Git)", 1060, 150, 170, 55, "#f5f5f5", "#666666")
edge(src, ing)
edge(ing, val, exit_=(0.5, 1), entry=(0.5, 0))
edge(val, fea)
edge(fea, trn)
edge(trn, evl, exit_=(0.5, 1), entry=(0.5, 0))
edge(evl, ref)
edge(trn, dag, "dvc push", dashed=True, exit_=(1, 0.3), entry=(0, 0.3))
edge(trn, mlf, "params, metrics,\nmodel version", dashed=True, exit_=(1, 0.1), entry=(0, 0.5),
     pts=[(1045, 61), (1045, 20 + 12), (1260, 32), (1260, 85)])

# ---- lane 2: CI/CD ------------------------------------------------------------------------------------
gh = box("GitHub repo\npush / PR to main", 75, 320, 150, 60, "#f5f5f5", "#666666")
lint = box("lint\n(ruff)", 270, 320, 100, 60, GREEN, "#82b366")
test = box("test\n(pytest: API, features,\ndrift)", 400, 320, 140, 60, GREEN, "#82b366")
bld = box("build-push\ndvc pull model → docker build\n→ smoke-test /health, /predict", 570, 315, 210, 70,
          GREEN, "#82b366")
ghcr = box("GHCR\nsmogcast-api / smogcast-ui\n:sha-&lt;commit&gt;, :latest", 820, 315, 180, 70, PURPLE,
           "#9673a6", DB)
dep = box("deploy\nRender deploy hook\n(imgURL = tested tag)\n→ wait for /health version", 1040, 312, 190, 76,
          GREEN, "#82b366")
edge(gh, lint)
edge(lint, test)
edge(test, bld)
edge(bld, ghcr, "docker push")
edge(ghcr, dep)
edge(dag, bld, "dvc pull\nmodels/patchtst", dashed=True, exit_=(0.5, 1), entry=(0.75, 0),
     pts=[(1145, 260), (727, 260)])

# ---- lane 3: serving ----------------------------------------------------------------------------------
user = box("User / browser", 75, 530, 130, 60, "#f5f5f5", "#666666", "shape=mxgraph.basic.rect;rounded=1;")
ui = box("<b>Streamlit UI</b> (Render)\nlive forecast · CSV upload ·\nsample window · AQI bands", 260, 515, 200, 90,
         YEL, "#d6b656")
api = box("<b>FastAPI + PatchTST</b> (Render)\nPOST /predict · GET /predict/live\n/health · /drift · /metrics\n"
          "pydantic validation · JSONL logs", 560, 505, 240, 110, YEL, "#d6b656")
om = box("Open-Meteo live\n(forecast + air-quality,\npast_days=9)", 900, 515, 170, 85, "#f5f5f5", "#666666",
         CLOUD)
cmp_ = box("docker-compose (local)\napi · ui · prometheus · grafana", 1160, 520, 220, 70, "#f5f5f5", "#666666",
           "rounded=1;dashed=1;")
edge(user, ui)
edge(ui, api, "REST (JSON)")
edge(api, om, "last 168 h", dashed=True)
edge(dep, api, "Render pulls image", exit_=(0.5, 1), entry=(0.75, 0), pts=[(1135, 450), (740, 450)])

# ---- lane 4: monitoring, drift, retraining -----------------------------------------------------------
prom = box("Prometheus\nscrapes /metrics every 5 s\nalert rules: ApiDown, error rate,\np95 latency, drift",
           440, 720, 210, 80, RED, "#b85450")
graf = box("Grafana dashboard\nrequests · latency · errors ·\nforecast AQI · PSI per channel", 75, 725, 210, 70,
           RED, "#b85450")
evi = box("Evidently DataDriftPreset\n(weekly drift-retrain.yml)\ncurrent vs same-month training", 720, 720, 220,
          80, RED, "#b85450")
rt = box("retrain job\nroll_params → dvc repro →\ndvc push → commit dvc.lock\n→ re-run CI/CD", 1010, 715, 210, 90,
         RED, "#b85450")
edge(api, prom, "/metrics (latency, errors,\nPSI, forecast AQI)", exit_=(0.25, 1), entry=(0.75, 0))
edge(prom, graf)
edge(evi, rt, "drift share ≥ 0.5\n→ repository_dispatch")
edge(rt, repo, "new data window,\nnew model version", dashed=True, color="#b85450", exit_=(1, 0.5), entry=(1, 0.5),
     pts=[(1610, 760), (1610, 177)])
edge(rt, gh, "workflow_dispatch ci.yml", dashed=True, color="#b85450", exit_=(0.5, 1), entry=(0, 0.5),
     pts=[(1115, 860), (40, 860), (40, 350)])

legend = box("Solid = request / pipeline step · dashed = artifact or trigger.\nSame Docker images run "
             "locally (docker compose up) and on Render.", 1290, 690, 330, 50, "#ffffff", "#999999",
             "rounded=1;dashed=1;align=left;spacingLeft=6;")

xml = ('<mxfile host="app.diagrams.net"><diagram name="SmogCast architecture" id="smogcast">'
       '<mxGraphModel dx="1640" dy="900" grid="1" gridSize="10" guides="1" page="1" pageScale="1" '
       'pageWidth="1700" pageHeight="900" math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
       + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>\n")
OUT.write_text(xml, encoding="utf-8", newline="\n")
print(f"wrote {OUT} ({len(cells)} cells)")
