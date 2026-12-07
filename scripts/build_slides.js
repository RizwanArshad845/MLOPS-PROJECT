// Build the 5-slide evaluation deck: node scripts/build_slides.js  → docs/SmogCast_Phase2_Slides.pptx
// Needs pptxgenjs (npm install pptxgenjs). Uses docs/architecture.png and docs/screenshots/*.
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..");
const img = (p) => path.join(ROOT, "docs", p);
const OUT = path.join(ROOT, "docs", "SmogCast_Phase2_Slides.pptx");

// Palette: smog charcoal dominates, AQI orange accent, AQI category colours as the motif.
const DARK = "1C2530", INK = "1F2933", MUTED = "5B6770", LIGHT = "F3F5F7", WHITE = "FFFFFF", ORANGE = "F28C28";
const AQI = ["00A65A", "E5C100", "F28C28", "E0443A", "8E3F97", "7E0023"]; // good .. hazardous
const HEAD = "Cambria", BODY = "Calibri";

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.title = "SmogCast - Phase 2";
pres.author = "Rizwan Arshad, Rameel Naveed";

function title(slide, text, sub) {
  slide.addText(text, { x: 0.5, y: 0.3, w: 9, h: 0.6, fontFace: HEAD, fontSize: 30, bold: true, color: INK, margin: 0, isTextBox: true });
  if (sub) slide.addText(sub, { x: 0.5, y: 0.88, w: 9, h: 0.35, fontFace: BODY, fontSize: 14, color: MUTED, margin: 0, isTextBox: true });
}
function dot(slide, x, y, d, color, label) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color }, line: { color, width: 0 } });
  if (label) slide.addText(label, { x, y, w: d, h: d, align: "center", valign: "middle", fontFace: BODY, fontSize: 13, bold: true, color: WHITE, margin: 0, isTextBox: true });
}

// 1. Title
{
  const s = pres.addSlide();
  s.background = { color: DARK };
  AQI.forEach((c, i) => dot(s, 0.6 + i * 0.32, 0.75, 0.22, c));
  s.addText("SmogCast", { x: 0.55, y: 1.15, w: 6, h: 0.9, fontFace: HEAD, fontSize: 50, bold: true, color: WHITE, margin: 0, isTextBox: true });
  s.addText("48-hour air-quality (AQI) forecasting for Lahore with a PatchTST transformer, served and monitored end to end",
    { x: 0.55, y: 2.05, w: 5.4, h: 0.9, fontFace: BODY, fontSize: 16, color: "C9D1D9", margin: 0, isTextBox: true });
  s.addText([
    { text: "MLOps Project - Phase 2", options: { bold: true, color: ORANGE, breakLine: true } },
    { text: "Rizwan Arshad   23L-0681", options: { breakLine: true } },
    { text: "Rameel Naveed   23L-0683" },
  ], { x: 0.55, y: 3.3, w: 5, h: 1.1, fontFace: BODY, fontSize: 16, color: WHITE, margin: 0, paraSpaceAfter: 4, isTextBox: true });
  s.addText("github.com/RizwanArshad845/MLOPS-PROJECT  |  smogcast-ui-latest.onrender.com",
    { x: 0.55, y: 4.85, w: 6, h: 0.3, fontFace: BODY, fontSize: 11, color: "8A96A3", margin: 0, isTextBox: true });
  s.addImage({ path: img("screenshots/ui_live_forecast_render.jpg"), x: 6.25, y: 0.75, w: 3.25, h: 3.25 * 1010 / 1236,
    shadow: { type: "outer", color: "000000", opacity: 0.4, blur: 8, offset: 3, angle: 90 } });
  s.addText("Live forecast on the deployed Streamlit UI", { x: 6.25, y: 3.55, w: 3.25, h: 0.3, fontFace: BODY, fontSize: 10, italic: true, color: "8A96A3", margin: 0, isTextBox: true });
}

// 2. Features
{
  const s = pres.addSlide();
  s.background = { color: WHITE };
  title(s, "Features", "From raw data to a monitored, self-retraining forecasting service");
  const items = [
    ["48 h AQI forecast", "PatchTST reads the last 168 h (7 days) of AQI + weather and predicts the next 48 hourly values"],
    ["REST API", "FastAPI: /predict (uploaded window), /predict/live, /health, /drift, /metrics, Swagger docs"],
    ["Web UI", "Streamlit app: live forecast or CSV upload, AQI-category colour bands, API health"],
    ["Automated CI/CD", "Every push: lint, tests, Docker build to GHCR, deploy to Render, health-checked"],
    ["Monitoring & alerts", "Prometheus + Grafana dashboards for latency, errors, predictions; 5 alert rules"],
    ["Drift → retrain", "PSI drift per input + Evidently report; drift triggers DVC retrain and redeploy"],
  ];
  items.forEach(([h, b], i) => {
    const col = i % 3, row = Math.floor(i / 3);
    const x = 0.5 + col * 3.05, y = 1.45 + row * 1.95;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 2.85, h: 1.75, rectRadius: 0.08, fill: { color: LIGHT }, line: { color: LIGHT } });
    dot(s, x + 0.2, y + 0.2, 0.42, AQI[i], String(i + 1));
    s.addText(h, { x: x + 0.75, y: y + 0.2, w: 2.0, h: 0.42, valign: "middle", fontFace: BODY, fontSize: 15, bold: true, color: INK, margin: 0, isTextBox: true });
    s.addText(b, { x: x + 0.2, y: y + 0.75, w: 2.5, h: 0.9, valign: "top", fontFace: BODY, fontSize: 12, color: MUTED, margin: 0, isTextBox: true });
  });
}

// 3. Tech stack
{
  const s = pres.addSlide();
  s.background = { color: WHITE };
  title(s, "Tech stack", "Free and open-source tools only");
  const groups = [
    ["Data & model", AQI[0], ["Python 3.11, pandas", "Open-Meteo / OpenAQ", "PyTorch + HF Transformers (PatchTST)", "scikit-learn (Ridge baseline)"]],
    ["Experiment tracking", AQI[1], ["DVC pipeline", "DagsHub (data remote)", "MLflow model registry"]],
    ["Serving", AQI[2], ["FastAPI + Pydantic", "Uvicorn", "Streamlit + Plotly"]],
    ["Delivery", AQI[3], ["Docker, docker compose", "GitHub Actions", "GHCR registry", "Render (cloud)"]],
    ["Monitoring", AQI[4], ["Prometheus", "Grafana", "Evidently (drift)"]],
  ];
  const w = 1.7, gap = 0.125;
  groups.forEach(([h, c, list], i) => {
    const x = 0.5 + i * (w + gap), y = 1.5;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 3.6, rectRadius: 0.08, fill: { color: LIGHT }, line: { color: LIGHT } });
    dot(s, x + 0.15, y + 0.18, 0.3, c);
    s.addText(h, { x: x + 0.15, y: y + 0.58, w: w - 0.3, h: 0.6, valign: "top", fontFace: BODY, fontSize: 14, bold: true, color: INK, margin: 0, isTextBox: true });
    s.addText(list.map((t, j) => ({ text: t, options: { bullet: true, breakLine: j < list.length - 1 } })),
      { x: x + 0.1, y: y + 1.2, w: w - 0.2, h: 2.3, valign: "top", fontFace: BODY, fontSize: 12, color: MUTED, margin: 0, paraSpaceAfter: 6, isTextBox: true });
  });
}

// 4. Architecture
{
  const s = pres.addSlide();
  s.background = { color: WHITE };
  title(s, "Architecture", "Four lanes: data & training, CI/CD, serving, monitoring & retraining");
  const h = 4.1, w = h * 3300 / 1724;
  s.addImage({ path: img("architecture.png"), x: (10 - w) / 2, y: 1.35, w, h });
}

// 5. High-level flow
{
  const s = pres.addSlide();
  s.background = { color: DARK };
  s.addText("How it works", { x: 0.5, y: 0.3, w: 9, h: 0.6, fontFace: HEAD, fontSize: 30, bold: true, color: WHITE, margin: 0, isTextBox: true });
  s.addText("One loop: data → model → image → cloud → monitoring → retrain", { x: 0.5, y: 0.88, w: 9, h: 0.35, fontFace: BODY, fontSize: 14, color: "C9D1D9", margin: 0, isTextBox: true });
  const steps = [
    ["Train", "dvc repro: ingest → clean → features → train PatchTST → evaluate; model logged to MLflow, data on DagsHub"],
    ["Build", "git push starts GitHub Actions: ruff, pytest, then Docker images for API + UI pushed to GHCR"],
    ["Deploy", "Render pulls the new image tag; CI waits until /health reports the new version"],
    ["Monitor", "Prometheus scrapes /metrics from local and cloud APIs; Grafana dashboards and alerts"],
    ["Retrain", "Weekly drift check; if ≥ 50% of inputs drift, retrain runs and the loop starts again"],
  ];
  const w = 1.7, gap = 0.125;
  steps.forEach(([h, b], i) => {
    const x = 0.5 + i * (w + gap), y = 1.6;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 2.7, rectRadius: 0.08, fill: { color: "2A3542" }, line: { color: "2A3542" } });
    dot(s, x + 0.15, y + 0.2, 0.45, AQI[i], String(i + 1));
    s.addText(h, { x: x + 0.7, y: y + 0.2, w: w - 0.8, h: 0.45, valign: "middle", fontFace: BODY, fontSize: 16, bold: true, color: WHITE, margin: 0, isTextBox: true });
    s.addText(b, { x: x + 0.15, y: y + 0.85, w: w - 0.3, h: 1.7, valign: "top", fontFace: BODY, fontSize: 12, color: "C9D1D9", margin: 0, isTextBox: true });
    if (i < steps.length - 1) s.addText(">", { x: x + w - 0.02, y: y + 1.15, w: gap + 0.04, h: 0.4, align: "center", fontFace: BODY, fontSize: 14, bold: true, color: ORANGE, margin: 0, isTextBox: true });
  });
}

pres.writeFile({ fileName: OUT }).then((f) => console.log("wrote", f));
