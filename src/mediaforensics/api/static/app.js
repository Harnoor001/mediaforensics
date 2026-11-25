"use strict";

const $ = (id) => document.getElementById(id);
const els = {
  status: $("model-status"),
  dropzone: $("dropzone"),
  input: $("file-input"),
  preview: $("preview"),
  previewImg: $("preview-img"),
  heatmapImg: $("heatmap-img"),
  editmapImg: $("editmap-img"),
  viewOriginal: $("view-original"),
  viewHeatmap: $("view-heatmap"),
  viewEditmap: $("view-editmap"),
  heatmapNote: $("heatmap-note"),
  editmapNote: $("editmap-note"),
  fileFacts: $("file-facts"),
  reset: $("reset"),
  explain: $("explain"),
  empty: $("empty"),
  loading: $("loading"),
  error: $("error"),
  result: $("result"),
  verdict: $("verdict"),
  verdictLabel: $("verdict-label"),
  verdictScore: $("verdict-score"),
  verdictCaption: $("verdict-caption"),
  summary: $("summary"),
  meters: $("meters"),
  meterLegend: $("meter-legend"),
  evidence: $("evidence"),
  metadata: $("metadata"),
  rawJson: $("raw-json"),
  reportLink: $("report-link"),
  timing: $("timing"),
};

let maxBytes = 25 * 1024 * 1024;
let previewUrl = null;
const ICONS = { ai: "!", authentic: "✓", neutral: "i" };
const SOURCE_LABEL = { model: "Detector", c2pa: "C2PA", xmp: "XMP / IPTC", exif: "EXIF", png: "PNG chunk", jpeg: "JPEG", file: "File" };

const pct = (v) => `${(v * 100).toFixed(v >= 0.995 || v <= 0.005 ? 1 : 0)}%`;

function show(el, visible) {
  el.hidden = !visible;
}

function setStatus(kind, text) {
  els.status.className = `status-pill ${kind}`;
  els.status.querySelector(".text").textContent = text;
}

async function loadStatus() {
  try {
    const health = await (await fetch("/api/health")).json();
    if (health.max_upload_mb) {
      maxBytes = health.max_upload_mb * 1024 * 1024;
      $("max-mb").textContent = String(health.max_upload_mb);
    }
    if (health.status !== "ok") {
      setStatus("warn", "Model loading…");
      setTimeout(loadStatus, 2000);
      return;
    }
    if (!health.model_loaded) {
      setStatus("warn", "File forensics only (detector not loaded)");
      return;
    }
    const model = await (await fetch("/api/v1/model")).json();
    const backbone = (model.backbone || "").split("/").pop();
    const detectors = model.edit_detector ? "Content + pixel detectors ready" : "Content detector ready";
    setStatus("ok", detectors);
    els.status.title = `Backbone: ${backbone}`;
  } catch (err) {
    setStatus("err", "API unreachable");
  }
}

const VIEWS = [
  ["original", "viewOriginal", "previewImg", null],
  ["heatmap", "viewHeatmap", "heatmapImg", "heatmapNote"],
  ["editmap", "viewEditmap", "editmapImg", "editmapNote"],
];

function setView(mode) {
  for (const [name, button, img, note] of VIEWS) {
    const on = name === mode;
    show(els[img], on);
    if (note) show(els[note], on);
    els[button].classList.toggle("active", on);
    els[button].setAttribute("aria-pressed", String(on));
  }
}

function meter(title, subtitle, m) {
  const block = document.createElement("div");
  block.className = "meter-block";
  const head = document.createElement("div");
  head.className = "meter-head";
  const name = document.createElement("span");
  name.textContent = title;
  const value = document.createElement("strong");
  value.textContent = pct(m.probability_ai);
  head.append(name, value);
  const sub = document.createElement("div");
  sub.className = "meter-sub";
  sub.textContent = subtitle;
  const bar = document.createElement("div");
  bar.className = "meter";
  bar.setAttribute("role", "img");
  bar.setAttribute("aria-label", `${title}: ${pct(m.probability_ai)}; likely AI above ${pct(m.band_high)}, no indication below ${pct(m.band_low)}`);
  for (const [cls, size] of [["zone-real", m.band_low], ["zone-mid", m.band_high - m.band_low], ["zone-ai", 1 - m.band_high]]) {
    const zone = document.createElement("div");
    zone.className = `zone ${cls}`;
    zone.style.flex = String(Math.max(size, 0.001));
    bar.append(zone);
  }
  const marker = document.createElement("div");
  marker.className = "marker";
  marker.style.left = `${(m.probability_ai * 100).toFixed(2)}%`;
  bar.append(marker);
  block.append(head, sub, bar);
  return block;
}

function fillFacts(dl, rows) {
  dl.replaceChildren();
  for (const [k, v] of rows) {
    if (v === undefined || v === null || v === "") continue;
    const dt = document.createElement("dt");
    dt.textContent = k;
    const dd = document.createElement("dd");
    dd.textContent = v;
    dl.append(dt, dd);
  }
}

function resetUi() {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  els.input.value = "";
  show(els.dropzone, true);
  show(els.preview, false);
  show(els.result, false);
  show(els.error, false);
  show(els.loading, false);
  show(els.empty, true);
  els.heatmapImg.removeAttribute("src");
  els.editmapImg.removeAttribute("src");
  els.viewHeatmap.disabled = true;
  els.viewEditmap.disabled = true;
  setView("original");
}

function showError(message) {
  show(els.loading, false);
  show(els.result, false);
  els.error.textContent = message;
  show(els.error, true);
}

async function analyze(file) {
  if (!file) return;
  if (!file.type.startsWith("image/") && file.type !== "") {
    showError(`"${file.name}" is not an image.`);
    return;
  }
  if (file.size > maxBytes) {
    showError(`"${file.name}" is ${(file.size / 1e6).toFixed(1)} MB; the limit is ${(maxBytes / 1e6).toFixed(0)} MB.`);
    return;
  }
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  els.previewImg.src = previewUrl;
  els.heatmapImg.removeAttribute("src");
  els.editmapImg.removeAttribute("src");
  els.viewHeatmap.disabled = true;
  els.viewEditmap.disabled = true;
  setView("original");
  show(els.dropzone, false);
  show(els.preview, true);
  fillFacts(els.fileFacts, [["Name", file.name], ["Size", `${(file.size / 1024).toFixed(0)} KB`]]);
  show(els.empty, false);
  show(els.error, false);
  show(els.result, false);
  show(els.loading, true);

  const body = new FormData();
  body.append("file", file);
  try {
    const res = await fetch(`/api/v1/analyze?explain=${els.explain.checked}`, { method: "POST", body });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const detail = typeof data.detail === "string" ? data.detail : `Request failed (${res.status}).`;
      showError(detail);
      return;
    }
    render(data);
  } catch (err) {
    showError("Could not reach the server. Is it still running?");
  }
}

function render(r) {
  show(els.loading, false);
  els.verdict.dataset.verdict = r.verdict;
  els.verdictLabel.textContent = r.verdict_label;
  els.verdictScore.textContent = pct(r.score);
  const declared = r.verdict === "ai_generated" || r.verdict === "ai_edited";
  els.verdictCaption.textContent = declared
    ? "set by the file's own declaration of AI use"
    : "highest of the two detector scores";
  els.summary.textContent = r.summary;

  els.meters.replaceChildren();
  if (r.model) {
    els.meters.append(meter("Content detector", "Whole image: does the scene look invented by a generator?", r.model));
  }
  if (r.edit_model) {
    els.meters.append(meter("Pixel-level edit detector", `${r.edit_model.crops} full-resolution patches: were the pixels re-rendered by AI?`, r.edit_model));
  }
  show(els.meterLegend, Boolean(r.model || r.edit_model));

  els.evidence.replaceChildren();
  for (const e of r.evidence) {
    const li = document.createElement("li");
    li.className = "ev";
    li.dataset.direction = e.direction;
    const icon = document.createElement("span");
    icon.className = "ev-icon";
    icon.textContent = ICONS[e.direction] || "i";
    icon.setAttribute("aria-label", e.direction === "ai" ? "Supports AI" : e.direction === "authentic" ? "Supports real" : "Context");
    const body = document.createElement("div");
    const title = document.createElement("div");
    title.className = "ev-title";
    title.textContent = e.title;
    const detail = document.createElement("div");
    detail.className = "ev-detail";
    detail.textContent = e.detail;
    body.append(title, detail);
    const chips = document.createElement("div");
    const src = document.createElement("span");
    src.className = "chip src";
    src.textContent = SOURCE_LABEL[e.source] || e.source;
    const strength = document.createElement("span");
    strength.className = "chip";
    strength.textContent = e.strength;
    chips.append(src, strength);
    li.append(icon, body, chips);
    els.evidence.append(li);
  }

  const f = r.file;
  fillFacts(els.fileFacts, [
    ["Name", f.filename],
    ["Format", `${f.format} · ${f.width} × ${f.height}${f.frames > 1 ? ` · ${f.frames} frames` : ""}`],
    ["Size", `${(f.size_bytes / 1024).toFixed(0)} KB`],
    ["SHA-256", f.sha256],
  ]);

  const meta = r.metadata || {};
  const rows = [];
  for (const [k, v] of Object.entries(meta.exif || {})) rows.push([`EXIF ${k}`, v]);
  for (const [k, v] of Object.entries(meta.xmp || {})) rows.push([`XMP ${k}`, v.join("; ")]);
  if (meta.c2pa && meta.c2pa.present) {
    rows.push(["C2PA generator", meta.c2pa.claim_generator || "-"]);
    rows.push(["C2PA signer", meta.c2pa.issuer || "-"]);
  }
  if (meta.generation_parameters) {
    rows.push(["Generation parameters", Object.entries(meta.generation_parameters).map(([k, v]) => `${k}: ${v}`).join(", ")]);
  }
  if (meta.png_text_keys && meta.png_text_keys.length) rows.push(["PNG text chunks", meta.png_text_keys.join(", ")]);
  if (meta.jpeg_quality) rows.push(["JPEG quality (est.)", String(meta.jpeg_quality)]);
  if (!rows.length) rows.push(["Metadata", "None found"]);
  fillFacts(els.metadata, rows);

  const { heatmap_png: heatmap, edit_heatmap_png: editmap, ...rest } = r;
  els.rawJson.textContent = JSON.stringify(rest, null, 2);

  if (heatmap) {
    els.heatmapImg.src = heatmap;
    els.viewHeatmap.disabled = false;
  }
  if (editmap) {
    els.editmapImg.src = editmap;
    els.viewEditmap.disabled = false;
  }
  els.reportLink.href = `/api/v1/analyses/${encodeURIComponent(r.id)}/report.pdf`;
  const t = r.timings_ms || {};
  els.timing.textContent = `Analysed in ${((t.total || 0) / 1000).toFixed(1)} s`;
  show(els.result, true);
}

els.input.addEventListener("change", () => analyze(els.input.files[0]));
els.dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    els.input.click();
  }
});
["dragenter", "dragover"].forEach((type) =>
  els.dropzone.addEventListener(type, (e) => {
    e.preventDefault();
    els.dropzone.classList.add("drag");
  })
);
["dragleave", "drop"].forEach((type) =>
  els.dropzone.addEventListener(type, (e) => {
    e.preventDefault();
    els.dropzone.classList.remove("drag");
  })
);
els.dropzone.addEventListener("drop", (e) => analyze(e.dataTransfer.files[0]));
document.addEventListener("paste", (e) => {
  const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
  if (item) analyze(item.getAsFile());
});
els.viewOriginal.addEventListener("click", () => setView("original"));
els.viewHeatmap.addEventListener("click", () => setView("heatmap"));
els.viewEditmap.addEventListener("click", () => setView("editmap"));
els.reset.addEventListener("click", resetUi);

$("max-mb").textContent = String(Math.round(maxBytes / 1024 / 1024));
loadStatus();
