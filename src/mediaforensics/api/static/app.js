"use strict";

// One page for every media type: the file goes to /api/v1/analyze, which routes it by content.

const $ = (id) => document.getElementById(id);
const els = {
  status: $("status"),
  intro: $("intro"),
  dropzone: $("dropzone"),
  input: $("file-input"),
  workspace: $("workspace"),
  mediaKind: $("media-kind"),
  media: $("media"),
  viewSwitch: $("view-switch"),
  viewNote: $("view-note"),
  facts: $("facts"),
  reset: $("reset"),
  loading: $("loading"),
  loadingText: $("loading-text"),
  elapsed: $("elapsed"),
  error: $("error"),
  result: $("result"),
  verdict: $("verdict"),
  verdictLabel: $("verdict-label"),
  verdictScore: $("verdict-score"),
  overallScale: $("overall-scale"),
  summary: $("summary"),
  detectors: $("detectors"),
  extra: $("extra"),
  evidence: $("evidence"),
  limitsBox: $("limits-box"),
  limitations: $("limitations"),
  reportLink: $("report-link"),
  jsonLink: $("json-link"),
  timing: $("timing"),
};

const MB = 1024 * 1024;
const limits = { image: 25 * MB, video: 200 * MB, audio: 50 * MB };
const available = { image: true, video: false, audio: false };
const REPORT_BASE = { image: "/api/v1", video: "/api/v1/video", audio: "/api/v1/audio" };
const KIND_LABEL = { image: "Image", video: "Video", audio: "Audio" };
const DIRECTION_LABEL = { ai: "Supports AI", authentic: "Supports real", neutral: "Context" };

let objectUrl = null;
let lastResult = null;
let timer = null;

// ------------------------------------------------------------------ small DOM helpers
function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else node.setAttribute(k, v);
  }
  for (const c of children) if (c !== null && c !== undefined) node.append(c);
  return node;
}
const svgEl = (tag, attrs = {}) => {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
};
const pct = (p) => `${Math.round(p * 100)}%`;
const fmtBytes = (n) => (n >= MB ? `${(n / MB).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`);
const fmtTime = (s) => {
  const m = Math.floor(s / 60);
  const r = s - m * 60;
  return m ? `${m}:${r.toFixed(0).padStart(2, "0")}` : `${s.toFixed(1)} s`;
};
const show = (node, on = true) => { node.hidden = !on; };

function guessKind(file) {
  const t = file.type || "";
  if (t.startsWith("image/")) return "image";
  if (t.startsWith("video/")) return "video";
  if (t.startsWith("audio/")) return "audio";
  const ext = (file.name.split(".").pop() || "").toLowerCase();
  if (["mkv", "avi", "wmv", "mov", "mp4", "webm", "m4v", "mpg", "mpeg", "3gp", "ogv"].includes(ext)) return "video";
  if (["wav", "mp3", "flac", "ogg", "oga", "opus", "m4a", "aac", "aiff", "aif", "amr"].includes(ext)) return "audio";
  return "image";
}

function toneOf(verdict) {
  if (verdict === "inconclusive") return "tone-mid";
  if (verdict === "no_ai_indicators") return "tone-real";
  return "tone-ai";
}

// ------------------------------------------------------------------ service status
async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    const h = await res.json();
    if (h.max_upload_mb) limits.image = h.max_upload_mb * MB;
    for (const m of ["video", "audio"]) {
      const s = (h.media || {})[m];
      if (s) {
        available[m] = true;
        if (Number.isInteger(s.max_upload_mb)) limits[m] = s.max_upload_mb * MB;
      }
    }
    document.querySelectorAll("[data-limit]").forEach((node) => {
      node.textContent = Math.round(limits[node.dataset.limit] / MB);
    });
    const kinds = Object.keys(available).filter((k) => available[k]).map((k) => KIND_LABEL[k].toLowerCase());
    const ready = h.status === "ok";
    els.status.className = `status ${ready ? "ok" : "warn"}`;
    els.status.querySelector(".status-text").textContent = ready
      ? `Ready · ${kinds.join(", ")}`
      : "Loading models";
    if (!ready) setTimeout(loadHealth, 3000);
  } catch {
    els.status.className = "status err";
    els.status.querySelector(".status-text").textContent = "Server unreachable";
  }
}

// ------------------------------------------------------------------ media preview
function renderPreview(file, kind) {
  els.media.replaceChildren();
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = URL.createObjectURL(file);
  if (kind === "image") {
    els.media.append(el("img", { src: objectUrl, alt: "Uploaded image", id: "img-original" }));
  } else if (kind === "video") {
    els.media.append(el("video", { src: objectUrl, controls: "", playsinline: "", preload: "metadata" }));
  } else {
    const art = el("div", { class: "audio-art" });
    const svg = svgEl("svg", { viewBox: "0 0 200 40", preserveAspectRatio: "none", "aria-hidden": "true" });
    for (let i = 0; i < 64; i++) {
      const h = 6 + 28 * Math.abs(Math.sin(i * 0.61) * Math.cos(i * 0.23));
      svg.append(svgEl("rect", { x: i * 3.125 + 0.5, y: 20 - h / 2, width: 2, height: h, rx: 1 }));
    }
    art.append(svg);
    els.media.append(art, el("audio", { src: objectUrl, controls: "", preload: "metadata" }));
  }
  show(els.viewSwitch, false);
  show(els.viewNote, false);
}

function setFacts(pairs) {
  els.facts.replaceChildren();
  for (const [k, v] of pairs) {
    if (v === null || v === undefined || v === "") continue;
    els.facts.append(el("dt", { text: k }), el("dd", { text: String(v) }));
  }
}

// ------------------------------------------------------------------ analysis
async function analyze(file) {
  const kind = guessKind(file);
  show(els.intro, false);
  show(els.workspace, true);
  els.mediaKind.textContent = KIND_LABEL[kind];
  renderPreview(file, kind);
  setFacts([["Name", file.name], ["Size", fmtBytes(file.size)]]);
  show(els.result, false);
  show(els.error, false);

  if (file.size > limits[kind]) {
    return fail(`This ${kind} is ${fmtBytes(file.size)}; the limit is ${Math.round(limits[kind] / MB)} MB.`);
  }
  if (!available[kind]) {
    return fail(`${KIND_LABEL[kind]} analysis is not installed on this server.`);
  }

  show(els.loading, true);
  els.loadingText.textContent = `Analysing ${kind}`;
  show($("loading-note"), kind === "video");
  const t0 = performance.now();
  els.elapsed.textContent = "";
  timer = setInterval(() => { els.elapsed.textContent = `${((performance.now() - t0) / 1000).toFixed(0)} s`; }, 500);

  const form = new FormData();
  form.append("file", file);
  try {
    const res = await fetch("/api/v1/analyze?explain=true", { method: "POST", body: form });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.detail || body.message || `The server returned ${res.status}.`);
    lastResult = body;
    render(body, (performance.now() - t0) / 1000);
  } catch (err) {
    fail(err.message || String(err));
  } finally {
    clearInterval(timer);
    show(els.loading, false);
  }
}

function fail(message) {
  els.error.textContent = message;
  show(els.error, true);
  show(els.loading, false);
}

// ------------------------------------------------------------------ result
function scale(p, low, high) {
  const wrap = el("div");
  const track = el("div", { class: "scale" });
  if (low !== undefined && high !== undefined) {
    const mid = el("div", { class: "band-mid" });
    mid.style.left = pct(low);
    mid.style.width = pct(Math.max(0, high - low));
    const ai = el("div", { class: "band-ai" });
    ai.style.left = pct(high);
    track.append(mid, ai);
  }
  const marker = el("div", { class: "marker" });
  marker.style.left = pct(Math.min(1, Math.max(0, p)));
  track.append(marker);
  wrap.append(track);
  return wrap;
}

function infoOnly(r, code) {
  return r.evidence.some((e) => e.code.includes(code) && e.strength === "info");
}

function detectorRow(name, sub, p, low, high, info = false) {
  const head = el("div", { class: "det-head" },
    el("div", {}, el("span", { class: "det-name", text: name }),
      info ? el("span", { class: "det-info", text: "information only" }) : null,
      sub ? el("span", { class: "det-sub", text: sub }) : null),
    el("span", { class: "det-value", text: pct(p) }));
  return el("div", { class: "det" }, head, scale(p, low, high));
}

function detectorsFor(r) {
  const rows = [];
  const m = r.model;
  if (r.media_type === "image") {
    if (m) rows.push(detectorRow("Content", `Whole image, CLIP ViT-L/14${m.name.includes("commfor") ? " + Community Forensics" : ""}`, m.probability_ai, m.band_low, m.band_high));
    const e = r.edit_model;
    if (e) rows.push(detectorRow("Pixel-level edits", `${e.crops} full-resolution patches`, e.probability_ai, e.band_low, e.band_high));
    (r.faces || []).forEach((f, i) => rows.push(
      detectorRow(`Face ${i + 1} swap`, "ResNet-101 on the face crop", f.probability_face_swap, 0.5, 0.5, infoOnly(r, "face_swap"))));
  } else if (r.media_type === "video") {
    const n = (r.timeline || []).length;
    if (m) rows.push(detectorRow("AI-generated video", n ? `${n} frames across the clip` : "Frames across the clip", m.probability_ai, m.band_low, m.band_high));
    const f = r.face_model;
    if (f) rows.push(detectorRow("Face manipulation", "Tracked faces", f.probability_ai, f.band_low, f.band_high));
    (r.faces || []).filter((t) => t.probability_face_swap !== null && t.probability_face_swap !== undefined)
      .forEach((t) => rows.push(detectorRow(`Face track ${t.track_id + 1} swap`,
        `${fmtTime(t.first_s)} – ${fmtTime(t.last_s)}`, t.probability_face_swap, 0.5, 0.5, infoOnly(r, "face_swap"))));
    const s = r.soundtrack;
    if (s) rows.push(detectorRow("Soundtrack speech", "Synthetic or cloned voice", s.probability_ai, s.band_low, s.band_high, infoOnly(r, "soundtrack")));
    const b = r.frame_baseline;
    if (b) rows.push(detectorRow("Still-image detector", "Average over the same frames, for comparison", b.probability_ai, b.band_low, b.band_high, true));
  } else if (m) {
    rows.push(detectorRow("Synthetic speech", `${m.backbone}`, m.probability_ai, m.band_low, m.band_high));
  }
  return rows;
}

function lineChart(points, threshold, duration) {
  const W = 600, H = 120, pad = 4;
  const svg = svgEl("svg", { class: "chart", viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none", role: "img",
    "aria-label": "Score over time" });
  const x = (t) => pad + (duration ? t / duration : 0) * (W - 2 * pad);
  const y = (p) => H - pad - p * (H - 2 * pad);
  for (const g of [0, 0.5, 1]) svg.append(svgEl("line", { class: "grid", x1: 0, x2: W, y1: y(g), y2: y(g) }));
  if (threshold !== undefined) svg.append(svgEl("line", { class: "thr", x1: 0, x2: W, y1: y(threshold), y2: y(threshold) }));
  if (points.length) {
    const d = points.map((p, i) => `${i ? "L" : "M"}${x(p.t).toFixed(1)},${y(p.p).toFixed(1)}`).join(" ");
    svg.append(svgEl("path", { class: "area", d: `${d} L${x(points.at(-1).t)},${y(0)} L${x(points[0].t)},${y(0)} Z` }));
    svg.append(svgEl("path", { class: "line", d }));
  }
  return svg;
}

function barChart(windows, threshold, duration) {
  const W = 600, H = 120, pad = 4;
  const svg = svgEl("svg", { class: "chart", viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none", role: "img",
    "aria-label": "Score per window" });
  const x = (t) => pad + (duration ? t / duration : 0) * (W - 2 * pad);
  const y = (p) => H - pad - p * (H - 2 * pad);
  for (const g of [0, 0.5, 1]) svg.append(svgEl("line", { class: "grid", x1: 0, x2: W, y1: y(g), y2: y(g) }));
  for (const w of windows) {
    const x0 = x(w.start_s), x1 = x(w.end_s);
    svg.append(svgEl("rect", { class: `bar${w.used ? "" : " unused"}`, x: x0 + 1, width: Math.max(1, x1 - x0 - 2),
      y: Math.min(y(w.probability_ai), y(0) - 2), height: Math.max(2, y(0) - y(w.probability_ai)) }));
  }
  if (threshold !== undefined) svg.append(svgEl("line", { class: "thr", x1: 0, x2: W, y1: y(threshold), y2: y(threshold) }));
  return svg;
}

function axis(duration) {
  return el("div", { class: "chart-axis" }, el("span", { text: "0" }), el("span", { text: fmtTime(duration) }));
}

function strip(items) {
  const s = el("div", { class: "strip" });
  for (const it of items) {
    s.append(el("figure", {}, el("img", { src: it.src, alt: it.alt, loading: "lazy" }), el("figcaption", { text: it.caption })));
  }
  return s;
}

function extraFor(r) {
  const out = [];
  if (r.media_type === "video") {
    const d = r.file.duration_s;
    if (r.timeline && r.timeline.length > 1) {
      out.push(el("h2", { class: "section", text: "Over time" }));
      out.push(lineChart(r.timeline.map((p) => ({ t: p.time_s, p: p.probability_ai })), r.model && r.model.threshold, d), axis(d));
      out.push(el("p", { class: "note", text: "Video detector score per sampled frame. The dashed line is its decision threshold." }));
    }
    if (r.suspicious_frames && r.suspicious_frames.length) {
      out.push(el("div", { class: "sub", text: "Highest-scoring frames" }));
      out.push(strip(r.suspicious_frames.map((f) => ({ src: f.thumbnail_jpeg, alt: `Frame at ${fmtTime(f.time_s)}`,
        caption: `${fmtTime(f.time_s)} · ${pct(f.probability_ai)}` }))));
    }
    const faces = (r.faces || []).filter((t) => t.thumbnail_jpeg);
    if (faces.length) {
      out.push(el("div", { class: "sub", text: "Faces" }));
      out.push(strip(faces.map((t) => ({ src: t.thumbnail_jpeg, alt: `Face track ${t.track_id + 1}`,
        caption: `${fmtTime(t.first_s)}–${fmtTime(t.last_s)}` }))));
    }
  } else if (r.media_type === "audio" && r.timeline && r.timeline.length) {
    const d = r.file.duration_s;
    out.push(el("h2", { class: "section", text: "Over time" }));
    out.push(barChart(r.timeline, r.model && r.model.threshold, d), axis(d));
    out.push(el("p", { class: "note", text: "Score per window. Faded bars were mostly silence and are not counted." }));
  } else if (r.media_type === "image") {
    const faces = (r.faces || []).filter((f) => f.thumbnail_jpeg);
    if (faces.length) {
      out.push(el("div", { class: "sub", text: "Faces checked for face swap" }));
      out.push(strip(faces.map((f, i) => ({ src: f.thumbnail_jpeg, alt: `Face ${i + 1}`,
        caption: `Face ${i + 1} · ${pct(f.probability_face_swap)}` }))));
    }
  }
  return out;
}

function factsFor(r) {
  const f = r.file;
  const base = [["Name", f.filename], ["Size", fmtBytes(f.size_bytes)]];
  if (r.media_type === "image") {
    return [...base, ["Format", f.format], ["Dimensions", `${f.width} × ${f.height}`], ["SHA-256", f.sha256]];
  }
  if (r.media_type === "video") {
    return [...base, ["Duration", fmtTime(f.duration_s)], ["Resolution", `${f.width} × ${f.height}`],
      ["Frame rate", `${f.fps.toFixed(2)} fps`], ["Codec", f.codec], ["SHA-256", f.sha256]];
  }
  return [...base, ["Duration", fmtTime(f.duration_s)], ["Sample rate", `${f.sample_rate} Hz`],
    ["Channels", f.channels], ["Codec", f.codec], ["SHA-256", f.sha256]];
}

function setupImageViews(r) {
  const maps = { heatmap: r.heatmap_png, editmap: r.edit_heatmap_png };
  const notes = {
    heatmap: "Warmer areas influenced the content detector most. This shows attention, not edited pixels.",
    editmap: "How AI-rendered each region's pixels look (blue: camera-like, red: AI-like). Patches are sampled, so the map is coarse.",
  };
  if (!maps.heatmap && !maps.editmap) return;
  const base = $("img-original");
  for (const [key, src] of Object.entries(maps)) {
    if (!src) continue;
    const img = el("img", { src, alt: `${key} overlay`, class: "overlay", "data-map": key, hidden: "" });
    els.media.append(img);
  }
  show(els.viewSwitch, true);
  els.viewSwitch.querySelectorAll(".seg").forEach((btn) => {
    const v = btn.dataset.view;
    btn.disabled = v !== "original" && !maps[v];
    btn.onclick = () => {
      els.viewSwitch.querySelectorAll(".seg").forEach((b) => {
        b.classList.toggle("active", b === btn);
        b.setAttribute("aria-pressed", String(b === btn));
      });
      els.media.querySelectorAll(".overlay").forEach((o) => { o.hidden = o.dataset.map !== v; });
      if (base) base.style.visibility = "visible";
      els.viewNote.textContent = notes[v] || "";
      show(els.viewNote, Boolean(notes[v]));
    };
  });
}

function render(r, seconds) {
  els.verdict.className = `verdict ${toneOf(r.verdict)}`;
  els.verdictLabel.textContent = r.verdict_label;
  els.verdictScore.textContent = pct(r.score);
  const m = r.model;
  els.overallScale.replaceChildren(scale(r.score, m ? m.band_low : undefined, m ? m.band_high : undefined),
    el("div", { class: "scale-labels" }, el("span", { text: "No indicators" }), el("span", { text: "Inconclusive" }),
      el("span", { text: "Likely AI" })));
  els.summary.textContent = r.summary;

  const rows = detectorsFor(r);
  els.detectors.replaceChildren(...(rows.length ? rows : [el("p", { class: "empty-line", text: "No detector ran on this file; the verdict rests on file evidence." })]));
  els.extra.replaceChildren(...extraFor(r));

  els.evidence.replaceChildren();
  for (const e of r.evidence) {
    els.evidence.append(el("li", {},
      el("span", { class: `tag ${e.direction}`, text: DIRECTION_LABEL[e.direction] || e.direction }),
      el("div", {}, el("div", { class: "ev-title", text: e.title }), el("div", { class: "ev-detail", text: e.detail }),
        el("div", { class: "ev-meta", text: `${e.source} · ${e.strength}` }))));
  }
  if (!r.evidence.length) els.evidence.append(el("li", { class: "empty-line", text: "No evidence items." }));

  els.limitations.replaceChildren(...(r.limitations || []).map((t) => el("li", { text: t })));
  show(els.limitsBox, Boolean(r.limitations && r.limitations.length));

  setFacts(factsFor(r));
  if (r.media_type === "image") setupImageViews(r);

  els.reportLink.href = `${REPORT_BASE[r.media_type]}/analyses/${encodeURIComponent(r.id)}/report.pdf`;
  els.timing.textContent = `${seconds.toFixed(1)} s`;
  show(els.result, true);
}

function downloadJson() {
  if (!lastResult) return;
  const blob = new Blob([JSON.stringify(lastResult, null, 2)], { type: "application/json" });
  const a = el("a", { href: URL.createObjectURL(blob), download: `${lastResult.file.filename.replace(/\.[^.]+$/, "")}-analysis.json` });
  document.body.append(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 0);
}

function reset() {
  clearInterval(timer);
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = null;
  lastResult = null;
  els.input.value = "";
  els.media.replaceChildren();
  show(els.workspace, false);
  show(els.intro, true);
  els.dropzone.focus();
}

// ------------------------------------------------------------------ wiring
els.input.addEventListener("change", () => { if (els.input.files[0]) analyze(els.input.files[0]); });
els.dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); els.input.click(); }
});
["dragenter", "dragover"].forEach((t) => els.dropzone.addEventListener(t, (e) => {
  e.preventDefault();
  els.dropzone.classList.add("over");
}));
["dragleave", "drop"].forEach((t) => els.dropzone.addEventListener(t, (e) => {
  e.preventDefault();
  els.dropzone.classList.remove("over");
}));
els.dropzone.addEventListener("drop", (e) => {
  const file = e.dataTransfer && e.dataTransfer.files[0];
  if (file) analyze(file);
});
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => {
  e.preventDefault();
  const file = e.dataTransfer && e.dataTransfer.files[0];
  if (file && !els.intro.hidden) analyze(file);
});
els.reset.addEventListener("click", reset);
els.jsonLink.addEventListener("click", downloadJson);

loadHealth();
