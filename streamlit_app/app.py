"""MediaForensics as a Streamlit page, for Streamlit Community Cloud.

Run locally from the repository root:

    streamlit run streamlit_app/app.py

Two pages: on Streamlit Community Cloud visitors get a simple result (a plain verdict, the
chance of AI and two sentences on why); everywhere else you get the full technical page with
detectors, evidence and the PDF report. Set MF_PORTAL_VIEW=simple or full to choose.

See docs/DEPLOY_STREAMLIT.md for how it is deployed.
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import threading
from pathlib import Path
from typing import Any

# The host installs only requirements.txt; the package is used straight from the repository,
# so a push never leaves an old copy of it installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
# The host shows every core of a shared machine but allows about two.
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "2")
if sys.platform.startswith("linux"):
    import ctypes

    # glibc gives each thread its own heap; freed model buffers then stay spread over
    # many of them. Two heaps keep memory near what is in use (measured: about 500 MB).
    with contextlib.suppress(OSError, AttributeError):
        ctypes.CDLL("libc.so.6").mallopt(-8, 2)  # M_ARENA_MAX
os.environ.setdefault("MF_RUNTIME", "torch")  # no Intel GPU on the host
os.environ.setdefault("MF_AUDIO_RUNTIME", "torch")
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")  # no background calls to the Hub

import altair as alt
import pandas as pd
import streamlit as st

from mediaforensics.errors import AnalysisError
from mediaforensics.portal import view
from mediaforensics.portal.pool import ModelPool, PortalAnalysis

logger = logging.getLogger("mediaforensics.portal")
FILE_TYPES = [
    *("jpg", "jpeg", "png", "webp", "gif", "bmp", "tif", "tiff", "avif"),
    *("mp4", "m4v", "mov", "webm", "mkv", "avi"),
    *("wav", "mp3", "flac", "ogg", "opus", "m4a", "aac"),
]
STYLE = Path(__file__).with_name("style.css")
MODE = view.page_mode(os.environ.get("MF_PORTAL_VIEW", ""), Path(__file__).resolve().as_posix())


@st.cache_resource(show_spinner=False)
def get_pool() -> ModelPool:
    """One pool for every visitor. The models start loading with the first visit."""
    pool = ModelPool()

    def warm_up() -> None:
        try:
            pool.warm_up()
        except Exception:  # the first analysis tries again and reports the failure
            logger.exception("warm-up failed")

    threading.Thread(target=warm_up, daemon=True).start()
    return pool


def analyse(pool: ModelPool, upload: Any, explain: bool) -> None:
    """Analyse a new upload once; reruns of the page reuse the result."""
    key = (upload.file_id, explain)
    if st.session_state.get("key") == key:
        return
    for name in ("analysis", "pdf", "error"):
        st.session_state.pop(name, None)
    waiting = (
        "The models are loading, or another file is being checked. Yours is next in line."
        if pool.busy
        else "Checking the file. Video can take a minute or more."
    )
    data = upload.getvalue()
    with st.spinner(waiting, show_time=True):
        try:
            analysis = pool.analyze(data, upload.name, explain=explain)
            st.session_state.analysis = analysis
            if MODE == "full":  # the simple page offers no downloads
                st.session_state.pdf = view.report_pdf(analysis, data)
        except AnalysisError as exc:  # about the file, safe to show
            st.session_state.error = exc.message
        except Exception:
            logger.exception("analysis failed")
            st.session_state.error = (
                "The file could not be checked because of a problem on the server. "
                "Please try again in a minute."
            )
    st.session_state.key = key


def timeline_chart(points: pd.DataFrame, threshold: float, bars: bool) -> Any:
    x = alt.X("start:Q", title="Seconds")
    y = alt.Y("score:Q", title="Score", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"))
    tip = [
        alt.Tooltip("start:Q", title="Second", format=".1f"),
        alt.Tooltip("score:Q", title="Score", format=".0%"),
    ]
    base = alt.Chart(points)
    if bars:
        marks = base.mark_bar(color="#8a8a84").encode(
            x=x,
            x2="end:Q",
            y=y,
            opacity=alt.condition("datum.used", alt.value(1.0), alt.value(0.3)),
            tooltip=tip,
        )
    else:
        marks = base.mark_line(color="#8a8a84", point=True).encode(x=x, y=y, tooltip=tip)
    rule = (
        alt.Chart(pd.DataFrame({"y": [threshold]}))
        .mark_rule(strokeDash=[5, 4], color="#b42318")
        .encode(y="y:Q")
    )
    return (marks + rule).properties(height=190)


def show_media(upload: Any, analysis: PortalAnalysis | None) -> None:
    kind = analysis.media if analysis else None
    if kind == "video":
        st.video(upload)
    elif kind == "audio":
        st.audio(upload)
    elif kind == "image" and MODE == "simple":
        st.image(upload)
    elif kind == "image" and analysis is not None:
        result = analysis.result
        views = [("Original", None, "")]
        if result.heatmap_png:
            views.append(
                (
                    "Content map",
                    result.heatmap_png,
                    "Warmer areas influenced the content detector most. This shows attention, "
                    "not edited pixels.",
                )
            )
        if result.edit_heatmap_png:
            views.append(
                (
                    "Pixel map",
                    result.edit_heatmap_png,
                    "How AI-rendered each region's pixels look (blue: camera-like, red: "
                    "AI-like). Patches are sampled, so the map is coarse.",
                )
            )
        for tab, (_, uri, note) in zip(st.tabs([v[0] for v in views]), views, strict=True):
            with tab:
                st.image(view.data_uri_bytes(uri) if uri else upload)
                if note:
                    st.caption(note)


def show_timeline(result: Any) -> None:
    if result.media_type == "image" or result.model is None or not result.timeline:
        return
    if result.media_type == "video":
        if len(result.timeline) < 2:
            return
        points = pd.DataFrame(
            [{"start": p.time_s, "score": p.probability_ai} for p in result.timeline]
        )
        note = "Score of each sampled frame. The dashed line is the decision threshold."
    else:
        points = pd.DataFrame(
            [
                {"start": w.start_s, "end": w.end_s, "score": w.probability_ai, "used": w.used}
                for w in result.timeline
            ]
        )
        note = "Score of each 4-second window. Faded bars were mostly silence and are not counted."
    st.subheader("Over time")
    bars = result.media_type == "audio"
    st.altair_chart(timeline_chart(points, result.model.threshold, bars), width="stretch")
    st.caption(note)
    frames = result.suspicious_frames if result.media_type == "video" else []
    if frames:
        st.markdown("**Highest-scoring frames**")
        st.image(
            [view.data_uri_bytes(f.thumbnail_jpeg) for f in frames],
            caption=[f"{view.clock(f.time_s)} · {view.percent(f.probability_ai)}" for f in frames],
            width=150,
        )


def show_simple_result(analysis: PortalAnalysis) -> None:
    result = analysis.result
    plain = view.plain_summary(result.verdict, analysis.media)
    st.html(view.simple_verdict_html(result.verdict, plain.label, result.score))
    if plain.lines:  # "No signs of AI" has none, and Streamlit rejects an empty block
        st.html(view.plain_lines_html(plain.lines))


def show_result(analysis: PortalAnalysis, pdf: bytes) -> None:
    result = analysis.result
    model = result.model
    low, high = (model.band_low, model.band_high) if model else (None, None)
    st.html(view.verdict_html(result.verdict, result.verdict_label, result.score, low, high))
    st.text(result.summary)
    st.subheader("Detectors")
    st.html(view.detectors_html(view.detector_rows(result)))
    show_timeline(result)
    st.subheader("Evidence")
    st.html(view.evidence_html(result.evidence))
    with st.expander("Limitations"):
        for item in result.limitations:
            st.markdown(f"- {item}")
    stem = view.safe_stem(result.file.filename, analysis.media)
    left, right = st.columns(2)
    left.download_button(
        "Download PDF report",
        pdf,
        f"{stem}-report.pdf",
        "application/pdf",
        type="primary",
        width="stretch",
        on_click="ignore",
    )
    right.download_button(
        "Download JSON",
        result.model_dump_json(indent=2),
        f"{stem}-analysis.json",
        "application/json",
        width="stretch",
        on_click="ignore",
    )


def main() -> None:
    st.set_page_config(page_title="MediaForensics", page_icon=":material/search:", layout="wide")
    st.html(STYLE)
    pool = get_pool()
    limits = pool.limits

    st.title("Was this made by AI?")
    if MODE == "full":
        st.write(
            "Upload an image, a video or an audio clip. Each file is checked by the detectors "
            "for its type and by its file metadata, then given a verdict you can trace back to "
            "the evidence."
        )
    else:
        st.write(
            "Upload an image, a video or an audio clip to find out whether it was made or "
            "changed by AI."
        )
    upload = st.file_uploader(
        f"Image up to {limits.image_mb:g} MB, video up to {limits.video_mb:g} MB and "
        f"{limits.video_s:g} seconds, audio up to {limits.audio_mb:g} MB and "
        f"{limits.audio_s / 60:g} minutes",
        type=FILE_TYPES,
    )
    explain = MODE == "full" and st.toggle(
        "Show image heatmaps (slower)",
        help="For images only: shows which regions influenced the scores.",
    )

    if upload is None:
        for name in ("key", "analysis", "pdf", "error"):
            st.session_state.pop(name, None)
    else:
        analyse(pool, upload, explain)
        if error := st.session_state.get("error"):
            st.error(error)
        elif analysis := st.session_state.get("analysis"):
            media, findings = st.columns([5, 7], gap="large")
            with media:
                show_media(upload, analysis)
                if MODE == "full":
                    st.html(view.facts_html(view.facts(analysis.result)))
            with findings:
                if MODE == "full":
                    show_result(analysis, st.session_state.pdf)
                else:
                    show_simple_result(analysis)


main()
