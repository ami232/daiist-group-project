"""
The app: an App tab and a Monitoring tab. `uv run python app.py`

Keep the logic in pipeline.py (or your own modules); this file only wires it to
the interface and the logs. Keep `serve()` and the `/run` endpoint: check.py
calls `serve()` locally and `/run` on your deployed app, with one input from
eval/cases.csv (text, or a file path).
"""

import json
import os
import time
from pathlib import Path

import gradio as gr

import env
import llm
import logbook
import monitor
import pipeline
import rag
import vision

env.load_env()
LOG_TARGET = logbook.start()

TITLE = "Vauban Tutor"
DESCRIPTION = (
    "For students learning to recognise military aircraft in satellite images. Pick an image and ask a question: "
    "a YOLO detector identifies the aircraft, then an AI tutor answers **only** from the Vauban aircraft "
    "database and cites the records it used. Unsure cases are flagged for an instructor."
)
EXAMPLE_QUESTIONS = [
    "What is this aircraft and what is its role?",
    "What is the wingspan of this aircraft?",
    "How fast can it fly, in mph?",
    "How many crew does it have?",
    "Which country builds it?",
]


def serve(raw_input: str) -> dict:
    """Run one request through the pipeline, log it, and return the logged record."""
    started = time.perf_counter()
    result = pipeline.run(raw_input)
    return logbook.log_request(result | {"latency_s": round(time.perf_counter() - started, 3)})


def _safe_serve(raw_input: str) -> dict:
    try:
        return serve(raw_input)
    except (vision.UnknownImage, llm.MissingKey) as error:
        raise gr.Error(str(error)) from error
    except Exception as error:  # Gemini errors: show Google's message instead of a broken page
        if getattr(error, "code", None) is None:
            raise
        message = getattr(error, "message", None) or str(error)
        raise gr.Error(f"Gemini error {error.code}: {message}", duration=None) from error


# --- App tab -----------------------------------------------------------------

def _label(path: str) -> str:
    name = Path(path).stem
    return f"Darkened image {name.removeprefix('dark_')}" if name.startswith("dark_") else f"Satellite image {name.removeprefix('mar20_')}"


IMAGES = sorted(vision.examples(), key=lambda p: (p.startswith("eval/inputs/shifted"), int(Path(p).stem.split("_")[-1])))
CHOICES = [(_label(p), p) for p in IMAGES]
STATUS_TEXT = {
    "answered": "ANSWERED",
    "not_in_database": "ESCALATED",
    "out_of_scope": "OUT OF SCOPE",
}
STATUS_ICON = {
    "answered": "checkmark",
    "not_in_database": "book",
    "out_of_scope": "shield",
}


ROLE_COLORS = {
    "Air superiority": "#e74c3c", "Multirole": "#e74c3c", "air superiority": "#e74c3c",
    "Strike": "#e67e22", "strike": "#e67e22", "Ground attack": "#e67e22",
    "Bomber": "#d4780a", "bomber": "#d4780a", "Strategic bomber": "#d4780a",
    "Transport": "#27ae60", "transport": "#27ae60", "Strategic airlift": "#27ae60",
    "Tanker": "#3498db", "tanker": "#3498db", "Aerial refueling": "#3498db",
    "ISR": "#9b59b6", "Surveillance": "#9b59b6", "AWACS": "#9b59b6", "AEW&C": "#9b59b6",
    "Patrol": "#1abc9c", "Maritime patrol": "#1abc9c",
}


def _role_color(role: str) -> str:
    for key, color in ROLE_COLORS.items():
        if key.lower() in role.lower():
            return color
    return "#2d7dd2"


def _render_intel_cards(v: dict | None) -> str:
    """Render aircraft intel cards as HTML for all detected types."""
    if not v or not v.get("counts"):
        return '<div style="font-family:\'JetBrains Mono\',monospace; font-size:11px; color:#4a5a70; padding:16px;">No aircraft detected.</div>'

    specs_data = rag.records()
    cards_html = []

    for aircraft_type, count in sorted(v["counts"].items(), key=lambda x: -x[1]):
        info = specs_data.get(aircraft_type, {})
        name = info.get("name", aircraft_type)
        nato = info.get("nato_name", "")
        role = info.get("role", "Unknown")
        gen = info.get("generation", "")
        country = info.get("country", "")
        desc = info.get("description", "")
        specs = info.get("specs", {})
        weapons = info.get("weapons", [])
        accent = _role_color(role)
        is_dominant = (aircraft_type == v.get("aircraft"))

        # Spec grid items
        spec_items = ""
        spec_map = [
            ("Max Speed", specs.get("max_speed_kmh"), " km/h"),
            ("Combat Radius", specs.get("combat_radius_km"), " km"),
            ("Ceiling", specs.get("service_ceiling_m"), " m"),
            ("Payload", specs.get("max_payload_kg"), " kg"),
            ("Crew", specs.get("crew"), ""),
            ("Length", specs.get("length_m"), " m"),
            ("Wingspan", specs.get("wingspan_m"), " m"),
        ]
        for label, val, unit in spec_map:
            if val is not None:
                spec_items += (
                    f'<div style="padding:6px 8px; background:#080b10; border-radius:3px; border:1px solid #1b2535;">'
                    f'<div style="font-family:\'JetBrains Mono\',monospace; font-size:8px; text-transform:uppercase; '
                    f'letter-spacing:1px; color:#4a5a70; margin-bottom:2px;">{label}</div>'
                    f'<div style="font-family:\'JetBrains Mono\',monospace; font-size:13px; font-weight:600; '
                    f'color:#d0d8e4;">{val}<span style="font-size:10px; color:#7a8ba0;">{unit}</span></div>'
                    f'</div>'
                )

        # Weapons list
        weapons_html = ""
        if weapons:
            w_items = "".join(
                f'<li style="font-family:\'JetBrains Mono\',monospace; font-size:10px; color:#7a8ba0; '
                f'padding:3px 0; border-bottom:1px solid #1b2535;">{w}</li>'
                for w in weapons[:6]
            )
            weapons_html = (
                f'<div style="margin-top:10px;">'
                f'<div style="font-family:\'JetBrains Mono\',monospace; font-size:8px; text-transform:uppercase; '
                f'letter-spacing:1px; color:#4a5a70; margin-bottom:4px;">Weapons Systems</div>'
                f'<ul style="list-style:none; padding:0; margin:0;">{w_items}</ul>'
                f'</div>'
            )

        dominant_badge = ""
        if is_dominant:
            dominant_badge = (
                f'<span style="font-family:\'JetBrains Mono\',monospace; font-size:8px; font-weight:700; '
                f'color:{accent}; background:rgba({",".join(str(int(accent.lstrip("#")[i:i+2], 16)) for i in (0,2,4))},0.15); '
                f'padding:2px 6px; border-radius:2px; text-transform:uppercase; letter-spacing:1px; '
                f'border:1px solid rgba({",".join(str(int(accent.lstrip("#")[i:i+2], 16)) for i in (0,2,4))},0.3);">'
                f'PRIMARY DETECTION</span>'
            )

        card = f'''
        <div style="background:#0d1118; border:1px solid {"#243044" if is_dominant else "#1b2535"};
                    border-radius:4px; overflow:hidden; margin-bottom:10px;
                    {"border-left:3px solid " + accent + ";" if is_dominant else ""}">
            <!-- Header -->
            <div style="padding:14px 16px; background:linear-gradient(135deg, #0a0e14, {accent}08);
                        border-bottom:1px solid #1b2535; position:relative;">
                <div style="display:flex; justify-content:space-between; align-items:flex-start;">
                    <div>
                        <div style="display:flex; align-items:center; gap:8px; margin-bottom:4px;">
                            <span style="font-family:'JetBrains Mono',monospace; font-size:24px;
                                         font-weight:700; color:{accent}; line-height:1;">{count}x</span>
                            <span style="font-family:'Inter',sans-serif; font-size:16px;
                                         font-weight:700; color:#fff;">{name}</span>
                        </div>
                        <div style="display:flex; gap:6px; align-items:center; flex-wrap:wrap;">
                            {f'<span style="font-family:\'JetBrains Mono\',monospace; font-size:10px; color:#4a5a70; text-transform:uppercase; letter-spacing:0.5px;">NATO: {nato}</span>' if nato else ''}
                            {dominant_badge}
                        </div>
                    </div>
                </div>
                <div style="margin-top:8px; display:flex; gap:6px; flex-wrap:wrap;">
                    <span style="font-size:12px; color:#7a8ba0;">{role}</span>
                    {f'<span style="font-family:\'JetBrains Mono\',monospace; font-size:9px; font-weight:600; padding:2px 6px; border-radius:2px; background:#172030; color:{accent}; border:1px solid #1b2535; text-transform:uppercase; letter-spacing:0.5px;">GEN {gen}</span>' if gen and gen != "Unknown" else ''}
                    {f'<span style="font-family:\'JetBrains Mono\',monospace; font-size:9px; font-weight:600; padding:2px 6px; border-radius:2px; background:#172030; color:#7a8ba0; border:1px solid #1b2535; text-transform:uppercase; letter-spacing:0.5px;">{country}</span>' if country and country != "Unknown" else ''}
                </div>
            </div>
            <!-- Description -->
            {f'<div style="padding:10px 16px; font-size:12px; line-height:1.6; color:#7a8ba0; border-bottom:1px solid #1b2535;">{desc}</div>' if desc else ''}
            <!-- Specs grid -->
            {f'<div style="padding:12px 16px; display:grid; grid-template-columns:repeat(auto-fill, minmax(100px, 1fr)); gap:6px; border-bottom:1px solid #1b2535;">{spec_items}</div>' if spec_items else ''}
            <!-- Weapons -->
            {f'<div style="padding:8px 16px 12px;">{weapons_html}</div>' if weapons_html else ''}
        </div>
        '''
        cards_html.append(card)

    header = (
        f'<div style="font-family:\'JetBrains Mono\',monospace; font-size:10px; font-weight:600; '
        f'color:#4a5a70; text-transform:uppercase; letter-spacing:1.5px; margin-bottom:12px; '
        f'padding-bottom:6px; border-bottom:1px solid #1b2535;">'
        f'Aircraft Intel &mdash; {sum(v["counts"].values())} detected, '
        f'{len(v["counts"])} type{"s" if len(v["counts"]) != 1 else ""}'
        f'</div>'
    )

    return f'<div style="padding:4px 0;">{header}{"".join(cards_html)}</div>'


def on_pick(path):
    return str(vision.ROOT / path) if path else None


def on_run(path, question):
    if not path:
        raise gr.Error("Pick an image first.")
    question = (question or "").strip() or pipeline.DEFAULT_QUESTION
    record = _safe_serve(f"{path} | {question}")
    out = record["outputs"]
    agent = out["agent"]
    v = out["vision"]

    # Build structured answer
    answer_md = agent["answer"]
    if agent["sources"]:
        answer_md += f"\n\n---\n**Sources:** {', '.join(agent['sources'])}"

    # Build status block
    status_key = agent["status"]
    status_label = STATUS_TEXT.get(status_key, status_key)

    # Detection summary line
    det_line = ""
    if v and v.get("aircraft"):
        det_line = f"**Detected:** {v['aircraft']} ({v['confidence']:.0%} confidence, {v['n_detections']} objects)"
    elif v:
        det_line = "**No aircraft detected in this image.**"

    # Status with metadata
    status_parts = [f"### {status_label}"]
    if det_line:
        status_parts.append(det_line)
    if record["review"]:
        reasons = "; ".join(out["review_reasons"])
        status_parts.append(f"**Flagged for review:** {reasons}")
    status_parts.append(
        f"Latency {record['latency_s']}s | {record['tokens']} tokens | "
        f"EUR {record['cost_eur']:.6f}"
    )
    status_md = "\n\n".join(status_parts)

    intel_html = _render_intel_cards(v)

    return vision.annotated(path), out["vision"], answer_md, status_md, intel_html, record["id"]


def on_feedback(request_id, value):
    if not request_id:
        gr.Warning("Run a request first.")
        return
    logbook.log_feedback(request_id, value)
    gr.Info("Thanks for the feedback.")


# --- Monitoring tab ----------------------------------------------------------

def on_refresh():
    logs = logbook.load()
    reference = monitor.load_reference()
    fired = monitor.alerts(logs, reference) if not logs.empty else []
    if reference is None:
        alert_text = "No reference set yet: run `uv run python main.py reference` and commit `monitoring/`."
    elif fired:
        alert_text = "### ALERTS\n" + "\n".join(f"- {message}" for message in fired)
    else:
        alert_text = "### ALL CLEAR\nNo alerts triggered."
    if reference is not None and len(logs) >= monitor.MIN_WINDOW:
        drift_table = monitor.drift(reference, monitor.live_features(logs))
    else:
        drift_table = monitor.drift(reference, reference.head(0)) if reference is not None else None
    # Use per-request granularity when few logs, hourly when enough
    freq = None if len(logs) < 20 else "h"
    return alert_text, monitor.summary(logs), monitor.quality(logs, freq=freq), drift_table, monitor.recent(logs)


# --- Custom CSS (Vauban dark military theme) ---------------------------------

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Inter:wght@400;500;600;700&display=swap');

:root {
    --vb-bg: #080b10;
    --vb-bg2: #0d1118;
    --vb-bg3: #131a24;
    --vb-border: #1b2535;
    --vb-border-light: #243044;
    --vb-text: #d0d8e4;
    --vb-text-dim: #7a8ba0;
    --vb-text-muted: #4a5a70;
    --vb-accent: #2d7dd2;
    --vb-accent-glow: #3d9cf0;
    --vb-accent-dim: #1a4878;
    --vb-red: #c0392b;
    --vb-green: #27ae60;
    --vb-orange: #d4780a;
}

/* ---- Global overrides ---- */
.gradio-container {
    background: var(--vb-bg) !important;
    max-width: 100% !important;
    font-family: 'Inter', -apple-system, sans-serif !important;
}

.main { background: var(--vb-bg) !important; }

/* ---- Header banner ---- */
#header-row {
    background: var(--vb-bg2) !important;
    border-bottom: 1px solid var(--vb-border) !important;
    border-radius: 0 !important;
    padding: 12px 24px !important;
    margin-bottom: 0 !important;
    position: relative;
}

#header-row::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #002395 33%, #fff 33%, #fff 66%, #ED2939 66%);
}

#header-title {
    font-family: 'JetBrains Mono', monospace !important;
    letter-spacing: 6px !important;
    font-weight: 700 !important;
    color: var(--vb-accent) !important;
    text-transform: uppercase;
    font-size: 20px !important;
}

#header-subtitle {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 10px !important;
    color: var(--vb-text-muted) !important;
    text-transform: uppercase;
    letter-spacing: 2px;
}

/* ---- Tab styling ---- */
.tab-nav {
    background: var(--vb-bg2) !important;
    border-bottom: 1px solid var(--vb-border) !important;
}

.tab-nav button {
    font-family: 'JetBrains Mono', monospace !important;
    text-transform: uppercase !important;
    letter-spacing: 1.5px !important;
    font-size: 11px !important;
    font-weight: 600 !important;
    color: var(--vb-text-muted) !important;
    border: none !important;
    background: transparent !important;
    padding: 12px 20px !important;
}

.tab-nav button.selected {
    color: var(--vb-accent-glow) !important;
    border-bottom: 2px solid var(--vb-accent) !important;
    background: transparent !important;
}

/* ---- Panels and blocks ---- */
.block {
    background: var(--vb-bg2) !important;
    border: 1px solid var(--vb-border) !important;
    border-radius: 4px !important;
}

.panel {
    background: var(--vb-bg) !important;
    border: 1px solid var(--vb-border) !important;
}

/* ---- Labels ---- */
.block label span, .label-wrap span {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 10px !important;
    text-transform: uppercase !important;
    letter-spacing: 1.5px !important;
    color: var(--vb-text-muted) !important;
    font-weight: 600 !important;
}

/* ---- Input elements ---- */
textarea, input[type="text"], .wrap input {
    background: var(--vb-bg) !important;
    border: 1px solid var(--vb-border) !important;
    color: var(--vb-text) !important;
    font-family: 'Inter', sans-serif !important;
    border-radius: 3px !important;
}

textarea:focus, input:focus {
    border-color: var(--vb-accent) !important;
    box-shadow: 0 0 0 1px var(--vb-accent-dim) !important;
}

/* ---- Dropdown ---- */
.wrap .secondary-wrap {
    background: var(--vb-bg) !important;
    border: 1px solid var(--vb-border) !important;
}

.wrap .secondary-wrap input {
    color: var(--vb-text) !important;
}

/* ---- Buttons ---- */
.primary {
    background: var(--vb-accent) !important;
    border: none !important;
    color: white !important;
    font-family: 'JetBrains Mono', monospace !important;
    text-transform: uppercase !important;
    letter-spacing: 2px !important;
    font-weight: 600 !important;
    font-size: 12px !important;
    border-radius: 3px !important;
    transition: background 0.2s, box-shadow 0.2s !important;
}

.primary:hover {
    background: var(--vb-accent-glow) !important;
    box-shadow: 0 0 20px rgba(45, 125, 210, 0.3) !important;
}

.secondary {
    background: var(--vb-bg3) !important;
    border: 1px solid var(--vb-border) !important;
    color: var(--vb-text-dim) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 11px !important;
    border-radius: 3px !important;
}

.secondary:hover {
    border-color: var(--vb-border-light) !important;
    color: var(--vb-text) !important;
}

/* ---- Feedback buttons ---- */
#btn-up, #btn-down {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    padding: 8px 16px !important;
    border-radius: 3px !important;
    transition: all 0.15s !important;
}

#btn-up {
    background: rgba(39, 174, 96, 0.1) !important;
    border: 1px solid rgba(39, 174, 96, 0.25) !important;
    color: var(--vb-green) !important;
}

#btn-up:hover {
    background: rgba(39, 174, 96, 0.2) !important;
    border-color: rgba(39, 174, 96, 0.4) !important;
}

#btn-down {
    background: rgba(192, 57, 43, 0.1) !important;
    border: 1px solid rgba(192, 57, 43, 0.25) !important;
    color: var(--vb-red) !important;
}

#btn-down:hover {
    background: rgba(192, 57, 43, 0.2) !important;
    border-color: rgba(192, 57, 43, 0.4) !important;
}

/* ---- Image display ---- */
.image-container, .image-frame {
    background: #000 !important;
    border: 1px solid var(--vb-border) !important;
    border-radius: 4px !important;
}

/* ---- Markdown output ---- */
.prose, .markdown {
    color: var(--vb-text) !important;
}

.prose h3, .markdown h3 {
    font-family: 'JetBrains Mono', monospace !important;
    color: var(--vb-accent-glow) !important;
    text-transform: uppercase !important;
    letter-spacing: 1.5px !important;
    font-size: 13px !important;
    font-weight: 700 !important;
    border-bottom: 1px solid var(--vb-border) !important;
    padding-bottom: 6px !important;
    margin-bottom: 10px !important;
}

.prose strong, .markdown strong {
    color: var(--vb-text) !important;
    font-weight: 600 !important;
}

.prose hr {
    border-color: var(--vb-border) !important;
    margin: 12px 0 !important;
}

/* ---- Answer box ---- */
#answer-box {
    background: var(--vb-bg2) !important;
    border: 1px solid var(--vb-border) !important;
    border-left: 3px solid var(--vb-accent-dim) !important;
    border-radius: 4px !important;
    padding: 16px !important;
}

#answer-box .prose {
    font-size: 14px !important;
    line-height: 1.7 !important;
}

/* ---- Status box ---- */
#status-box {
    background: var(--vb-bg3) !important;
    border: 1px solid var(--vb-border) !important;
    border-radius: 4px !important;
    padding: 12px 16px !important;
}

#status-box .prose {
    font-size: 12px !important;
    line-height: 1.6 !important;
    color: var(--vb-text-dim) !important;
}

#status-box .prose h3 {
    font-size: 11px !important;
    margin-bottom: 6px !important;
}

/* ---- Accordion ---- */
.accordion {
    background: var(--vb-bg2) !important;
    border: 1px solid var(--vb-border) !important;
    border-radius: 4px !important;
}

.accordion .label-wrap {
    background: var(--vb-bg3) !important;
}

/* ---- JSON viewer ---- */
.json-holder {
    background: var(--vb-bg) !important;
    border: 1px solid var(--vb-border) !important;
    border-radius: 3px !important;
}

/* ---- Dataframe / tables ---- */
.table-wrap {
    background: var(--vb-bg2) !important;
    border: 1px solid var(--vb-border) !important;
    border-radius: 4px !important;
}

table {
    background: var(--vb-bg2) !important;
    color: var(--vb-text) !important;
}

table th {
    background: var(--vb-bg3) !important;
    color: var(--vb-text-muted) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 10px !important;
    text-transform: uppercase !important;
    letter-spacing: 1px !important;
    font-weight: 600 !important;
    border-bottom: 1px solid var(--vb-border) !important;
}

table td {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 11px !important;
    color: var(--vb-text-dim) !important;
    border-bottom: 1px solid rgba(27, 37, 53, 0.4) !important;
}

table tr:hover td {
    background: var(--vb-bg3) !important;
}

/* ---- Plot ---- */
.plot-container {
    background: var(--vb-bg2) !important;
    border: 1px solid var(--vb-border) !important;
    border-radius: 4px !important;
}

/* ---- Alert box ---- */
#alert-box .prose h3 {
    padding: 8px 12px !important;
    border-radius: 3px !important;
    border-bottom: none !important;
}

/* ---- Examples ---- */
.examples-row {
    background: transparent !important;
}

.examples-row .example {
    background: var(--vb-bg3) !important;
    border: 1px solid var(--vb-border) !important;
    border-radius: 3px !important;
    color: var(--vb-text-dim) !important;
    font-size: 12px !important;
}

.examples-row .example:hover {
    border-color: var(--vb-accent-dim) !important;
    color: var(--vb-text) !important;
}

/* ---- Footer text ---- */
#footer-text .prose {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 9px !important;
    color: var(--vb-text-muted) !important;
    text-transform: uppercase !important;
    letter-spacing: 0.5px !important;
}

/* ---- Scrollbar ---- */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--vb-bg); }
::-webkit-scrollbar-thumb { background: var(--vb-border-light); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--vb-text-muted); }

/* ---- Monitoring section headers ---- */
.monitoring-section {
    margin-bottom: 8px !important;
}
"""

# --- Build the interface -----------------------------------------------------

THEME = gr.themes.Base(
    primary_hue=gr.themes.Color(c50="#e8f4fd", c100="#b6ddf7", c200="#83c5f1",
                                 c300="#51aeeb", c400="#3d9cf0", c500="#2d7dd2",
                                 c600="#2567ab", c700="#1d5184", c800="#153b5d",
                                 c900="#0d2536", c950="#080b10"),
    secondary_hue=gr.themes.colors.slate,
    neutral_hue=gr.themes.colors.slate,
    font=gr.themes.GoogleFont("Inter"),
    font_mono=gr.themes.GoogleFont("JetBrains Mono"),
)

with gr.Blocks(title=TITLE) as demo:

    # Header
    with gr.Row(elem_id="header-row"):
        with gr.Column(scale=1):
            gr.HTML(
                '<div style="display:flex; align-items:center; gap:16px;">'
                '<div>'
                '<div id="header-title" style="font-family:\'JetBrains Mono\',monospace; font-size:20px; '
                'font-weight:700; letter-spacing:6px; color:#2d7dd2; text-transform:uppercase;">VAUBAN TUTOR</div>'
                '<div id="header-subtitle" style="font-family:\'JetBrains Mono\',monospace; font-size:10px; '
                'color:#4a5a70; text-transform:uppercase; letter-spacing:2px; margin-top:2px;">'
                'Aircraft Recognition Intelligence System</div>'
                '</div>'
                '</div>'
            )

    if missing := env.missing():
        gr.Markdown(f"**Missing environment variables:** {', '.join(missing)}. See SETUP.md.")

    with gr.Tab("App"):
        request_id = gr.State("")

        # Top row: image + question input
        with gr.Row():
            with gr.Column(scale=1):
                image_pick = gr.Dropdown(
                    CHOICES, value=IMAGES[0],
                    label="Select satellite image",
                    info="MAR20 test set - expert-annotated, never used to train the detector"
                )
                preview = gr.Image(
                    value=on_pick(IMAGES[0]),
                    label="Satellite imagery — detections appear after analysis",
                    type="filepath", interactive=False, height=460
                )

            with gr.Column(scale=1):
                question = gr.Textbox(
                    label="Intelligence query",
                    value=EXAMPLE_QUESTIONS[0], lines=2,
                    placeholder="Ask about the detected aircraft..."
                )
                gr.Examples(
                    [[q] for q in EXAMPLE_QUESTIONS], [question],
                    label="Example queries"
                )
                run_button = gr.Button("Analyse", variant="primary")
                status = gr.Markdown(elem_id="status-box")
                with gr.Row():
                    up = gr.Button("Helpful", elem_id="btn-up")
                    down = gr.Button("Wrong or unhelpful", elem_id="btn-down")

        # Bottom row: tutor answer + aircraft intel side by side
        with gr.Row():
            with gr.Column(scale=1):
                gr.HTML(
                    '<div style="font-family:\'JetBrains Mono\',monospace; font-size:10px; font-weight:600; '
                    'color:#4a5a70; text-transform:uppercase; letter-spacing:1.5px; margin-bottom:8px; '
                    'padding-bottom:6px; border-bottom:1px solid #1b2535;">Tutor Response</div>'
                )
                answer = gr.Markdown(elem_id="answer-box")
                with gr.Accordion("Raw detection output (Component A)", open=False):
                    vision_json = gr.JSON(label="Vision output passed to the tutor")

            with gr.Column(scale=1):
                intel_cards = gr.HTML(
                    value='<div style="font-family:\'JetBrains Mono\',monospace; font-size:11px; '
                          'color:#4a5a70; padding:16px;">Run an analysis to see aircraft intel.</div>'
                )

        image_pick.change(on_pick, image_pick, preview, api_name=False)
        run_button.click(
            on_run, [image_pick, question],
            [preview, vision_json, answer, status, intel_cards, request_id],
            api_name=False
        )
        up.click(lambda rid: on_feedback(rid, +1), request_id, None, api_name=False)
        down.click(lambda rid: on_feedback(rid, -1), request_id, None, api_name=False)

        # The /run endpoint used by check.py
        api_input = gr.Textbox(visible=False)
        api_output = gr.JSON(visible=False)
        api_button = gr.Button(visible=False)
        api_button.click(_safe_serve, api_input, api_output, api_name="run")

        gr.Markdown(
            "Images: MAR20 test set (expert-annotated, never used to train the detector). "
            "Facts: the Vauban-IMINT aircraft database, educational use only. No personal data is collected; "
            "do not type any into the question box.",
            elem_id="footer-text"
        )

    with gr.Tab("Monitoring"):
        refresh = gr.Button("Refresh", variant="secondary")
        alert_box = gr.Markdown(elem_id="alert-box")
        summary_table = gr.Dataframe(label="Summary", interactive=False)
        quality_plot = gr.BarPlot(
            x="time", y="value", color="signal",
            x_title="Request time", y_title="Value",
            label="Quality over time", height=300
        )
        drift_table = gr.Dataframe(
            label=f"Drift: PSI of the last {monitor.WINDOW} requests against the reference set",
            interactive=False
        )
        recent_table = gr.Dataframe(label="Recent requests", interactive=False)
        gr.Markdown(f"{LOG_TARGET}", elem_id="footer-text")
        outputs = [alert_box, summary_table, quality_plot, drift_table, recent_table]
        refresh.click(on_refresh, None, outputs, api_name=False)
        demo.load(on_refresh, None, outputs, api_name=False)


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)),
                allowed_paths=[str(vision.ROOT / "eval" / "inputs")],
                css=CUSTOM_CSS, theme=THEME)
