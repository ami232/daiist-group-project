"""Look and feel: theme, stylesheet, header, hero and footer."""

import base64
from functools import lru_cache
from pathlib import Path

import gradio as gr

HERE = Path(__file__).resolve().parent
CSS = (HERE / "style.css").read_text()
# The cards are designed for a light page: keep Gradio in light mode whatever the system says.
FORCE_LIGHT = """() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'light') { url.searchParams.set('__theme', 'light'); window.location.replace(url.href); }
}"""

THEME = gr.themes.Default(
    primary_hue=gr.themes.Color(c50="#eef0ff", c100="#dcdfff", c200="#b9bdff", c300="#8a8ff5", c400="#5257e6",
                                c500="#1414d2", c600="#1010b5", c700="#0e0e96", c800="#0b0b78", c900="#0a0a5c", c950="#06063d"),
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Open Sans"), "Helvetica", "Arial", "sans-serif"],
    radius_size="lg",
).set(body_background_fill="#f3f5fa", block_border_color="#e2e6f0", block_radius="14px", button_large_radius="10px")


@lru_cache
def data_uri(name: str) -> str:
    path = HERE / "assets" / name
    mime = "image/png" if path.suffix == ".png" else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def header(status_pill: str) -> str:
    return f"""<div class="cr-topbar"><img src="{data_uri('united_logo.png')}" alt="United Airlines"/><div class="divider"></div>
<div class="product">Connection Rescue<small>Re-accommodation desk · Chicago O'Hare &amp; Denver</small></div><div class="spacer"></div>{status_pill}</div>
<div class="cr-hero" style="background-image:url('{data_uri('hero_clouds.jpg')}')"><div class="inner">
<div class="eyebrow">Connecting passengers · ORD · DEN</div>
<h1>Rebook them before they land.</h1>
<p>When an inbound flight runs late, a risk model predicts who will miss their connection the moment the plane takes off,
and an AI agent plans the new trip, so the passenger has it before reaching the gate.</p>
<div class="stats">
<div class="stat"><b>€10.0M</b><span>estimated value a year</span></div>
<div class="stat"><b>65 of 84</b><span>misses caught per 1,000 connections</span></div>
<div class="stat"><b>½</b><span>the false alarms of the desk rule</span></div>
<div class="stat"><b>31,400</b><span>connecting passengers a day</span></div>
</div></div></div>"""


def status_pill(missing: list[str]) -> str:
    if missing:
        return f'<span class="cr-pill warn"><span class="dot"></span>Missing: {", ".join(missing)}</span>'
    return '<span class="cr-pill ok"><span class="dot"></span>Live · Gemini agent</span>'


def footer(log_target: str) -> str:
    return f"""<div class="cr-footer"><img src="{data_uri('united_globe.png')}"/>
<span>University project (DAIIST) built on public BTS on-time data. A concept, not affiliated with or endorsed by United Airlines;
the United name and logo belong to United Airlines, Inc.</span><span style="margin-left:auto">{log_target}</span></div>"""
