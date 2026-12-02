"""
The app: an App tab and a Monitoring tab. `uv run python app.py`

Keep the logic in pipeline.py (or your own modules); this file only wires it to
the interface and the logs. Keep `serve()` and the `/run` endpoint: check.py
calls `serve()` locally and `/run` on your deployed app, with one input from
eval/cases.csv (text, or a file path).
"""

import os
import time

import gradio as gr
import pandas as pd

import economics
import env
import logbook
import monitor
import pipeline

env.load_env()
LOG_TARGET = logbook.start()

TITLE = "Solar Triage"
DESCRIPTION = "For maintenance managers of solar plants: upload a photo of a panel and get what is wrong (dirt, shade, damage), the estimated power loss and what to do."


# --- Look and feel -------------------------------------------------------------

EXAMPLES_DIR = "eval/inputs/cases"
EXAMPLES = [  # one photo per kind of answer, for quick demos (all licensed, see SOURCES.md)
    "dirty_Sun_Stage.jpg",
    "clean_Solar_Panels.jpg",
    "Maeder-Photovoltaic_system-Shadows-01ASD.jpg",
    "Solar_panel_damaged_NNHS.agr.jpg",
    "out_of_scope_Solar_Water_Heater_boiler.jpg",
]

# action -> (icon, headline, accent colour)
ACTION_STYLE = {
    "clean": ("🧽", "Clean it now", "#f59e0b"),
    "wait": ("⏳", "Wait for the scheduled cleaning", "#3b82f6"),
    "no_action": ("✅", "No action needed", "#10b981"),
    "technician": ("🛠️", "Send a technician", "#ef4444"),
    "check_shade": ("🌳", "Check the shade", "#8b5cf6"),
    "out_of_scope": ("🚫", "Not a solar panel", "#6b7280"),
    "unavailable": ("⚠️", "Vision model unavailable", "#6b7280"),
}

CSS = """
.gradio-container {max-width: 1180px !important; margin: auto;}
#hero {border-radius: 18px; padding: 28px 32px; color: #fff;
       background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 55%, #f59e0b 140%);}
#hero h1 {margin: 0 0 6px 0; font-size: 2.1em; color: #fff;}
#hero p {margin: 0; opacity: .9; font-size: 1.05em; color: #fff;}
.chips {margin-top: 16px; display: flex; flex-wrap: wrap; gap: 8px; align-items: center;}
.chip {background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25);
       padding: 5px 12px; border-radius: 999px; font-size: .88em; color: #fff;}
.arrow {opacity: .7; color: #fff;}
.card {border-radius: 16px; padding: 22px 24px; border: 1px solid var(--border-color-primary);
       background: var(--background-fill-secondary);}
.decision {border-left: 8px solid var(--accent);}
.decision .head {display: flex; align-items: center; gap: 14px;}
.decision .icon {font-size: 2.4em; line-height: 1;}
.decision .title {font-size: 1.55em; font-weight: 700; color: var(--accent);}
.decision .why {margin-top: 10px; font-size: 1.0em; opacity: .9;}
.badge {display: inline-block; margin-top: 12px; padding: 4px 12px; border-radius: 999px;
        font-size: .85em; font-weight: 600;}
.badge.review {background: rgba(239,68,68,.15); color: #ef4444;}
.badge.auto {background: rgba(16,185,129,.15); color: #10b981;}
.tiles {display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 12px; margin-top: 14px;}
.tile {border-radius: 14px; padding: 14px 16px; border: 1px solid var(--border-color-primary);
       background: var(--background-fill-primary);}
.tile .label {font-size: .78em; text-transform: uppercase; letter-spacing: .05em; opacity: .65;}
.tile .value {font-size: 1.45em; font-weight: 700; margin-top: 4px;}
.tile .sub {font-size: .8em; opacity: .65; margin-top: 2px;}
.bar {position: relative; height: 14px; border-radius: 999px; margin: 22px 0 6px 0;
      background: linear-gradient(90deg, #10b981 0%, #f59e0b 35%, #ef4444 100%); opacity: .9;}
.bar .range {position: absolute; top: -4px; height: 22px; border-radius: 6px;
             background: rgba(15,23,42,.25); border: 2px solid rgba(15,23,42,.55);}
.bar .dot {position: absolute; top: -6px; width: 6px; height: 26px; border-radius: 3px; background: #0f172a;}
.bar .thr {position: absolute; top: -10px; height: 34px; border-left: 2px dashed var(--body-text-color);}
.barlegend {position: relative; display: flex; justify-content: space-between; font-size: .78em; opacity: .75; padding-bottom: 18px;}
.barlegend .thrlabel {position: absolute; top: 16px; transform: translateX(-6px); white-space: nowrap; font-weight: 600;}
.placeholder {text-align: center; padding: 48px 20px; opacity: .6;}
.placeholder .big {font-size: 3em;}
#run-btn {font-size: 1.1em; min-height: 52px;}
.alert-ok {border-left: 8px solid #10b981;}
.alert-bad {border-left: 8px solid #ef4444;}
.alert-wait {border-left: 8px solid #6b7280;}
footer {display: none !important;}
"""

HERO = f"""
<div id="hero">
  <h1>☀️ {TITLE}</h1>
  <p>{DESCRIPTION}</p>
  <div class="chips">
    <span class="chip">📷 Photo</span><span class="arrow">→</span>
    <span class="chip">👁️ Gemini vision · what is wrong</span><span class="arrow">→</span>
    <span class="chip">📈 Ridge regression · % power lost</span><span class="arrow">→</span>
    <span class="chip">💶 Decision in euros</span>
  </div>
</div>
"""

PLACEHOLDER = """
<div class="card placeholder"><div class="big">🔆</div>
<div>Upload a photo of a panel (or pick an example) and press <b>Analyse panel</b>.</div></div>
"""

THRESHOLD_PCT = round(economics.CLEAN_IF_LOSS_ABOVE * 100, 1)


def _tile(label: str, value: str, sub: str = "") -> str:
    return f'<div class="tile"><div class="label">{label}</div><div class="value">{value}</div><div class="sub">{sub}</div></div>'


def result_card(record: dict) -> str:
    """The answer a maintenance manager reads: what to do, why, and how sure we are."""
    out = record["outputs"]
    icon, headline, colour = ACTION_STYLE.get(out["action"], ("•", out["action"], "#6b7280"))
    badge = ('<span class="badge review">👤 Sent to a person for review</span>' if record["review"]
             else '<span class="badge auto">⚡ Handled automatically</span>')
    html = (f'<div class="card decision" style="--accent:{colour}"><div class="head">'
            f'<span class="icon">{icon}</span><span class="title">{headline}</span></div>'
            f'<div class="why">{out["decision"]}</div>{badge}')

    c1, c2 = out.get("component_1") or {}, out.get("component_2") or {}
    if isinstance(c2, dict) and c2.get("loss_pct") is not None:
        loss = float(c2["loss_pct"])
        low, high = (c2.get("loss_range_pct") or [loss, loss])
        clip = lambda v: min(max(float(v), 0.0), 100.0)  # noqa: E731
        html += (f'<div class="bar"><div class="range" style="left:{clip(low)}%;width:{clip(high) - clip(low)}%"></div>'
                 f'<div class="thr" style="left:{THRESHOLD_PCT}%"></div>'
                 f'<div class="dot" style="left:calc({clip(loss)}% - 3px)"></div></div>'
                 f'<div class="barlegend"><span>0% loss</span><span>100%</span>'
                 f'<span class="thrlabel" style="left:{THRESHOLD_PCT}%">↑ cleaning pays off above {THRESHOLD_PCT}%</span></div>')
    html += '<div class="tiles">'
    if isinstance(c2, dict) and c2.get("loss_pct") is not None:
        low, high = c2.get("loss_range_pct") or ["-", "-"]
        html += _tile("Estimated power loss", f'{c2["loss_pct"]}%', f"likely {low}–{high}%")
    if isinstance(c1, dict) and c1.get("label"):
        votes = c1.get("votes") or []
        agree = sum(v == c1["label"] for v in votes) if votes else "-"
        html += _tile("Gemini sees", str(c1["label"]).replace("_", " "), f"{agree}/{len(votes) or 3} answers agree")
        if c1.get("covered_fraction") is not None:
            html += _tile("Area covered", f'{float(c1["covered_fraction"]):.0%}', f'{c1.get("n_spots", "-")} spot{"" if c1.get("n_spots") == 1 else "s"}, {str(c1.get("spread", "-")).replace("_", " ")}')
    html += _tile("Cost", f'€{record["cost_eur"]:.4f}', "per photo (paid price)")
    html += _tile("Latency", f'{record["latency_s"]:.1f} s', "3 Gemini calls + model")
    return html + "</div></div>"


def kpi_tiles(logs: pd.DataFrame) -> str:
    if logs.empty:
        return '<div class="tiles">' + _tile("Requests", "0") + "</div>"
    rated = logs["feedback"].dropna().astype(float)
    return ('<div class="tiles">'
            + _tile("Requests", str(len(logs)))
            + _tile("Sent to review", f"{logs['review'].mean():.0%}")
            + _tile("Median latency", f"{logs['latency_s'].median():.1f} s")
            + _tile("Total cost", f"€{logs['cost_eur'].sum():.3f}")
            + _tile("👎 share", f"{(rated < 0).mean():.0%}" if len(rated) else "–", f"{len(rated)} rated")
            + "</div>")


def serve(raw_input: str, irradiance: float | None = None, hour: float | None = None) -> dict:
    """Run one request through the pipeline, log it, and return the logged record."""
    started = time.perf_counter()
    result = pipeline.run(raw_input, irradiance=irradiance, hour=hour)
    return logbook.log_request(result | {"latency_s": round(time.perf_counter() - started, 3)})


# --- App tab -----------------------------------------------------------------

def on_run(raw_input, irradiance=None, hour=None):
    if raw_input is None or not str(raw_input).strip():
        raise gr.Error("Upload a photo of a solar panel first.")
    # Gradio shows an empty Number box as 0. Irradiance 0 or midnight makes no sense for a
    # daytime panel photo, so 0 means "not given" and the model uses its defaults.
    irradiance = irradiance or None
    hour = hour or None
    record = serve(raw_input, irradiance=irradiance, hour=hour)
    outputs = record["outputs"]
    return (
        outputs["component_1"],
        outputs["component_2"],
        result_card(record),
        record["id"],
    )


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
        alert_text, kind = "No reference set yet: run <code>uv run python main.py reference</code> and commit <code>monitoring/</code>.", "alert-wait"
    elif fired:
        alert_text, kind = "<b>🚨 Alerts</b><ul>" + "".join(f"<li>{m}</li>" for m in fired) + "</ul>", "alert-bad"
    else:
        alert_text, kind = "<b>✅ No alerts</b>", "alert-ok"
    if reference is not None and len(logs) >= monitor.MIN_WINDOW:
        drift_table = monitor.drift(reference, monitor.live_features(logs))
    else:
        # With fewer requests the chance-level PSI is huge (threshold ~8 with 1 request),
        # so the check stays off instead of showing a meaningless threshold.
        drift_table = pd.DataFrame(columns=["feature", "psi", "threshold", "alert"])
        alert_text += (f"<br>Drift check starts after {monitor.MIN_WINDOW} requests "
                       f"(now {len(logs)}).")
    alert_html = f'<div class="card {kind}">{alert_text}</div>'
    return kpi_tiles(logs), alert_html, monitor.summary(logs), monitor.quality(logs), drift_table


# Gradio keeps a temporary copy of each uploaded photo on the server's disk:
# delete copies older than 1 hour, every hour. The logs never store the photo.
with gr.Blocks(title=TITLE, delete_cache=(3600, 3600)) as demo:
    gr.HTML(HERO)
    if missing := env.missing():
        gr.Markdown(f"⚠️ **Missing environment variables:** {', '.join(missing)}. See SETUP.md.")

    with gr.Tab("🔍 Analyse a panel"):
        request_id = gr.State("")
        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                raw_input = gr.Image(type="filepath", label="Photo of the solar panel", height=320)
                with gr.Accordion("Optional: conditions when the photo was taken", open=False):
                    gr.Markdown("Leave empty if you don't know: the model then assumes irradiance 0.5 at 12:00.")
                    with gr.Row():
                        irradiance = gr.Number(value=None, minimum=0, maximum=1, label="Irradiance (0–1, 1 = strongest sun)")
                        hour = gr.Number(value=None, minimum=0, maximum=24, label="Hour (0–24)")
                run_button = gr.Button("☀️ Analyse panel", variant="primary", elem_id="run-btn")
                gr.Examples(
                    examples=[os.path.join(EXAMPLES_DIR, name) for name in EXAMPLES
                              if os.path.exists(os.path.join(EXAMPLES_DIR, name))],
                    inputs=raw_input, label="Try an example", examples_per_page=5,
                )
            with gr.Column(scale=6):
                decision = gr.HTML(PLACEHOLDER)
                with gr.Row():
                    up = gr.Button("👍 Useful", size="sm")
                    down = gr.Button("👎 Wrong", size="sm")
                with gr.Accordion("Technical details: raw output of each component", open=False):
                    out_a = gr.JSON(label="Component 1 · vision (Gemini)")
                    out_b = gr.JSON(label="Component 2 · estimated power loss (ridge regression)")
        api_button = gr.Button(visible=False)  # keeps /run photo-only for check.py
        run_outputs = [out_a, out_b, decision, request_id]
        run_button.click(on_run, [raw_input, irradiance, hour], run_outputs, api_name=False)
        api_button.click(on_run, raw_input, run_outputs, api_name="run")
        up.click(lambda rid: on_feedback(rid, +1), request_id, None, api_name=False)
        down.click(lambda rid: on_feedback(rid, -1), request_id, None, api_name=False)

    with gr.Tab("📊 Monitoring"):
        with gr.Row():
            gr.Markdown("Every request is logged. These signals tell us when the product stops behaving as in testing.")
            refresh = gr.Button("🔄 Refresh", size="sm", scale=0)
        kpis = gr.HTML()
        alert_box = gr.HTML()
        quality_plot = gr.LinePlot(x="time", y="value", color="signal", label="Quality over time", height=300)
        with gr.Row():
            summary_table = gr.Dataframe(label="Summary", interactive=False)
            drift_table = gr.Dataframe(label=f"Drift: PSI of the last {monitor.WINDOW} requests vs the reference set", interactive=False)
        gr.Markdown(f"<small>{LOG_TARGET}</small>")
        outputs = [kpis, alert_box, summary_table, quality_plot, drift_table]
        refresh.click(on_refresh, None, outputs, api_name=False)
        demo.load(on_refresh, None, outputs, api_name=False)


if __name__ == "__main__":
    # Render gives the port in $PORT; locally it is 7860.
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)),
                theme=gr.themes.Soft(primary_hue="amber", secondary_hue="blue", font=[gr.themes.GoogleFont("Inter"), "sans-serif"]),
                css=CSS)
