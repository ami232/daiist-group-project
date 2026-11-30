"""
The app: an App tab and a Monitoring tab. `uv run python app.py`

Keep the logic in pipeline.py (or your own modules); this file only wires it to
the interface and the logs. Keep `serve()` and the `/run` endpoint: check.py
calls `serve()` locally and `/run` on your deployed app, with one input from
eval/cases.csv (text, or a file path).
"""

import html
import os
import time

import gradio as gr

import bandit
import env
import logbook
import monitor
import pipeline

env.load_env()
LOG_TARGET = logbook.start()

TITLE = "Damage Claim Triage"
DESCRIPTION = (
    "For claims agents: upload the customer's photo of the damaged parcel and their message, "
    "and get a drafted decision (approve / deny / escalate) with a reply. Uncertain or "
    "high-value claims are sent to a person."
)


def serve(raw_input: str, claim_value_eur: float | None = None) -> dict:
    """Run one request through the pipeline, log it, and return the logged record.

    `raw_input` is one string: a photo path, `photo path | claim text`, or text only
    (the convention of pipeline.py and eval/cases.csv). check.py calls this directly.
    """
    started = time.perf_counter()
    # RL bonus (bandit.py): pick the reply style from the policy learnt from 👍/👎.
    choice = bandit.choose(bandit.current_policy(logbook.load)) if bandit.enabled() else None
    result = pipeline.run(raw_input, claim_value_eur=claim_value_eur, style=choice["arm"] if choice else None)
    extra = {"bandit": choice} if choice else {}
    return logbook.log_request(result | extra | {"latency_s": round(time.perf_counter() - started, 3)})


# --- App tab -----------------------------------------------------------------

DECISION_STYLE = {
    "approve": ("Approve", "ok"),
    "deny": ("Deny", "bad"),
    "escalate": ("Escalate", "warn"),
}


def _chip(label: str, value: str) -> str:
    return f'<div class="chip"><span>{html.escape(label)}</span><b>{html.escape(value)}</b></div>'


def _decision_card(record: dict) -> str:
    a, b = record["outputs"]["component_a"], record["outputs"]["component_b"]
    word, tone = DECISION_STYLE.get(b["decision"], (b["decision"].title(), "warn"))
    if record["review"]:
        routing = '<div class="routing warn">Sent to a person for review</div>'
    else:
        routing = '<div class="routing ok">Handled automatically</div>'
    confidence = float(a.get("confidence") or 0.0)
    chips = [
        _chip("Vision", str(a.get("label", "—")).replace("_", " ")),
        _chip("Confidence", f"{confidence:.0%}"),
    ]
    if a.get("seen"):
        chips.append(_chip("Photo shows", a["seen"]))
    if a.get("damage_type") and a["damage_type"] != "none":
        chips.append(_chip("Damage", a["damage_type"]))
    if a.get("severity") and a["severity"] != "none":
        chips.append(_chip("Severity", a["severity"]))
    return f"""
<div class="card">
  <div class="card-head">
    <div>
      <div class="eyebrow">Recommended decision</div>
      <div class="decision {tone}">{html.escape(word)}</div>
    </div>
    {routing}
  </div>
  <p class="reason">{html.escape(b.get("reason", ""))}</p>
  <div class="chips">{"".join(chips)}</div>
</div>"""


def _present(record: dict) -> tuple:
    meta = f"Latency {record['latency_s']} s · cost €{record['cost_eur']:.4f} · request {record['id']}"
    if choice := record.get("bandit"):
        meta += f" · reply style *{choice['arm']}*{' (exploring)' if choice['explored'] else ''}"
    return (
        record["outputs"]["component_a"],
        _decision_card(record),
        record["outputs"]["component_b"]["reply"],
        f"<small>{meta}</small>",
        record["id"],
    )


def on_run(photo, claim, value):
    if photo is None and not str(claim or "").strip():
        raise gr.Error("Upload a photo of the parcel (and ideally the customer's message) first.")
    combined = f"{photo} | {claim or ''}" if photo else str(claim)
    return _present(serve(combined, claim_value_eur=float(value) if value else None))


def on_run_api(raw_input):
    """The /run endpoint check.py calls, with one input string from eval/cases.csv."""
    if raw_input is None or not str(raw_input).strip():
        raise gr.Error("Give me an input first.")
    return serve(str(raw_input))


def on_feedback(request_id, value):
    if not request_id:
        gr.Warning("Run a request first.")
        return
    logbook.log_feedback(request_id, value)
    bandit.invalidate()  # the next request uses the updated policy
    gr.Info("Thanks for the feedback.")


# --- Monitoring tab ----------------------------------------------------------

def on_refresh():
    logs = logbook.load()
    reference = monitor.load_reference()
    fired = monitor.alerts(logs, reference) if not logs.empty else []
    if reference is None:
        alert_text = "No reference set yet: run `uv run python main.py reference` and commit `monitoring/`."
    elif fired:
        alert_text = "### 🚨 Alerts\n" + "\n".join(f"- {message}" for message in fired)
    else:
        alert_text = "### ✅ No alerts"
    if reference is not None and len(logs) >= monitor.MIN_WINDOW:
        drift_table = monitor.drift(reference, monitor.live_features(logs))
    else:
        drift_table = monitor.drift(reference, reference.head(0)) if reference is not None else None
    live = monitor.live_features(logs) if not logs.empty else None
    features_table = monitor.feature_comparison(reference, live) if reference is not None else None
    return (alert_text, monitor.summary(logs), monitor.quality(logs), drift_table, features_table,
            monitor.decision_mix(logs), bandit.table(logs))


EMPTY_CARD = """
<div class="card empty">
  <div class="eyebrow">Recommended decision</div>
  <p>Upload the customer's photo and message, then click <b>Assess claim</b>.</p>
</div>"""

THEME = gr.themes.Soft(
    primary_hue="indigo",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
).set(block_radius="12px", button_large_radius="10px")

CSS = """
.gradio-container { max-width: 1180px !important; margin: 0 auto; }
#hero { padding: 28px 32px; border-radius: 16px; margin-bottom: 8px;
        background: linear-gradient(135deg, #312e81 0%, #4f46e5 60%, #6366f1 100%); color: #fff; }
#hero h1 { margin: 0 0 6px; font-size: 28px; font-weight: 700; color: #fff; letter-spacing: -0.01em; }
#hero p { margin: 0; max-width: 760px; opacity: .9; font-size: 15px; line-height: 1.5; color: #fff; }
#hero .tag { display: inline-block; font-size: 11px; font-weight: 600; letter-spacing: .08em;
             text-transform: uppercase; opacity: .75; margin-bottom: 10px; color: #fff; }
.card { border: 1px solid var(--border-color-primary); border-radius: 14px; padding: 20px 22px;
        background: var(--background-fill-primary); }
.card.empty { color: var(--body-text-color-subdued); }
.card-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; }
.eyebrow { font-size: 11px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase;
           color: var(--body-text-color-subdued); margin-bottom: 4px; }
.decision { font-size: 30px; font-weight: 700; letter-spacing: -0.01em; }
.decision.ok { color: #059669; } .decision.bad { color: #dc2626; } .decision.warn { color: #d97706; }
.routing { font-size: 13px; font-weight: 600; padding: 6px 12px; border-radius: 999px; white-space: nowrap; }
.routing.ok { background: rgba(5,150,105,.12); color: #059669; }
.routing.warn { background: rgba(217,119,6,.14); color: #b45309; }
.reason { margin: 12px 0 16px; line-height: 1.55; }
.chips { display: flex; flex-wrap: wrap; gap: 8px; }
.chip { display: flex; gap: 6px; font-size: 13px; padding: 6px 10px; border-radius: 8px;
        background: var(--background-fill-secondary); border: 1px solid var(--border-color-primary); }
.chip span { color: var(--body-text-color-subdued); } .chip b { text-transform: capitalize; }
#footer { text-align: center; font-size: 12px; color: var(--body-text-color-subdued); margin-top: 12px; }
footer { display: none !important; }
"""

with gr.Blocks(title=TITLE) as demo:
    gr.HTML(f'<div id="hero"><div class="tag">Claims operations · AI assistant</div>'
            f'<h1>{TITLE}</h1><p>{DESCRIPTION}</p></div>')
    if missing := env.missing():
        gr.Markdown(f"⚠️ **Missing environment variables:** {', '.join(missing)}. See SETUP.md.")

    with gr.Tab("Assess a claim"):
        request_id = gr.State("")
        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                gr.Markdown("### Claim details")
                photo = gr.Image(label="Photo of the parcel", type="filepath", height=280)
                claim = gr.Textbox(label="Customer's message", lines=4,
                                   placeholder="e.g. The box arrived crushed and the mug inside is broken.")
                value = gr.Number(label="Order value (€, optional)", value=None, precision=2)
                run_button = gr.Button("Assess claim", variant="primary", size="lg")
            with gr.Column(scale=6):
                gr.Markdown("### Assessment")
                out_decision = gr.HTML(EMPTY_CARD)
                out_reply = gr.Textbox(label="Drafted reply to the customer", lines=6, buttons=["copy"])
                status = gr.Markdown()
                with gr.Row():
                    up = gr.Button("👍  Good decision", size="sm")
                    down = gr.Button("👎  Needs correction", size="sm")
                with gr.Accordion("Technical details: vision model output", open=False):
                    out_a = gr.JSON(label=None)
        run_button.click(on_run, [photo, claim, value],
                         [out_a, out_decision, out_reply, status, request_id], api_name=False)
        up.click(lambda rid: on_feedback(rid, +1), request_id, None, api_name=False)
        down.click(lambda rid: on_feedback(rid, -1), request_id, None, api_name=False)

        # The /run endpoint for check.py: one input string, the whole logged record back.
        # The row is invisible but the endpoint is real.
        with gr.Row(visible=False):
            api_in = gr.Textbox()
            api_out = gr.JSON()
            api_button = gr.Button()
            api_button.click(on_run_api, api_in, api_out, api_name="run")

    with gr.Tab("Monitoring"):
        refresh = gr.Button("Refresh", size="sm")
        alert_box = gr.Markdown()
        summary_table = gr.Dataframe(label="Summary", interactive=False)
        quality_plot = gr.LinePlot(x="time", y="value", color="signal", label="Quality over time", height=300)
        drift_table = gr.Dataframe(label=f"Drift: PSI of the last {monitor.WINDOW} requests against the reference set", interactive=False)
        features_table = gr.Dataframe(label="Input features: reference set vs recent requests (mean and percentiles)", interactive=False)
        mix_plot = gr.BarPlot(x="decision", y="share", color="period", label="Decisions: all time vs recent requests", height=250)
        gr.Markdown("### Reply-style bandit (RL bonus)\nWhich reply style the app is learning to prefer from 👍/👎. "
                    "`simulated n` is the down-weighted warm-up; `real ratings` come from this app's logs.")
        bandit_table = gr.Dataframe(interactive=False)
        gr.Markdown(f"<small>{LOG_TARGET}</small>")
        outputs = [alert_box, summary_table, quality_plot, drift_table, features_table, mix_plot, bandit_table]
        refresh.click(on_refresh, None, outputs, api_name=False)
        demo.load(on_refresh, None, outputs, api_name=False)

    gr.HTML('<div id="footer">Decisions are drafts for a claims agent to confirm. '
            'Uncertain or high-value claims are always routed to a person.</div>')


if __name__ == "__main__":
    # Render gives the port in $PORT; locally it is 7860.
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)),
                theme=THEME, css=CSS)
