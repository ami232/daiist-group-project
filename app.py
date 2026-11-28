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

import env
import logbook
import monitor
import pipeline

env.load_env()
LOG_TARGET = logbook.start()

TITLE = "Maintenance Triage"
DESCRIPTION = "Screen a machine reading and get a suggested queue for the maintenance planner."


def serve(raw_input: str) -> dict:
    """Run one request through the pipeline, log it, and return the logged record."""
    started = time.perf_counter()
    result = pipeline.run(raw_input)
    return logbook.log_request(result | {"latency_s": round(time.perf_counter() - started, 3)})


# --- App tab -----------------------------------------------------------------

def on_run(raw_input):
    if raw_input is None or not str(raw_input).strip():
        raise gr.Error("Give me an input first.")
    record = serve(raw_input)
    outputs = record["outputs"]
    route = outputs["component_b"]
    if route["action"] == "out_of_scope":
        status = "**Check the input.**"
    elif route["status"] != "agent":
        status = "**Manual review suggested.** The Gemini agent could not complete the request."
    elif record["review"]:
        status = "**Planner review suggested.**"
    else:
        status = "**Routine monitoring suggested.**"
    return (
        outputs["component_a"],
        route["reply"],
        f"{status}  Latency {record['latency_s']} s, cost €{record['cost_eur']:.4f}.",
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
    notices = []
    drift_table = None
    if reference is None:
        notices.append("Drift monitoring needs a reference set.")
    elif len(logs) < monitor.MIN_WINDOW:
        notices.append(
            f"Drift monitoring needs {monitor.MIN_WINDOW} requests. "
            f"{len(logs)} recorded so far."
        )
    else:
        drift_table = monitor.drift(reference, monitor.live_features(logs))
    if fired:
        notices.append("### 🚨 Alerts\n" + "\n".join(f"- {message}" for message in fired))
    elif not notices:
        notices.append("### ✅ No alerts")
    return "\n\n".join(notices), monitor.summary(logs), monitor.quality(logs), drift_table


with gr.Blocks(title=TITLE) as demo:
    gr.Markdown(f"# {TITLE}\n{DESCRIPTION}")
    if missing := env.missing():
        gr.Markdown(f"⚠️ **Missing environment variables:** {', '.join(missing)}. See SETUP.md.")

    with gr.Tab("App"):
        request_id = gr.State("")
        raw_input = gr.Textbox(
            label="Machine readings",
            info="Enter six comma-separated fields: variant (L, M or H), air temperature (K), "
                 "process temperature (K), speed (rpm), torque (Nm), and tool wear (min). "
                 "Optionally add no_history, recent_service, or repeat_alert as a seventh field.",
        )
        run_button = gr.Button("Assess reading", variant="primary")
        with gr.Row():
            out_a = gr.JSON(label="Model assessment")
            out_b = gr.Textbox(label="Suggested queue", lines=2)
        status = gr.Markdown()
        with gr.Row():
            up = gr.Button("👍")
            down = gr.Button("👎")
        run_button.click(on_run, raw_input, [out_a, out_b, status, request_id], api_name="run")
        up.click(lambda rid: on_feedback(rid, +1), request_id, None, api_name=False)
        down.click(lambda rid: on_feedback(rid, -1), request_id, None, api_name=False)

    with gr.Tab("Monitoring"):
        refresh = gr.Button("Refresh")
        alert_box = gr.Markdown()
        summary_table = gr.Dataframe(label="Summary", interactive=False)
        quality_plot = gr.LinePlot(x="time", y="value", color="signal", label="Quality over time", height=300)
        drift_table = gr.Dataframe(label=f"Drift: PSI of the last {monitor.WINDOW} requests against the reference set", interactive=False)
        gr.Markdown(f"<small>{LOG_TARGET}</small>")
        outputs = [alert_box, summary_table, quality_plot, drift_table]
        refresh.click(on_refresh, None, outputs, api_name=False)
        demo.load(on_refresh, None, outputs, api_name=False)


if __name__ == "__main__":
    # Render gives the port in $PORT; locally it is 7860.
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
