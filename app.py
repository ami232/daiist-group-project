"""
The app: an App tab and a Monitoring tab. `uv run python app.py`

Keep the logic in pipeline.py (or your own modules); this file only wires it to
the interface and the logs. Keep `serve()` and the `/run` endpoint: check.py
calls `serve()` locally and `/run` on your deployed app, with one input from
eval/cases.csv (text, or a file path).
"""

import os
import time
from pathlib import Path

import gradio as gr

import env
import llm
import logbook
import monitor
import pipeline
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
    "answered": "✅ Answered from the database.",
    "not_in_database": "📚 The database does not have this: passed to an instructor.",
    "out_of_scope": "🚫 Outside what this tutor answers.",
}


def on_pick(path):
    return str(vision.ROOT / path) if path else None


def on_run(path, question):
    if not path:
        raise gr.Error("Pick an image first.")
    question = (question or "").strip() or pipeline.DEFAULT_QUESTION
    record = _safe_serve(f"{path} | {question}")
    out = record["outputs"]
    agent = out["agent"]
    answer = agent["answer"] + (f"\n\n*Sources: {', '.join(agent['sources'])}*" if agent["sources"] else "")
    status = STATUS_TEXT.get(agent["status"], agent["status"])
    if record["review"]:
        status += "  \n⚠️ **Flagged for instructor review:** " + "; ".join(out["review_reasons"]) + "."
    status += f"  \n<small>Latency {record['latency_s']} s · {record['tokens']} tokens · €{record['cost_eur']:.6f}</small>"
    return vision.annotated(path), out["vision"], answer, status, record["id"]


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
        alert_text = "### 🚨 Alerts\n" + "\n".join(f"- {message}" for message in fired)
    else:
        alert_text = "### ✅ No alerts"
    if reference is not None and len(logs) >= monitor.MIN_WINDOW:
        drift_table = monitor.drift(reference, monitor.live_features(logs))
    else:
        drift_table = monitor.drift(reference, reference.head(0)) if reference is not None else None
    return alert_text, monitor.summary(logs), monitor.quality(logs), drift_table, monitor.recent(logs)


with gr.Blocks(title=TITLE) as demo:
    gr.Markdown(f"# {TITLE}\n{DESCRIPTION}")
    if missing := env.missing():
        gr.Markdown(f"⚠️ **Missing environment variables:** {', '.join(missing)}. See SETUP.md.")

    with gr.Tab("App"):
        request_id = gr.State("")
        with gr.Row():
            with gr.Column():
                image_pick = gr.Dropdown(CHOICES, value=IMAGES[0], label="Satellite image (MAR20 test set)")
                preview = gr.Image(value=on_pick(IMAGES[0]), label="Image: detections appear after you ask",
                                   type="filepath", interactive=False, height=420)
            with gr.Column():
                question = gr.Textbox(label="Your question", value=EXAMPLE_QUESTIONS[0], lines=2)
                gr.Examples([[q] for q in EXAMPLE_QUESTIONS], [question], label="Example questions")
                run_button = gr.Button("Ask", variant="primary")
                answer = gr.Markdown(label="Tutor's answer")
                status = gr.Markdown()
                with gr.Row():
                    up = gr.Button("👍 Helpful")
                    down = gr.Button("👎 Wrong or unhelpful")
                with gr.Accordion("What the detector saw (component A)", open=False):
                    vision_json = gr.JSON(label="Vision output passed to the tutor")
        image_pick.change(on_pick, image_pick, preview, api_name=False)
        run_button.click(on_run, [image_pick, question], [preview, vision_json, answer, status, request_id],
                         api_name=False)
        up.click(lambda rid: on_feedback(rid, +1), request_id, None, api_name=False)
        down.click(lambda rid: on_feedback(rid, -1), request_id, None, api_name=False)

        # The /run endpoint used by check.py: one text input, "<image path> | <question>".
        api_input = gr.Textbox(visible=False)
        api_output = gr.JSON(visible=False)
        api_button = gr.Button(visible=False)
        api_button.click(_safe_serve, api_input, api_output, api_name="run")

        gr.Markdown(
            "<small>Images: MAR20 test set (expert-annotated, never used to train the detector). "
            "Facts: the Vauban-IMINT aircraft database, educational use only. No personal data is collected; "
            "do not type any into the question box.</small>"
        )

    with gr.Tab("Monitoring"):
        refresh = gr.Button("Refresh")
        alert_box = gr.Markdown()
        summary_table = gr.Dataframe(label="Summary", interactive=False)
        quality_plot = gr.LinePlot(x="time", y="value", color="signal", label="Quality over time", height=300)
        drift_table = gr.Dataframe(label=f"Drift: PSI of the last {monitor.WINDOW} requests against the reference set", interactive=False)
        recent_table = gr.Dataframe(label="Last 20 requests", interactive=False)
        gr.Markdown(f"<small>{LOG_TARGET}</small>")
        outputs = [alert_box, summary_table, quality_plot, drift_table, recent_table]
        refresh.click(on_refresh, None, outputs, api_name=False)
        demo.load(on_refresh, None, outputs, api_name=False)


if __name__ == "__main__":
    # Render gives the port in $PORT; locally it is 7860.
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)),
                allowed_paths=[str(vision.ROOT / "eval" / "inputs")])
