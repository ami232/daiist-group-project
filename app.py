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
import maintenance_model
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
# Display code only: the guidance text, the result card and the fallback banner.
# Nothing here changes what is run or logged; that is serve() above.

FORMAT_LINE = "variant, air temperature (K), process temperature (K), speed (rpm), torque (Nm), tool wear (min)"
FORMAT_EXAMPLE = "M, 298.1, 308.6, 1551, 42.8, 0"  # shows the format only; not one of the demo cases

# (field, unit, what it is, index into the model's supported ranges or None)
FIELDS = [
    ("Product variant", "L, M or H", "Quality variant of the product being machined: L (low), M (medium) or H (high).", None),
    ("Air temperature", "K (kelvin)", "Air temperature around the machine.", 0),
    ("Process temperature", "K (kelvin)", "Temperature of the machining process.", 1),
    ("Rotational speed", "rpm", "Spindle speed, in revolutions per minute.", 2),
    ("Torque", "Nm", "Torque in newton-metres.", 3),
    ("Tool wear", "min", "Minutes the tool has already been in use.", 4),
]
READING_NAMES = [("air temperature", "K"), ("process temperature", "K"), ("speed", "rpm"), ("torque", "Nm"), ("tool wear", "min")]

CONTEXTS = [
    ("no_history", "nothing is known about the machine's recent history (the default when you leave the field out)"),
    ("recent_service", "the machine was serviced recently: the agent leans toward the least urgent queue the score allows"),
    ("repeat_alert", "the machine has raised repeated alerts: the agent leans toward a more urgent queue"),
]

# action -> (icon, title, what it means for the planner)
QUEUES = {
    "monitor": ("🟢", "Routine monitoring", "Nothing stands out: keep the machine in the routine monitoring queue."),
    "review": ("🟡", "Planner review", "The maintenance planner should inspect this reading."),
    "priority_review": ("🔴", "Priority review", "The maintenance planner should look at this reading first."),
    "data_review": ("🛠️", "Sensor data check", "The readings are outside the range the model was built on: check the sensor data before trusting any score or routing."),
}


def _model_ranges():
    """The (low, high) range the fault model was fitted on for the five readings, or None."""
    try:
        return maintenance_model.load_tree()["ranges"]
    except Exception:  # noqa: BLE001 - the guide still works without the ranges
        return None


def _input_guide() -> str:
    ranges = _model_ranges()
    rows = ["| # | Field | Unit | Range the model knows | What it is |", "|---|---|---|---|---|"]
    for number, (field, unit, meaning, index) in enumerate(FIELDS, start=1):
        if index is not None and ranges:
            low, high = ranges[index]
            known = f"{low:g} to {high:g}"
        else:
            known = "-"
        rows.append(f"| {number} | {field} | {unit} | {known} | {meaning} |")
    contexts = "\n".join(f"- `{name}`: {meaning}" for name, meaning in CONTEXTS)
    return (
        f"Type **six values separated by commas**, in this order:\n\n`{FORMAT_LINE}`\n\n"
        + "\n".join(rows)
        + f"\n\nExample of the format: `{FORMAT_EXAMPLE}`\n\n"
        "**Optional 7th field**, the maintenance context of the machine:\n\n"
        f"{contexts}\n\n"
        "**Common mistakes:** temperatures in °C instead of kelvin (K = °C + 273.15); a decimal comma "
        "instead of a decimal point (commas separate the fields); a missing or extra field. "
        "Readings outside the ranges above are still accepted, but they are sent to a sensor data check."
    )


def _queue_guide() -> str:
    rows = ["| Queue | What it means | When you see it |", "|---|---|---|"]
    when = {
        "monitor": "Low fault score and no sign of trouble.",
        "review": "Middling score, or the agent leans cautious. Also the default when Gemini fails (see below).",
        "priority_review": "High fault score: it goes ahead of the other queues.",
        "data_review": "A reading is outside the model's range. This is the only queue allowed in that case.",
    }
    for action, (icon, title, meaning) in QUEUES.items():
        rows.append(f"| {icon} **{title}** | {meaning} | {when[action]} |")
    return (
        "The fault model gives each reading a **score** (higher means look sooner; it is a ranking signal, "
        "**not** a probability of failure). The score decides which queues are allowed, and the **Gemini agent** "
        "picks one of them, also taking the maintenance context into account. The app only *suggests* a queue: "
        "a person decides.\n\n"
        + "\n".join(rows)
        + "\n\n**⚠️ Manual review (fallback).** If Gemini cannot answer (no key, quota used up, no connection, "
        "invalid answer), the app says so in a warning above the result and defaults to *Planner review*. "
        "That default ignores the score, so read the score before acting."
    )


def _parse(raw):
    """(values, context) for a valid input, else (None, None). Same parser as the pipeline."""
    try:
        return maintenance_model.parse_readings(str(raw))
    except ValueError:
        return None, None


def _out_of_range(values) -> list[str]:
    ranges = _model_ranges()
    if not values or not ranges:
        return []
    issues = []
    for (name, unit), value, (low, high) in zip(READING_NAMES, values[:5], ranges):
        if value < low:
            issues.append(f"{name} {value:g} {unit} is below {low:g}")
        elif value > high:
            issues.append(f"{name} {value:g} {unit} is above {high:g}")
    return issues


def _unit_hint(values) -> str:
    """A hint for the two slips that still parse: °C instead of K, and a decimal comma that shifted the fields."""
    if not values:
        return ""
    air, process = values[0], values[1]
    if air < 200 and process < 200:
        return "Both temperatures look like °C. Enter them in kelvin (K = °C + 273.15)."
    if air < 200 or process < 200:
        return (
            "One temperature is far too small. If you typed a decimal comma (298,1), it counts as two "
            "fields and every reading after it shifts: use a decimal point."
        )
    return ""


def _fallback_reason(status: str) -> str:
    if status == "missing_key":
        return "No Gemini API key is set on this server (`GEMINI_API_KEY`)."
    if status == "agent_unavailable":
        return "Gemini could not be reached: network error or timeout."
    if status == "invalid_tool_call":
        return "Gemini answered, but not with a valid queue choice."
    if status.startswith("api_http_"):
        code = status.removeprefix("api_http_")
        if code == "429":
            return "Gemini refused the request: the rate limit or daily quota is used up (HTTP 429)."
        if code in {"400", "401", "403"}:
            return f"Gemini rejected the request (HTTP {code}): the API key is probably invalid or has no access."
        if code.startswith("5"):
            return f"Gemini had a server error (HTTP {code})."
        return f"Gemini returned an error (HTTP {code})."
    return f"The agent returned an unexpected status (`{status}`)."


def _score_line(assessment: dict) -> str:
    score = assessment.get("fault_score")
    if score is None:
        return ""
    return f"**Fault score {score:.3f}.** A ranking signal from the model (higher means look sooner), not a probability of failure."


def describe(record: dict, raw_input) -> tuple[str, str]:
    """The text for the 'Suggested queue' box and the result card (Markdown) of one logged request."""
    outputs = record["outputs"]
    assessment, route = outputs["component_a"], outputs["component_b"]
    footer = f"<small>Latency {record['latency_s']} s · cost €{record['cost_eur']:.4f}</small>"
    values, context = _parse(raw_input)

    if route["action"] == "out_of_scope":
        card = (
            "### ❌ Check the input\n"
            f"{route['reply']}\n\n"
            f"Expected: `{FORMAT_LINE}`, for example `{FORMAT_EXAMPLE}`. "
            "Use a decimal point, and separate the fields with commas.\n\n"
            "Nothing was routed: the request was recorded as an invalid input.\n\n" + footer
        )
        return "No queue: the input could not be read.", card

    details = [line for line in (_score_line(assessment),) if line]
    issues = _out_of_range(values) if assessment.get("outside_training_range") else []
    if assessment.get("outside_training_range"):
        found = "; ".join(issues) if issues else "at least one reading is outside the range the model was built on"
        details.append(
            f"🛠️ **Outside the model's range:** {found}. Check the sensor data first. "
            "The score above was computed with these readings clipped to the model's range, so do not rely on it."
        )
    if hint := _unit_hint(values):
        details.append(f"💡 {hint}")
    if context and context != "no_history":
        details.append(f"Maintenance context you gave: `{context}`.")

    if route["status"] != "agent":
        queue_text = "Manual review (fallback). Gemini did not choose this queue.\nA planner should route this reading by hand."
        card = (
            "### ⚠️ Gemini agent unavailable: manual review needed\n"
            f"{_fallback_reason(route['status'])}\n\n"
            "> The app did **not** get a queue from Gemini. *Planner review* is only the safe default and "
            "ignores the fault score, so read the score below and route this reading by hand.\n\n"
            + "\n\n".join(details) + "\n\n" + footer
        )
        return queue_text, card

    icon, title, meaning = QUEUES.get(route["action"], ("🟡", route["action"], route["reply"]))
    if assessment.get("outside_training_range"):
        details.append("Readings outside the model's range can only go to a sensor data check.")
    else:
        details.append("Gemini chose this queue among the ones the score allows.")
    card = f"### {icon} {title}\n{meaning}\n\n" + "\n\n".join(details) + "\n\n" + footer
    return f"{icon} {title}\n{route['reply']}", card


def on_run(raw_input):
    if raw_input is None or not str(raw_input).strip():
        raise gr.Error(f"Give me an input first. Format: {FORMAT_LINE}. Example: {FORMAT_EXAMPLE}")
    record = serve(raw_input)
    queue_text, card = describe(record, raw_input)
    return record["outputs"]["component_a"], queue_text, card, record["id"]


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
        if not os.environ.get("GEMINI_API_KEY", "").strip():
            gr.Markdown(
                "> ⚠️ **The Gemini agent is not configured on this server**, so every request will "
                "end as a manual review (fallback)."
            )
        gr.Markdown(
            "**How it works.** 1) A fault model scores your machine reading. "
            "2) A Gemini agent picks a maintenance queue among the ones that score allows. "
            "3) You get a **suggested queue** for the maintenance planner, who makes the decision. "
            "If Gemini is unavailable, a ⚠️ warning says so and the result is a manual review."
        )
        with gr.Accordion("What do I enter? Readings, units and ranges", open=True):
            gr.Markdown(_input_guide())
        raw_input = gr.Textbox(
            label="Machine readings",
            info=f"Comma-separated: {FORMAT_LINE}. Optional 7th field: no_history, recent_service or repeat_alert.",
            placeholder=FORMAT_EXAMPLE,
        )
        with gr.Row():
            run_button = gr.Button("Assess reading", variant="primary", scale=3)
            example_button = gr.Button("Fill in a format example", scale=1)
        status = gr.Markdown("Your result appears here after you click **Assess reading**.")
        with gr.Row():
            out_b = gr.Textbox(label="Suggested queue", lines=2)
            out_a = gr.JSON(label="Model assessment")
        with gr.Accordion("What do the queues mean?", open=False):
            gr.Markdown(_queue_guide())
        gr.Markdown("**Was this suggestion useful?**")
        with gr.Row():
            up = gr.Button("👍")
            down = gr.Button("👎")
        run_button.click(on_run, raw_input, [out_a, out_b, status, request_id], api_name="run")
        raw_input.submit(on_run, raw_input, [out_a, out_b, status, request_id], api_name=False)
        example_button.click(lambda: FORMAT_EXAMPLE, None, raw_input, api_name=False)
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
