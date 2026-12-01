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

import gradio as gr
import pandas as pd

import env
import logbook
import monitor
import pipeline
from components import agent, tabular

env.load_env()
LOG_TARGET = logbook.start()

TITLE = "Retention Copilot"
DESCRIPTION = ("For a university's student success office: at the end of the 1st semester, it estimates each "
               "student's dropout risk and proposes the intervention a tutor should offer, or sends the case to a person.")

# --- The form ----------------------------------------------------------------
# One component per field of tabular.RECORD_FIELDS. The form only builds the JSON record;
# pipeline.run() still receives (and validates) that JSON string, as /run does.

EXAMPLE = {"course": "Nursing", "age_at_enrollment": 19, "scholarship": False, "evening": False,
           "s1_units_enrolled": 6, "s1_units_evaluated": 8, "s1_units_approved": 3, "s1_grade_average": 11.2}

# Shown at the top; every other field goes in "More about the student", prefilled from DEFAULTS.
VISIBLE = ["course", "age_at_enrollment", "evening", "scholarship",
           "s1_units_enrolled", "s1_units_evaluated", "s1_units_approved", "s1_grade_average"]
CHOICES = {
    "course": list(tabular.COURSES.values()),
    "application_mode": [*tabular.APPLICATION_MODES.values(), "other"],
    "previous_qualification": [*tabular.PREVIOUS_QUALIFICATIONS.values(), "other"],
}
# (min, max) as validated in tabular.parse_record; unit counts only need to be >= 0.
RANGES = {
    "age_at_enrollment": (15, 80), "s1_grade_average": (0, 20),
    "admission_grade": (95, 200), "previous_qualification_grade": (95, 200),
    "parents_higher_ed": (0, 2), "application_order": (0, 9),
}


def _label(name: str) -> str:
    return name.replace("s1_", "1st semester: ").replace("_", " ").capitalize()


def field(name: str, value):
    """The input component for one record field."""
    kind, _, help_text = tabular.RECORD_FIELDS[name]
    if name in CHOICES:
        return gr.Dropdown(CHOICES[name], value=value, label=_label(name), info=help_text)
    if kind is bool:
        return gr.Checkbox(value=bool(value), label=_label(name), info=help_text)
    low, high = RANGES.get(name, (0, None))
    return gr.Number(value=value, label=_label(name), info=help_text, minimum=low, maximum=high,
                     precision=0 if kind is int else None, step=1 if kind is int else 0.1)


# One-click examples: real, anonymous records of the 2016-2017 test cohorts
# (scripts/sample_students.py), none of them in eval/cases.csv. Labels describe the
# student, not the expected answer.
EXAMPLES = {
    "Nursing, scholarship, 7/7 units": {
        "course": "Nursing", "evening": False, "age_at_enrollment": 19, "displaced": True, "special_needs": False,
        "scholarship": True, "application_mode": "general_2nd_phase", "application_order": 6,
        "previous_qualification": "secondary", "previous_qualification_grade": 131.0, "admission_grade": 127.2,
        "parents_higher_ed": 1, "s1_units_credited": 0, "s1_units_enrolled": 7, "s1_units_evaluated": 7,
        "s1_units_approved": 7, "s1_grade_average": 13.8, "s1_units_without_evaluation": 0},
    "Management, 3/5 units, grade 12.3": {
        "course": "Management", "evening": False, "age_at_enrollment": 19, "displaced": False, "special_needs": False,
        "scholarship": False, "application_mode": "general_2nd_phase", "application_order": 1,
        "previous_qualification": "secondary", "previous_qualification_grade": 123.0, "admission_grade": 122.0,
        "parents_higher_ed": 0, "s1_units_credited": 0, "s1_units_enrolled": 5, "s1_units_evaluated": 7,
        "s1_units_approved": 3, "s1_grade_average": 12.33, "s1_units_without_evaluation": 0},
    "Basic Education, 7/7 units, low admission grade": {
        "course": "Basic Education", "evening": False, "age_at_enrollment": 21, "displaced": True,
        "special_needs": False, "scholarship": False, "application_mode": "general_3rd_phase",
        "application_order": 1, "previous_qualification": "secondary", "previous_qualification_grade": 133.1,
        "admission_grade": 106.0, "parents_higher_ed": 0, "s1_units_credited": 0, "s1_units_enrolled": 7,
        "s1_units_evaluated": 7, "s1_units_approved": 7, "s1_grade_average": 13.0, "s1_units_without_evaluation": 0},
    "Mature evening student, 7/10 units": {
        "course": "Management (evening)", "evening": True, "age_at_enrollment": 37, "displaced": False,
        "special_needs": False, "scholarship": False, "application_mode": "other", "application_order": 1,
        "previous_qualification": "secondary", "previous_qualification_grade": 133.1, "admission_grade": 100.0,
        "parents_higher_ed": 0, "s1_units_credited": 5, "s1_units_enrolled": 10, "s1_units_evaluated": 11,
        "s1_units_approved": 7, "s1_grade_average": 13.43, "s1_units_without_evaluation": 0},
}


def form_to_json(*values) -> str:
    """The form's values, in RECORD_FIELDS order, as the JSON record pipeline.run() expects."""
    return json.dumps(dict(zip(tabular.RECORD_FIELDS, values)))


def serve(raw_input: str) -> dict:
    """Run one request through the pipeline, log it, and return the logged record."""
    started = time.perf_counter()
    result = pipeline.run(raw_input)
    return logbook.log_request(result | {"latency_s": round(time.perf_counter() - started, 3)})


# --- App tab -----------------------------------------------------------------

INTERVENTION_NAMES = {i["id"]: i["name"] for i in agent.catalogue()}
DECISIONS = {"intervene": "Offer an intervention", "no_action": "No action", "refuse": "Refused"}
FACTOR_COLUMNS = ["description", "contribution (log-odds)"]


GEMINI_DOWN = ("B: Gemini was unavailable (overloaded, timed out or the API key was rejected), "
               "so this is a rule-based plan: check it by hand.")


def agent_reason(b: dict) -> str:
    """B's reason for review, one line. A Gemini failure gets a short message; the full error
    stays in the outputs (Raw outputs accordion) and in the logs."""
    reason = b.get("review_reason") or ""
    if b.get("model") == "rules" and reason.startswith("Gemini unavailable"):
        return GEMINI_DOWN
    return f"B: {reason or 'the agent asked for a person to check it.'}"


def banner(record: dict) -> str:
    """Sent to a person and why, handled automatically, or refused."""
    a, b = record["outputs"]["component_a"], record["outputs"]["component_b"]
    if not a.get("valid"):
        return (f"### ⛔ Not processed: this is not a valid student record\n{a.get('error')}\n\n"
                "Nothing was scored and the agent did not run. Fix the record and run it again.")
    if record["review"]:
        reasons = []
        if a.get("in_review_band"):
            reasons.append(f"A's dropout probability ({a['dropout_probability']:.0%}) is in the borderline band "
                           f"{a['threshold']:.2f}–{tabular.REVIEW_UPPER:.2f}.")
        if b.get("needs_review"):
            reasons.append(agent_reason(b))
        return "### ⚠️ Sent to a person for review\n" + "\n".join(f"- {r}" for r in reasons or ["review requested."])
    return "### ✅ Handled automatically\nNo review needed: the plan below can go to the tutor as it is."


def factors_table(factors: list[dict] | None) -> pd.DataFrame:
    rows = [(f["description"], f["log_odds"]) for f in factors or []]
    return pd.DataFrame(rows, columns=FACTOR_COLUMNS)


def risk_text(a: dict) -> str:
    if not a.get("valid"):
        return "*No score: the input was refused.*"
    return (f"**Dropout probability: {a['dropout_probability']:.0%}** · risk band **{a['risk_band']}** · "
            f"threshold {a['threshold']:.0%} ({'at risk' if a['at_risk'] else 'below the threshold'})")


def plan_text(b: dict) -> str:
    if b.get("decision") == "refuse":
        return "*The agent did not run.*"
    lines = [
        f"**Decision:** {DECISIONS.get(b.get('decision'), b.get('decision'))}",
        f"**Intervention:** {INTERVENTION_NAMES.get(b.get('intervention'), b.get('intervention'))}",
        f"**Priority:** {b.get('priority', '-')} · **Confidence:** {b.get('confidence', '-')}",
        f"**Why:** {b.get('rationale', '')}",
    ]
    if b.get("brief"):
        lines.append("**Brief for the tutor:**\n\n> " + b["brief"].replace("\n", "\n> "))
    return "\n\n".join(lines)


def small_print(record: dict) -> str:
    a, b = record["outputs"]["component_a"], record["outputs"]["component_b"]
    parts = [f"A: {a.get('model_version', record['versions']['component_a'])}",
             f"B: {b.get('model', '-')} ({b.get('version', record['versions']['component_b'])})",
             f"{record['tokens']} tokens", f"€{record['cost_eur']:.5f}", f"{record['latency_s']} s",
             f"cached: {'yes' if b.get('cached') else 'no'}"]
    return "<small>" + " · ".join(parts) + "</small>"


def on_run(raw_input):
    if raw_input is None or not str(raw_input).strip():
        raise gr.Error("Give me an input first.")
    record = serve(raw_input)
    outputs = record["outputs"]
    a, b = outputs["component_a"], outputs["component_b"]
    return (
        banner(record),
        risk_text(a),
        factors_table(a.get("risk_factors")),
        factors_table(a.get("protective_factors")),
        plan_text(b),
        small_print(record),
        outputs,
        record["id"],
        rating_text(record["id"], record.get("input_summary", "")),
        gr.update(interactive=True),
        gr.update(interactive=True),
    )


def rating_text(request_id: str, summary: str) -> str:
    """Which request the 👍/👎 buttons will rate."""
    return f"**Rate this result:** request `{request_id[:8]}` ({summary})"


def on_feedback(request_id, summary_text, value):
    if not request_id:
        gr.Warning("Run a request first.")
        return summary_text
    logbook.log_feedback(request_id, value)
    gr.Info("Thanks for the feedback.")
    return summary_text.split(" · you rated it")[0] + f" · you rated it {'👍' if value > 0 else '👎'}"


# --- Monitoring tab ----------------------------------------------------------

# Gradio draws a line plot's legend just below the plot's box and clips it: let it show.
MONITOR_CSS = "#quality-plot { overflow: visible !important; margin-bottom: 36px; }"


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
    period = monitor.quality_period(logs["timestamp"])[1] if not logs.empty else "hour"
    quality_plot = gr.update(value=monitor.quality(logs), label=f"Quality over time (per {period})")

    # Drift: the rule in words, then the table (or why there is none yet), and A's scores live vs reference.
    if reference is None:
        return alert_text, monitor.summary(logs), quality_plot, "", gr.update(visible=False), None, None
    window = logs.tail(monitor.WINDOW)
    live = monitor.live_features(logs) if not logs.empty else reference.head(0)
    drift_text = monitor.drift_rule_text(len(window), len(reference))
    if len(window) < monitor.MIN_WINDOW:
        drift_text += f"\n\n**Not enough requests yet ({len(window)} / {monitor.MIN_WINDOW}).**"
        drift_table = gr.update(value=None, visible=False)
    else:
        drift_table = gr.update(value=monitor.drift(reference, live), visible=True)
    # two charts side by side with the same bins and scale (a BarPlot with `color` would stack them)
    bars = monitor.dropout_histogram(reference, live)
    charts = [gr.update(value=part, label=f"A's dropout probability: {name}")
              for name, part in bars.groupby("set", sort=False)]
    return alert_text, monitor.summary(logs), quality_plot, drift_text, drift_table, *charts


with gr.Blocks(title=TITLE) as demo:
    gr.Markdown(f"# {TITLE}\n{DESCRIPTION}")
    if missing := env.missing():
        gr.Markdown(f"⚠️ **Missing environment variables:** {', '.join(missing)}. See SETUP.md.")

    with gr.Tab("App"):
        request_id = gr.State("")
        start = tabular.DEFAULTS | EXAMPLE
        form = {}
        gr.Markdown("**Student at the end of the 1st semester** (anonymous: no names, emails or IDs)")
        with gr.Row():
            gr.Markdown("Examples:")
            example_buttons = {label: gr.Button(label, size="sm") for label in EXAMPLES}
        with gr.Row():
            form["course"] = field("course", start["course"])
            form["age_at_enrollment"] = field("age_at_enrollment", start["age_at_enrollment"])
        with gr.Row():
            form["evening"] = field("evening", start["evening"])
            form["scholarship"] = field("scholarship", start["scholarship"])
        with gr.Row():
            for name in VISIBLE[4:]:
                form[name] = field(name, start[name])
        with gr.Accordion("More about the student", open=False):
            hidden = [name for name in tabular.RECORD_FIELDS if name not in VISIBLE]
            for i in range(0, len(hidden), 3):
                with gr.Row():
                    for name in hidden[i:i + 3]:
                        form[name] = field(name, start.get(name))
        form_inputs = [form[name] for name in tabular.RECORD_FIELDS]
        run_button = gr.Button("Run", variant="primary")
        with gr.Accordion("Raw JSON (API)", open=False):
            raw_input = gr.Textbox(label="Student record (JSON, anonymous)", lines=6, value=json.dumps(EXAMPLE),
                                   info="Run fills this from the form. You can also paste a record here and run it as is.")
            run_json_button = gr.Button("Run this JSON")
        out_banner = gr.Markdown()
        with gr.Row():
            with gr.Column():
                gr.Markdown("#### A. Dropout risk")
                out_risk = gr.Markdown()
                out_risk_factors = gr.Dataframe(headers=FACTOR_COLUMNS, label="Risk factors (push the risk up)",
                                                interactive=False, wrap=True)
                out_protective = gr.Dataframe(headers=FACTOR_COLUMNS, label="Protective factors (push it down)",
                                              interactive=False, wrap=True)
            with gr.Column():
                gr.Markdown("#### B. Recommended action")
                out_plan = gr.Markdown()
        out_small = gr.Markdown()
        with gr.Accordion("Raw outputs", open=False):
            out_raw = gr.JSON(label="Outputs of A and B")
        rating_label = gr.Markdown("**Rate this result:** run a student first.")
        with gr.Row():
            up = gr.Button("👍", interactive=False)
            down = gr.Button("👎", interactive=False)
        run_outputs = [out_banner, out_risk, out_risk_factors, out_protective, out_plan, out_small, out_raw, request_id,
                       rating_label, up, down]
        # Run: form -> JSON textbox -> on_run. /run (check.py) is the second step and takes ONE string.
        run_button.click(form_to_json, form_inputs, raw_input, api_name=False).then(
            on_run, raw_input, run_outputs, api_name="run")
        run_json_button.click(on_run, raw_input, run_outputs, api_name=False)
        for label, button in example_buttons.items():
            button.click(lambda r=EXAMPLES[label]: [r[name] for name in tabular.RECORD_FIELDS], None, form_inputs,
                         api_name=False)
        up.click(lambda rid, text: on_feedback(rid, text, +1), [request_id, rating_label], rating_label, api_name=False)
        down.click(lambda rid, text: on_feedback(rid, text, -1), [request_id, rating_label], rating_label, api_name=False)

    with gr.Tab("Monitoring"):
        refresh = gr.Button("Refresh")
        alert_box = gr.Markdown()
        with gr.Row():
            summary_table = gr.Dataframe(label="Summary", interactive=False, scale=1, column_widths=["62%", "38%"],
                                         wrap=True, max_height=520)
            quality_plot = gr.LinePlot(x="time", y="value", color="signal", label="Quality over time", height=360,
                                       y_lim=[0, 1], scale=2, elem_id="quality-plot")
        gr.Markdown("### Drift: are today's students like the ones we tested with?")
        drift_text = gr.Markdown()
        drift_table = gr.Dataframe(label=f"PSI per feature, last {monitor.WINDOW} requests vs the reference set",
                                   interactive=False)
        with gr.Row():
            chart_reference, chart_live = (
                gr.BarPlot(x="dropout probability", y="share", height=280, y_lim=[0, 1], label=name)
                for name in ("A's dropout probability: reference set", "A's dropout probability: live window"))
        gr.Markdown(f"<small>{LOG_TARGET}</small>")
        outputs = [alert_box, summary_table, quality_plot, drift_text, drift_table, chart_reference, chart_live]
        refresh.click(on_refresh, None, outputs, api_name=False)
        demo.load(on_refresh, None, outputs, api_name=False)


if __name__ == "__main__":
    # Render gives the port in $PORT; locally it is 7860.
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)), css=MONITOR_CSS)
