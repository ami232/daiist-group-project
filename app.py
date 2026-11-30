"""
The app: an App tab and a Monitoring tab. `uv run python app.py`

Keep the logic in pipeline.py (or your own modules); this file only wires it to
the interface and the logs. Keep `serve()` and the `/run` endpoint: check.py
calls `serve()` locally and `/run` on your deployed app, with one input from
eval/cases.csv (text, or a file path).

App tab (REQ-1, REQ-7, REQ-9):
- The Run button takes the photo and the trip from the dropdown, copies the photo to a
  temporary `upload__<TRIP_ID>.<ext>` and calls serve() with that path (design §4.1, D5).
- The `/run` API endpoint keeps a single input, the photo, whose filename already carries
  the trip (`r15a__T-101.jpg`): that is what check.py --url sends.
- `gr.Image(type="filepath", image_mode=None)` passes the uploaded file through untouched,
  so its bytes, and the vision cache key, are the same as on disk.
"""

import os
import shutil
import tempfile
import time
from pathlib import Path

import gradio as gr
import pandas as pd

import env
import logbook
import monitor
import pipeline
from receipts import bandit
from receipts import policy

env.load_env()
LOG_TARGET = logbook.start()

TITLE = "ExpenseFlow"
DESCRIPTION = (
    "For finance teams at Spanish companies: upload a business-trip receipt and pick the trip; "
    "it checks the receipt against the trip and the expense policy and sends it to pay, to review or to reject."
)

# What each reason code means, for the clerk (design §7.4).
REASONS = {
    "OK": "Nothing to note.",
    "NOT_A_RECEIPT": "This is not a purchase receipt (a menu, a fine, a screenshot...).",
    "CATEGORY_NOT_ALLOWED": "Personal expense: the policy never pays it.",
    "CATEGORY_OUT_OF_SCOPE": "Hotels, trains and flights are booked centrally, not reimbursed.",
    "DATE_OUTSIDE_TRIP": "The receipt is dated more than a day outside the trip.",
    "DUPLICATE": "This receipt has already been paid.",
    "NO_TRIP": "No trip, or a trip that is not in the register.",
    "LOW_IMAGE_QUALITY": "The photo is too dark, flat, blurred or small to trust.",
    "LOW_CONFIDENCE": "A field the decision depends on was read with low confidence.",
    "MISSING_FIELD": "The date, the total or the currency could not be read.",
    "NOT_EUR": "The receipt is not in euros.",
    "DATE_NEAR_TRIP_EDGE": "The receipt is dated the day before or after the trip.",
    "ODD_HOUR": "Paid between 00:00 and 05:59.",
    "OVER_AUTO_LIMIT": "Over €150: always checked by a person.",
    "OVER_CATEGORY_THRESHOLD": "Above this category's review threshold (fuel €120, taxi €60, supermarket €15; unknown: always).",
    "TRANSPORT_MISMATCH": "Fuel, parking or tolls on a trip not made by company car.",
    "TOOL_ERROR": "A model call failed, so a person must decide.",
    "OVER_CAP": "The total is above the policy's cap; only the cap is paid.",
    "CITY_MISMATCH": "The receipt's city is not the trip's destination.",
    "CLIENT_MEAL_SUSPECTED": "A meal for 3 or more people, or over €100: possibly a client or group meal.",
    "NOT_AN_INVOICE": "A pre-bill or card slip, not an invoice: ask for the real invoice.",
    "NOT_A_MEAL": "A supermarket receipt that does not look like food for the trip.",
    "AGENT_REQUESTED_REVIEW": "The agent asked for a person to check: it would reject it, or it has a doubt the rules don't cover (see its explanation).",
}
FIELD_ORDER = ("is_receipt", "document_type", "merchant", "city", "category", "date", "time",
               "total", "currency", "vat", "diners")


def serve(raw_input: str) -> dict:
    """Run one request through the pipeline, log it, and return the logged record."""
    started = time.perf_counter()
    result = pipeline.run(raw_input)
    return logbook.log_request(result | {"latency_s": round(time.perf_counter() - started, 3)})


# --- App tab -----------------------------------------------------------------

def trip_choices() -> list[tuple[str, str]]:
    """Dropdown entries: 'T-101 · Madrid · 2026-11-25 → 2026-11-27 · company car'."""
    choices = []
    for trip_id in policy.trip_ids():
        t = policy.trip(trip_id)
        dates = t.start_date.isoformat() if t.days == 1 else f"{t.start_date} → {t.end_date}"
        choices.append((f"{t.trip_id} · {t.destination} · {dates} · {t.transport.replace('_', ' ')}", t.trip_id))
    return choices


def on_run(image_path, trip_id):
    """The Run button: copy the photo as upload__<trip>.<ext>, then serve it."""
    if not image_path:
        raise gr.Error("Upload a receipt photo first.")
    if not trip_id:
        raise gr.Error("Pick the trip this receipt belongs to.")
    suffix = Path(image_path).suffix.lower() or ".jpg"
    with tempfile.TemporaryDirectory(prefix="expenseflow-") as folder:
        upload = Path(folder) / f"upload__{trip_id}{suffix}"
        shutil.copyfile(image_path, upload)  # a byte-for-byte copy: same cache key
        record = _serve(str(upload))
    return render(record)


def on_run_api(image_path):
    """The /run endpoint: one input, whose filename carries the trip (check.py --url)."""
    if not image_path:
        raise gr.Error("Send a receipt photo named <anything>__<TRIP_ID>.<ext>.")
    return render(_serve(image_path))


def _serve(path: str) -> dict:
    try:
        return serve(path)
    except pipeline.InputError as error:  # not a readable image: shown, not logged (design §12)
        raise gr.Error(str(error)) from error


def render(record: dict):
    """The App tab's outputs for one logged record."""
    out = record["outputs"]
    g, v, a = out["guardrails"], out["vision"], out["agent"]

    if record["decision"] == "to_pay":
        headline = f"## ✅ To pay: €{record['amount_eur']:.2f}"
        total = (v["fields"] or {}).get("total")
        if "OVER_CAP" in record["reason_codes"] and total is not None:
            headline += f"\nThe receipt says €{total:.2f}; the policy pays at most €{record['amount_eur']:.2f}."
    elif record["decision"] == "pending_review":
        headline = "## ⚠️ Pending review\n**A person must check this receipt before anything is paid.**"
        if g.get("proposed_eur") is not None:
            headline += f" If approved, the policy would pay €{g['proposed_eur']:.2f}."
    else:
        headline = "## ❌ Rejected\nThe policy does not pay this receipt."

    reasons = "\n".join(f"- **{c}**: {REASONS.get(c, '')}" for c in record["reason_codes"])
    explanation = a.get("explanation") or ""
    errors = [f"{name}: {o['error']}" for name, o in (("Vision", v), ("Agent", a)) if o.get("error")]
    if errors:
        explanation = (explanation + "\n\n" if explanation else "") + "\n".join(errors)

    fields = _fields_table(v)
    q = out["quality"]
    image_check = "passed" if q["passed"] else "failed: " + ", ".join(q["failed"])
    cache = " · answered from the cache (€0)" if record.get("cache_hit") else ""
    details = (
        f"Trip **{record.get('trip_id') or 'none'}** · prompt variant **{record['variant']}**"
        f" ({record.get('bandit_state', '')}) · image check {image_check}\n\n"
        f"Latency **{record['latency_s']:.1f} s** · cost **€{record['cost_eur']:.4f}**"
        f" (vision €{v['eur']:.4f}, agent €{a['eur']:.4f}) · {record['tokens']:,} tokens{cache}"
    )
    return headline, reasons, explanation, fields, details, record["id"], ""


def _fields_table(v: dict) -> pd.DataFrame:
    if not v.get("fields"):
        return pd.DataFrame({"Field": ["(the photo could not be read)"], "Value": [""], "Confidence": [""]})
    rows = []
    for name in FIELD_ORDER:
        value = v["fields"].get(name)
        conf = (v.get("confidence") or {}).get(name)
        rows.append({
            "Field": name.replace("_", " "),
            "Value": "—" if value is None else str(value),
            "Confidence": "" if conf is None else f"{conf:.2f}",
        })
    return pd.DataFrame(rows)


def on_feedback(request_id, value):
    if not request_id:
        gr.Warning("Run a request first.")
        return ""
    logbook.log_feedback(request_id, value)
    gr.Info("Thanks for the feedback.")
    return f"Saved: {'👍 correct' if value > 0 else '👎 not correct'}. You can change it; the last answer counts."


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
    return (alert_text, monitor.summary(logs), monitor.quality(logs), monitor.queues(logs),
            monitor.per_day(logs), drift_table, bandit.posterior_table(logs), bandit.selection_share(logs))


with gr.Blocks(title=TITLE) as demo:
    gr.Markdown(f"# {TITLE}\n{DESCRIPTION}")
    if missing := env.missing():
        gr.Markdown(f"⚠️ **Missing environment variables:** {', '.join(missing)}. See SETUP.md.")

    with gr.Tab("App"):
        request_id = gr.State("")
        with gr.Row():
            with gr.Column(scale=1):
                raw_input = gr.Image(type="filepath", image_mode=None, label="Receipt photo", height=420)
                trip = gr.Dropdown(choices=trip_choices(), value=None, label="Trip", info="The trip this receipt belongs to")
                run_button = gr.Button("Check receipt", variant="primary")
            with gr.Column(scale=1):
                headline = gr.Markdown("Upload a photo, pick the trip and press **Check receipt**.")
                reasons = gr.Markdown()
                explanation = gr.Textbox(label="Agent's explanation", lines=3, interactive=False)
                gr.Markdown("**Reviewer: was this decision correct?**")
                with gr.Row():
                    up = gr.Button("👍 Correct")
                    down = gr.Button("👎 Not correct")
                feedback_note = gr.Markdown()
        fields = gr.Dataframe(label="What the photo says (vision)", interactive=False, wrap=True)
        details = gr.Markdown()

        result = [headline, reasons, explanation, fields, details, request_id, feedback_note]
        run_button.click(on_run, [raw_input, trip], result, api_name=False)
        # /run for check.py: a single input, the photo; its filename carries the trip ID.
        api_trigger = gr.Button(visible=False)
        api_trigger.click(on_run_api, raw_input, result, api_name="run")
        up.click(lambda rid: on_feedback(rid, +1), request_id, feedback_note, api_name=False)
        down.click(lambda rid: on_feedback(rid, -1), request_id, feedback_note, api_name=False)

    with gr.Tab("Monitoring"):
        refresh = gr.Button("Refresh")
        alert_box = gr.Markdown()
        summary_table = gr.Dataframe(label="Summary", interactive=False)
        quality_plot = gr.LinePlot(x="time", y="value", color="signal", label="Quality over time", height=300)
        with gr.Row():
            queue_plot = gr.BarPlot(x="day", y="requests", color="decision", label="Requests per day and decision", height=300)
            day_table = gr.Dataframe(label="Queues per day", interactive=False)
        drift_table = gr.Dataframe(label=f"Drift: PSI of the last {monitor.WINDOW} requests against the reference set", interactive=False)
        gr.Markdown(
            "### Prompt-variant bandit\n"
            "Thompson sampling picks the agent's prompt (strict / balanced / lenient) for each request. "
            "Reward from the reviewer: 👍 on an automatic decision = 1, 👍 on *pending review* = 0.5, 👎 = 0. "
            "The prior is simulated from the 33 evaluation cases, weighted × 0.2; *n_real* counts the rated live requests."
        )
        bandit_table = gr.Dataframe(label="Posterior per arm (prior + real ratings)", interactive=False)
        selection_plot = gr.LinePlot(x="time", y="share", color="arm", label="Share of requests per arm over time", height=260)
        gr.Markdown(f"<small>{LOG_TARGET}</small>")
        outputs = [alert_box, summary_table, quality_plot, queue_plot, day_table, drift_table, bandit_table, selection_plot]
        refresh.click(on_refresh, None, outputs, api_name=False)
        demo.load(on_refresh, None, outputs, api_name=False)


if __name__ == "__main__":
    # Render gives the port in $PORT; locally it is 7860.
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
