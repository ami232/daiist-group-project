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

import bandit
import env
import logbook
import monitor
import pipeline

env.load_env()
os.environ.setdefault("RL_BANDIT", "on")  # the live app learns its act-now cut-off; evaluate.py and the drift demo keep 40%
LOG_TARGET = logbook.start()

TITLE = "Connection Rescue"  # working name: the team can change it
DESCRIPTION = ("For an airline's re-accommodation desk at Chicago O'Hare and Denver: when an inbound flight runs late, "
               "it predicts which connecting passengers will miss their next flight and plans what to do before they land.")


def serve(raw_input: str) -> dict:
    """Run one request through the pipeline, log it, and return the logged record."""
    started = time.perf_counter()
    result = pipeline.run(raw_input)
    record = logbook.log_request(result | {"latency_s": round(time.perf_counter() - started, 3)})
    _RECENT[record["id"]] = record
    return record


_RECENT: dict[str, dict] = {}  # this process's requests, for the RL buttons (the logs are the fallback)


def _record(request_id: str) -> dict | None:
    if request_id in _RECENT:
        return _RECENT[request_id]
    logs = logbook.load()
    hit = logs[logs["id"] == request_id] if not logs.empty else logs
    return hit.iloc[0].to_dict() if len(hit) else None


# --- App tab -----------------------------------------------------------------

DECISION_LABELS = {"keep": "Keep the booking", "rebook": "Rebook now", "overnight": "Plan an overnight", "out_of_scope": "Not a connection I can help with"}


def on_run(raw_input):
    if raw_input is None or not str(raw_input).strip():
        raise gr.Error("Pick a connection first.")
    record = serve(raw_input)
    a, b = record["outputs"]["component_a"], record["outputs"]["component_b"]
    if "risk" in a:
        risk_text = (f"### Risk of missing the connection: {a['risk']:.0%}"
                     f"{'  ⚠️ flagged' if a['flagged'] else ''}\n"
                     f"Estimated arrival **{a['estimated_arrival']}** · connection departs **{a['connection_departs']}** · "
                     f"**{a['minutes_to_spare']} min** to spare after the minimum connection time · hub {a['hub']}")
        rl = record["outputs"].get("rl", {})
        context = {"rebook": "a same-day rebooking is available", "overnight": "acting would mean an overnight"}.get(rl.get("context"), "")
        risk_text += (f"\n\n<small>Act-now cut-off for this case: **{a.get('cutoff', pipeline.FLAG_AT):.0%}** ({rl.get('source', '-')}"
                      + (f"; {context}" if context else "")
                      + (f"; chance each cut-off is best: {', '.join(f'{k} {v:.0%}' for k, v in rl['p_best'].items())}" if rl.get("p_best") else "")
                      + ")</small>")
    else:
        risk_text = "### Risk: not scored\nThis input is not a connection on today's list."
    decision = DECISION_LABELS.get(b.get("decision"), str(b.get("decision")))
    flight = f" → **{b['new_flight']}**" if b.get("new_flight") else ""
    decision_text = f"### {decision}{flight}\n{b.get('reason_for_desk', '')}\n\n<small>Decided by: {b.get('mode', '-')}{' · ' + b['model'] if b.get('model') else ''}</small>"
    if record["review"]:
        status = "⚠️ **Sent to a person for review:** " + "; ".join(b.get("review_reasons", [])) + "."
    else:
        status = "✅ Handled automatically."
    status += f"  Latency {record['latency_s']} s, cost €{record['cost_eur']:.4f}."
    return risk_text, decision_text, b.get("reply", ""), record["outputs"], status, record["id"]


def on_feedback(request_id, value):
    if not request_id:
        gr.Warning("Run a request first.")
        return
    logbook.log_feedback(request_id, value)
    gr.Info("Thanks for the feedback.")


# --- RL: the reviewer's call and the revealed outcome (bandit.py) --------------

def on_review(request_id, action, override_decision):
    record = _record(request_id) if request_id else None
    if not record:
        raise gr.Error("Run a request first.")
    if not record.get("review"):
        gr.Warning("This case was handled automatically; no review needed.")
        return
    if action == "Override" and not override_decision:
        raise gr.Error("Pick the decision you would take instead.")
    bandit.record_review(record, "override" if action == "Override" else "approve",
                         override_decision if action == "Override" else "")
    gr.Info("Review logged.")


def on_reveal(request_id):
    record = _record(request_id) if request_id else None
    if not record or "risk" not in record["outputs"].get("component_a", {}):
        raise gr.Error("Run a request on a connection first.")
    reviews = [e for e in logbook.load_rewards() if e.get("id") == request_id and e.get("kind") == "review"]
    review = reviews[-1] if reviews else None
    if review and review.get("action") == "override":
        review = review | {"override_flight": ""}
    event = bandit.record_outcome(record, review)
    what = "**missed** the connection" if event["missed"] else "**made** the connection"
    if event["context"] in bandit.CONTEXTS and event["hub"] in bandit.TRAINED_HUBS:
        lo, hi = bandit.arms(event["context"])[0], bandit.arms(event["context"])[-1]
        note = (f"It counts towards the {event['learner']} learner (risk between {lo:.0%} and {hi:.0%}, where its cut-offs disagree)."
                if event["informative"] else f"It does not change the {event['learner']} learner: outside {lo:.0%}-{hi:.0%} every cut-off makes the same call.")
    else:
        note = "It does not change any learner (hub outside the model's training hubs)."
    return (f"### What really happened: the passenger {what}.\n"
            f"Action executed: **{event['executed_action']}**{' (reviewer override)' if event['overridden'] else ''} · "
            f"its own cost €{event['action_cost_eur']:.0f} · reward **€{event['reward_eur']:.1f}** "
            f"for the {event['arm']:.0%} cut-off. {note}")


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
    return alert_text, monitor.summary(logs), monitor.quality(logs), drift_table, *_rl_views()


def _rl_views():
    try:
        return bandit.monitoring_table(), bandit.p_best_frame()
    except Exception as error:  # noqa: BLE001 - the RL views must never break the Monitoring tab
        return pd.DataFrame([{"error": f"{type(error).__name__}: {error}"}]), None


with gr.Blocks(title=TITLE) as demo:
    gr.Markdown(f"# {TITLE}\n{DESCRIPTION}")
    if missing := env.missing():
        gr.Markdown(f"⚠️ **Missing environment variables:** {', '.join(missing)}. See SETUP.md.")

    with gr.Tab("App"):
        request_id = gr.State("")
        raw_input = gr.Dropdown(
            choices=pipeline.demo_choices(), label="Connection to check (inbound flights running late)",
            allow_custom_value=True, filterable=True,
        )
        run_button = gr.Button("Run", variant="primary")
        with gr.Row():
            risk_box = gr.Markdown(label="Component A: risk model")
            decision_box = gr.Markdown(label="Component B: rebooking agent")
        message_box = gr.Textbox(label="Message to the passenger", lines=3)
        status = gr.Markdown()
        with gr.Row():
            up = gr.Button("👍")
            down = gr.Button("👎")
        with gr.Accordion("Learning the act-now cut-off (RL)", open=False):
            gr.Markdown("If the case was sent to review, approve or override the decision. Then reveal what really "
                        "happened to this (historical) connection: the outcome becomes the learner's reward.")
            with gr.Row():
                review_action = gr.Radio(["Approve", "Override"], value="Approve", label="Reviewer")
                override_to = gr.Dropdown(["keep", "rebook", "overnight"], label="Override to", value=None)
                review_button = gr.Button("Submit review")
            reveal_button = gr.Button("Show what happened")
            reveal_box = gr.Markdown()
        with gr.Accordion("Details (what both components returned)", open=False):
            details = gr.JSON(label="Outputs")
        run_button.click(on_run, raw_input, [risk_box, decision_box, message_box, details, status, request_id], api_name="run")
        up.click(lambda rid: on_feedback(rid, +1), request_id, None, api_name=False)
        down.click(lambda rid: on_feedback(rid, -1), request_id, None, api_name=False)
        review_button.click(on_review, [request_id, review_action, override_to], None, api_name=False)
        reveal_button.click(on_reveal, request_id, reveal_box, api_name=False)

    with gr.Tab("Monitoring"):
        refresh = gr.Button("Refresh")
        alert_box = gr.Markdown()
        summary_table = gr.Dataframe(label="Summary", interactive=False)
        quality_plot = gr.LinePlot(x="time", y="value", color="signal", label="Quality over time", height=300)
        drift_table = gr.Dataframe(label=f"Drift: PSI of the last {monitor.WINDOW} requests against the reference set", interactive=False)
        gr.Markdown("### Learning the act-now cut-off (RL)\nOne learner per hub and context (same-day rebooking available, "
                    "or acting would mean an overnight). Simulated = the warm start from replaying "
                    "Jan-Mar 2026 (bandit.py caps it at 20 cases per arm); real = rewards revealed in this app, weighted "
                    "for the demo sample's over-share of misses.")
        rl_table = gr.Dataframe(label="Per cut-off: simulated warm start vs real app rewards", interactive=False)
        rl_plot = gr.BarPlot(x="cut-off", y="P(best)", color="learner", label="Chance each cut-off is the best, now", height=250, y_lim=[0, 1])
        gr.Markdown(f"<small>{LOG_TARGET}</small>")
        outputs = [alert_box, summary_table, quality_plot, drift_table, rl_table, rl_plot]
        refresh.click(on_refresh, None, outputs, api_name=False)
        demo.load(on_refresh, None, outputs, api_name=False)


if __name__ == "__main__":
    # Render gives the port in $PORT; locally it is 7860.
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
