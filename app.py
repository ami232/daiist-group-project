"""
The app: an Ops desk, a Network replay and a Monitoring tab. `uv run python app.py`

Keep the logic in pipeline.py (or your own modules); this file only wires it to
the interface and the logs. Keep `serve()` and the `/run` endpoint: check.py
calls `serve()` locally and `/run` on your deployed app, with one input from
eval/cases.csv (text, or a file path). The look lives in ui/.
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
from ui import brand, control_room, desk, geo, replay

env.load_env()
os.environ.setdefault("RL_BANDIT", "on")  # the live app learns its act-now cut-off; evaluate.py and the drift demo keep 40%
LOG_TARGET = logbook.start()

TITLE = "Connection Rescue"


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


# --- Ops desk ---------------------------------------------------------------------

def on_run(raw_input):
    if raw_input is None or not str(raw_input).strip():
        raise gr.Error("Pick a connection first.")
    record = serve(raw_input)
    v = desk.render(record)
    return v["strip"], v["map"], v["trace"], v["cards"], v["banner"], v["phone"], v["truth"], record["outputs"], record["id"]


def on_feedback(request_id, value):
    if not request_id:
        gr.Warning("Check a connection first.")
        return
    logbook.log_feedback(request_id, value)
    gr.Info("Thanks for the feedback.")


# --- RL: the reviewer's call and the outcome as the learner's reward (bandit.py) ------

def on_review(request_id, action, override_decision):
    record = _record(request_id) if request_id else None
    if not record:
        raise gr.Error("Check a connection first.")
    if not record.get("review"):
        gr.Warning("This case was handled automatically; no review needed.")
        return
    if action == "Override" and not override_decision:
        raise gr.Error("Pick the decision you would take instead.")
    bandit.record_review(record, "override" if action == "Override" else "approve",
                         override_decision if action == "Override" else "")
    gr.Info("Review logged.")


def on_reward(request_id):
    record = _record(request_id) if request_id else None
    if not record or "risk" not in record["outputs"].get("component_a", {}):
        raise gr.Error("Check a connection on the list first.")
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
    return (f"The passenger {what}. Action executed: **{event['executed_action']}**{' (reviewer override)' if event['overridden'] else ''} · "
            f"its own cost €{event['action_cost_eur']:.0f} · reward **€{event['reward_eur']:.1f}** "
            f"for the {event['arm']:.0%} cut-off. {note}")


def _rl_views():
    try:
        return bandit.monitoring_table(), bandit.p_best_frame()
    except Exception as error:  # noqa: BLE001 - the RL views must never break the Monitoring tab
        return pd.DataFrame([{"error": f"{type(error).__name__}: {error}"}]), None


# --- Network replay ------------------------------------------------------------------

SPEEDS = {"1×": 1, "2×": 2, "4×": 4}


def on_hub(hub):
    choices = replay.day_choices(hub)
    return gr.Dropdown(choices=choices, value=choices[-1][1] if choices else None)


def on_load_day(hub, date):
    state = replay.load(hub, date)
    return (state, *replay.views(state), gr.Timer(active=False))


def on_tick(state, speed):
    state, running = replay.advance(state, SPEEDS.get(speed, 1))
    return (state, *replay.views(state), gr.Timer(active=running))


def on_play(state):
    if state["clock"] >= state["end"]:
        state = {**state, "clock": state["start"]}
    return state, gr.Timer(active=True)


# --- Monitoring ----------------------------------------------------------------------

def on_refresh():
    logs = logbook.load()
    reference = monitor.load_reference()
    fired = monitor.alerts(logs, reference) if not logs.empty else []
    live = monitor.live_features(logs) if not logs.empty else None
    if reference is not None and live is not None and len(logs) >= monitor.MIN_WINDOW:
        drift_table = monitor.drift(reference, live)
    else:
        drift_table = monitor.drift(reference, reference.head(0)) if reference is not None else None
    return (control_room.alerts(fired, reference is not None), control_room.kpis(logs), control_room.mix(logs),
            control_room.drift(drift_table, len(logs)), monitor.quality(logs), control_room.recent(logs), *_rl_views())


# --- Layout ----------------------------------------------------------------------------

with gr.Blocks(title=TITLE, fill_width=True) as demo:
    gr.HTML(brand.header(brand.status_pill(env.missing())), padding=False)

    with gr.Tabs(elem_classes="cr-tabs"):
        with gr.Tab("Ops desk"):
            request_id = gr.State("")
            with gr.Row(elem_classes="cr-picker"):
                raw_input = gr.Dropdown(
                    choices=pipeline.demo_choices(), label="Inbound flight running late → connection",
                    allow_custom_value=True, filterable=True, scale=6,
                )
                run_button = gr.Button("Check connection ✈", variant="primary", scale=1, size="lg")
            with gr.Row(equal_height=False):
                with gr.Column(scale=5, min_width=420):
                    strip_html = gr.HTML(desk.empty_strip())
                    map_html = gr.HTML(geo.network_map(pipeline.connections()))
                    trace_html = gr.HTML()
                with gr.Column(scale=3, min_width=320):
                    banner_html = gr.HTML()
                    cards_html = gr.HTML(desk.empty_card("The risk score, the expected cost and the agent's decision appear here."))
                    with gr.Accordion("What really happened (reveal)", open=False):
                        truth_html = gr.HTML()
                    with gr.Accordion("Learning the act-now cut-off (RL)", open=False):
                        gr.Markdown("If the case was sent to review, approve or override it. Then count what really happened "
                                    "as the learner's reward: that is how the act-now cut-off improves.")
                        with gr.Row():
                            review_action = gr.Radio(["Approve", "Override"], value="Approve", label="Reviewer", scale=2)
                            override_to = gr.Dropdown(["keep", "rebook", "overnight"], label="Override to", value=None, scale=1)
                        review_button = gr.Button("Submit review", size="sm")
                        reward_button = gr.Button("Count the outcome for the learner", size="sm", variant="primary")
                        reward_box = gr.Markdown()
                with gr.Column(scale=2, min_width=310):
                    phone_html = gr.HTML(desk.empty_phone())
                    with gr.Row(elem_classes="cr-feedback"):
                        up = gr.Button("👍 Right call", size="sm")
                        down = gr.Button("👎 Wrong call", size="sm")
            with gr.Accordion("Technical details (what both components returned)", open=False):
                details = gr.JSON(label="Outputs")
            run_button.click(on_run, raw_input,
                             [strip_html, map_html, trace_html, cards_html, banner_html, phone_html, truth_html, details, request_id],
                             api_name="run")
            up.click(lambda rid: on_feedback(rid, +1), request_id, None, api_name=False)
            down.click(lambda rid: on_feedback(rid, -1), request_id, None, api_name=False)
            review_button.click(on_review, [request_id, review_action, override_to], None, api_name=False)
            reward_button.click(on_reward, request_id, reward_box, api_name=False)

        with gr.Tab("Network replay"):
            first = replay.load(*replay.DEFAULT)
            replay_state = gr.State(first)
            timer = gr.Timer(0.7, active=False)
            with gr.Row(elem_classes="cr-picker"):
                hub = gr.Radio(["ORD", "DEN"], value=replay.DEFAULT[0], label="Hub", scale=1)
                day = gr.Dropdown(replay.day_choices(replay.DEFAULT[0]), value=replay.DEFAULT[1], label="Day", scale=3)
                speed = gr.Radio(list(SPEEDS), value="2×", label="Speed", scale=1)
                play = gr.Button("▶ Play", variant="primary", scale=1)
                pause = gr.Button("⏸ Pause", scale=1)
                reset = gr.Button("↺ Reset", scale=1)
            gr.HTML(replay.note())
            views = replay.views(first)
            kpi_html = gr.HTML(views[1])
            with gr.Row(equal_height=False):
                with gr.Column(scale=3):
                    replay_map = gr.HTML(views[0])
                    chart_html = gr.HTML(views[3])
                with gr.Column(scale=2):
                    feed_html = gr.HTML(views[2])
            replay_out = [replay_state, replay_map, kpi_html, feed_html, chart_html, timer]
            hub.change(on_hub, hub, day, api_name=False)
            day.change(on_load_day, [hub, day], replay_out, api_name=False)
            reset.click(on_load_day, [hub, day], replay_out, api_name=False)
            play.click(on_play, replay_state, [replay_state, timer], api_name=False)
            pause.click(lambda: gr.Timer(active=False), None, timer, api_name=False)
            timer.tick(on_tick, [replay_state, speed], replay_out, api_name=False, show_progress="hidden")

        with gr.Tab("Monitoring"):
            with gr.Row():
                gr.HTML('<div class="cr-muted" style="padding-top:10px">Live logs from every request on the Ops desk.</div>')
                refresh = gr.Button("↻ Refresh", size="sm", scale=0)
            alert_html = gr.HTML()
            kpi_tiles = gr.HTML()
            with gr.Row(equal_height=False):
                with gr.Column(scale=1):
                    mix_html = gr.HTML()
                with gr.Column(scale=1):
                    drift_html = gr.HTML()
            quality_plot = gr.LinePlot(x="time", y="value", color="signal", label="Quality over time", height=280)
            recent_html = gr.HTML()
            gr.Markdown("### Learning the act-now cut-off (RL)\nOne learner per hub and context (same-day rebooking available, "
                        "or acting would mean an overnight). Simulated = the warm start from replaying Jan-Mar 2026 "
                        "(capped at 20 cases per arm); real = outcomes counted on the Ops desk, weighted for the demo "
                        "sample's over-share of misses.")
            rl_table = gr.Dataframe(label="Per cut-off: simulated warm start vs real rewards", interactive=False)
            rl_plot = gr.BarPlot(x="cut-off", y="P(best)", color="learner", label="Chance each cut-off is the best, now",
                                 height=250, y_lim=[0, 1])
            outputs = [alert_html, kpi_tiles, mix_html, drift_html, quality_plot, recent_html, rl_table, rl_plot]
            refresh.click(on_refresh, None, outputs, api_name=False)
            demo.load(on_refresh, None, outputs, api_name=False)

    gr.HTML(brand.footer(LOG_TARGET))


if __name__ == "__main__":
    # Render gives the port in $PORT; locally it is 7860.
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)),
                theme=brand.THEME, css=brand.CSS, js=brand.FORCE_LIGHT)
