"""The Network replay tab: a real day at one hub, played back on a fast clock.

Each connection is scored by the risk model when its inbound flight takes off, the rules
version of the agent picks the action (no LLM calls in a replay: it would be slow and cost
money), and the cost is settled when the inbound flight really lands, against what happened.
"""

import pandas as pd

import pipeline
from ui import geo

DEFAULT = ("ORD", "2026-03-13")  # 29 connections, 20 missed: the model beats the rule by the widest margin
STEP_MIN = 6  # simulated minutes per tick at 1x


def _cost(act: bool, missed: bool) -> float:
    if act:
        return pipeline.MISS_COST_EUR * (1 - pipeline.EARLY_SAVING) if missed else pipeline.FALSE_ALARM_COST_EUR
    return pipeline.MISS_COST_EUR if missed else 0.0


def day_choices(hub: str) -> list[tuple[str, str]]:
    c = pipeline.connections().reset_index()
    g = c[c["hub"] == hub].groupby("date")["missed"].agg(["size", "sum"]).reset_index()
    g = g[g["size"] >= 8]
    return [(f"{pd.Timestamp(r.date):%a %-d %b %Y} · {r.size} connections · {r.sum} missed", str(r.date)) for r in g.itertuples()]


def load(hub: str, date: str) -> dict:
    c = pipeline.connections()
    rows = c[(c["hub"] == hub) & (c["date"].astype(str) == date)]
    clf, meta = pipeline.model()
    risks = clf.predict_proba(rows[meta["features"]].astype(float))[:, 1] if len(rows) else []
    events = []
    for (conn_id, row), risk in zip(rows.iterrows(), risks):
        row = row.copy()
        row["hub"] = str(row["hub"])
        a = pipeline.component_a(row)
        act = bool(risk >= pipeline.FLAG_AT)
        decision, new_flight = "keep", ""
        if act:
            b = pipeline._fallback_agent(row, a, "replay")
            decision, new_flight = b["decision"], b.get("new_flight", "")
        sched_arr = pipeline._minutes(row["in_sched_arr"])
        missed = bool(row["missed"])
        rule_act = bool(row["naive_margin_min"] < 0)
        events.append({
            "id": conn_id, "in_flight": row["in_flight"], "origin": row["in_origin"], "dest": row["out_dest"],
            "out_flight": row["out_flight"], "out_dep": pipeline._minutes(row["out_sched_dep"]),
            "dep": sched_arr - float(row["in_sched_block_min"]) + float(row["in_dep_delay_min"]),
            "arr": sched_arr + float(row["outcome_in_arr_delay_min"]), "delay": int(row["in_dep_delay_min"]),
            "risk": float(risk), "act": act, "rule_act": rule_act, "missed": missed,
            "decision": decision, "new_flight": new_flight,
            "cost_none": _cost(False, missed), "cost_model": _cost(act, missed), "cost_rule": _cost(rule_act, missed),
        })
    if not events:
        return {"hub": hub, "date": date, "events": [], "start": 0, "end": 1, "clock": 0}
    start = int(min(e["dep"] for e in events) // 30 * 30) - 30
    # The replay ends by 01:00; a flight delayed past that (it happens) is settled at the end.
    end = min(int(max(max(e["arr"], e["out_dep"]) for e in events)) + 30, 25 * 60)
    for e in events:
        e["dep"], e["arr"] = min(e["dep"], end - 20), min(e["arr"], end - 10)
    return {"hub": hub, "date": date, "events": events, "start": start, "end": end, "clock": start}


def advance(state: dict, speed: float) -> tuple[dict, bool]:
    """Move the clock on one tick. Returns (state, still running)."""
    clock = min(state["clock"] + STEP_MIN * speed, state["end"])
    return {**state, "clock": clock}, clock < state["end"]


def _hh(minutes: float) -> str:
    return pipeline._hhmm(minutes)[:5]


def _risk_color(risk: float) -> str:
    return geo.RED if risk >= pipeline.REVIEW_BAND[1] else geo.AMBER if risk >= pipeline.REVIEW_BAND[0] else geo.SKY


def totals(state: dict) -> dict:
    t = state["clock"]
    ev = state["events"]
    took_off = [e for e in ev if e["dep"] <= t]
    landed = [e for e in ev if e["arr"] <= t]
    return {
        "in_air": sum(1 for e in took_off if e["arr"] > t),
        "scored": len(took_off),
        "flagged": sum(e["act"] for e in took_off),
        "settled": len(landed),
        "misses": sum(e["missed"] for e in landed),
        "caught": sum(e["act"] and e["missed"] for e in landed),
        "false_alarms": sum(e["act"] and not e["missed"] for e in landed),
        "saved": sum(e["cost_none"] - e["cost_model"] for e in landed),
        "saved_rule": sum(e["cost_none"] - e["cost_rule"] for e in landed),
    }


# --- views ---------------------------------------------------------------------------

def map_view(state: dict) -> str:
    ev, hub, t = state["events"], state["hub"], state["clock"]
    h = geo.xy(hub)
    pts = [h] + [geo.xy(c) for e in ev for c in (e["origin"], e["dest"]) if geo.xy(c) and not geo.is_inset(c)]
    vb = geo.viewbox(pts, pad=0.06, min_w=420)
    s = vb[2] / 700
    back, front = [], []
    for e in ev:
        o = geo.xy(e["origin"])
        d = None if geo.is_inset(e["dest"]) else geo.xy(e["dest"])
        if o is None or e["dep"] > t:
            continue
        color = _risk_color(e["risk"])
        if e["arr"] > t:  # in the air
            frac = (t - e["dep"]) / max(e["arr"] - e["dep"], 1)
            back.append(f'<path d="{geo.arc(o, h, 0.18)}" fill="none" stroke="{color}" stroke-width="{1.8 * s:.2f}" stroke-opacity=".9"/>')
            x, y, ang = geo.point_on(o, h, frac, 0.18)
            front.append(geo.plane(x, y, ang, s, color="#fff" if not e["act"] else color, size=1.1))
            if e["act"]:
                front.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{9 * s:.1f}" fill="none" stroke="{color}" stroke-width="{1.2 * s:.2f}">'
                             f'<animate attributeName="r" values="{6 * s:.1f};{14 * s:.1f}" dur="1.2s" repeatCount="indefinite"/>'
                             f'<animate attributeName="opacity" values="1;0" dur="1.2s" repeatCount="indefinite"/></circle>')
            front.append(f'<text x="{o[0]:.1f}" y="{o[1] - 6 * s:.1f}" fill="#fff" font-size="{10 * s:.1f}" font-weight="700" text-anchor="middle" '
                         f'paint-order="stroke" stroke="#07074a" stroke-width="{2.5 * s:.1f}">{e["origin"]}</text>')
        else:  # landed: show what happened to the connection
            back.append(f'<path d="{geo.arc(o, h, 0.18)}" fill="none" stroke="{color}" stroke-width="{1 * s:.2f}" stroke-opacity=".28"/>')
            if d is not None:
                if e["act"]:
                    back.append(f'<path d="{geo.arc(h, d, -0.18)}" fill="none" stroke="{geo.GREEN}" stroke-width="{1.4 * s:.2f}" stroke-opacity=".85"/>')
                elif e["missed"]:
                    back.append(f'<path d="{geo.arc(h, d, 0.18)}" fill="none" stroke="{geo.RED}" stroke-width="{1.3 * s:.2f}" '
                                f'stroke-dasharray="{4 * s:.1f} {3 * s:.1f}" stroke-opacity=".9"/>')
                else:
                    back.append(f'<path d="{geo.arc(h, d, 0.18)}" fill="none" stroke="{geo.SKY}" stroke-width="{1 * s:.2f}" stroke-opacity=".45"/>')
            front.append(f'<circle cx="{o[0]:.1f}" cy="{o[1]:.1f}" r="{2.4 * s:.1f}" fill="#fff" fill-opacity=".7"/>')
    svg = (geo.svg_open(vb) + "".join(back) + "".join(front)
           + geo.airport_marker(hub, s * 1.3, hub=True, sub=geo.city(hub)) + "</svg>")
    legend = (f'<span><i style="background:{geo.SKY}"></i>low risk</span><span><i style="background:{geo.AMBER}"></i>review band</span>'
              f'<span><i style="background:{geo.RED}"></i>flagged</span><span><i style="background:{geo.GREEN}"></i>rebooked</span>'
              f'<span><i style="background:{geo.RED};height:2px"></i>missed, not caught</span>')
    return (f'<div class="cr-map">{svg}<div class="caption">{geo.city(hub)} · {pd.Timestamp(state["date"]):%A %-d %B %Y}'
            f'<span>Replay of real flights · {len(ev)} connections in the demo set</span></div><div class="legend">{legend}</div></div>')


def kpis(state: dict) -> str:
    k = totals(state)
    span = max(state["end"] - state["start"], 1)
    progress = (state["clock"] - state["start"]) / span
    return f"""<div class="cr-kpis">
<div class="cr-kpi navy"><span>Hub clock</span><b>{_hh(state['clock'])}</b><div class="cr-progress"><i style="width:{progress:.0%}"></i></div></div>
<div class="cr-kpi"><span>In the air</span><b>{k['in_air']}</b><small>{k['scored']} scored at take-off</small></div>
<div class="cr-kpi blue"><span>Flagged by model</span><b>{k['flagged']}</b><small>acted on before landing</small></div>
<div class="cr-kpi green"><span>Misses caught</span><b>{k['caught']}<small> / {k['misses']}</small></b><small>of misses so far</small></div>
<div class="cr-kpi red"><span>False alarms</span><b>{k['false_alarms']}</b><small>changed but would have made it</small></div>
<div class="cr-kpi green"><span>Cost avoided</span><b>€{k['saved']:,.0f}</b><small>vs doing nothing · rule: €{k['saved_rule']:,.0f}</small></div>
</div>"""


def feed(state: dict) -> str:
    t = state["clock"]
    items = []
    for e in state["events"]:
        if e["dep"] <= t:
            if e["act"]:
                plan = (f'→ <b>{"rebook " + e["new_flight"] if e["decision"] == "rebook" else "overnight, " + e["new_flight"]}</b>'
                        if e["new_flight"] else "→ <b>to the desk</b>")
            else:
                plan = "→ keep"
            items.append((e["dep"], f'✈ <b>{e["in_flight"]}</b> {e["origin"]} took off {e["delay"]:+d} min · risk '
                                    f'<b style="color:{_risk_color(e["risk"]) if e["risk"] >= .3 else "#12805c"}">{e["risk"]:.0%}</b> {plan}'))
        if e["arr"] <= t:
            if e["act"] and e["missed"]:
                v = '<b style="color:#12805c">caught ✔</b> would have missed'
            elif e["act"]:
                v = '<b style="color:#c8102e">false alarm</b> would have made it'
            elif e["missed"]:
                v = '<b style="color:#c8102e">missed ✘</b> rebooked after landing'
            else:
                v = '<b style="color:#12805c">made it ✔</b>'
            items.append((e["arr"] + 0.01, f'🛬 <b>{e["in_flight"]}</b> landed · {e["out_flight"]} to {e["dest"]}: {v}'))
    items.sort(key=lambda x: -x[0])
    if not items:
        body = '<div class="cr-empty">Press <b>Play</b> to start the day.</div>'
    else:
        body = '<ul class="cr-feed">' + "".join(f'<li><span class="t">{_hh(ts)}</span><span>{text}</span></li>' for ts, text in items[:14]) + "</ul>"
    return f'<div class="cr-card"><h3>Live decisions</h3>{body}</div>'


def chart(state: dict) -> str:
    """Cumulative cost avoided over the day, model vs the desk rule, up to the clock."""
    ev = sorted(state["events"], key=lambda e: e["arr"])
    start, end, t = state["start"], state["end"], state["clock"]
    w, h, pl, pr, pt, pb = 640, 190, 46, 14, 14, 26
    final_model = sum(e["cost_none"] - e["cost_model"] for e in ev)
    final_rule = sum(e["cost_none"] - e["cost_rule"] for e in ev)
    lo = min(0, final_model, final_rule, *[0])
    hi = max(1, final_model, final_rule) * 1.12
    X = lambda m: pl + (m - start) / max(end - start, 1) * (w - pl - pr)  # noqa: E731
    Y = lambda v: pt + (hi - v) / (hi - lo) * (h - pt - pb)  # noqa: E731

    def series(key):
        pts, total = [(X(start), Y(0))], 0.0
        for e in ev:
            if e["arr"] > t:
                break
            pts.append((X(e["arr"]), Y(total)))
            total += e["cost_none"] - e[key]
            pts.append((X(e["arr"]), Y(total)))
        pts.append((X(t), Y(total)))
        return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts), total
    model_pts, model_now = series("cost_model")
    rule_pts, rule_now = series("cost_rule")
    grid = ""
    for i in range(4):
        v = lo + (hi - lo) * i / 3
        grid += (f'<line x1="{pl}" x2="{w - pr}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#e2e6f0"/>'
                 f'<text x="{pl - 6}" y="{Y(v) + 4:.1f}" font-size="10.5" fill="#5b6478" text-anchor="end">€{v:,.0f}</text>')
    hours = ""
    for m in range((start // 120 + 1) * 120, end, 120):
        hours += f'<text x="{X(m):.1f}" y="{h - 8}" font-size="10.5" fill="#5b6478" text-anchor="middle">{_hh(m)}</text>'
    svg = f"""<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Open Sans, Arial">
{grid}{hours}<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{pt}" y2="{h - pb}" stroke="#f2a900" stroke-width="2"/>
<polyline points="{rule_pts}" fill="none" stroke="#9aa3b8" stroke-width="2" stroke-dasharray="5 4"/>
<polyline points="{model_pts}" fill="none" stroke="#1414d2" stroke-width="3" stroke-linejoin="round"/></svg>"""
    legend = (f'<div class="cr-legend"><span><i style="background:#1414d2"></i>Risk model + agent: <b>€{model_now:,.0f}</b></span>'
              f'<span><i style="background:#9aa3b8"></i>Desk rule: <b>€{rule_now:,.0f}</b></span>'
              f'<span>Settled when each inbound flight lands · estimated with the business-case costs</span></div>')
    return f'<div class="cr-card"><h3>Cost avoided today vs doing nothing</h3>{svg}{legend}</div>'


def views(state: dict) -> tuple[str, str, str, str]:
    return map_view(state), kpis(state), feed(state), chart(state)


def note() -> str:
    return ('<div class="cr-muted" style="margin:4px 2px 12px">A replay of a real day from the 2026 test months. Each inbound flight is scored when it '
            f'takes off; connections at {pipeline.FLAG_AT:.0%} risk or more are acted on by the rules version of the agent (live Gemini runs on the Ops desk). '
            'Outcomes and euros are settled from the real arrival times. The demo set holds a sample of each day\'s connections, not all of them.</div>')
