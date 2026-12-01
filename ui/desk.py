"""The Ops desk tab: one connection, what both components decided, and what the passenger sees."""

from datetime import date as Date, timedelta
from html import escape

import pandas as pd

import pipeline
from ui import geo
from ui.brand import data_uri

DECISIONS = {
    "keep": ("✓", "Keep the booking", "#e7f6ef", "#12805c"),
    "rebook": ("↻", "Rebook now", "#eef0ff", "#1414d2"),
    "overnight": ("☾", "Plan an overnight", "#e9e9f7", "#0a0a5c"),
    "out_of_scope": ("⊘", "Not a connection I can help with", "#f0f1f5", "#5b6478"),
}
TOOL_LABELS = {
    "rebooking_policy": "Read the rebooking policy",
    "compare_costs": "Compared the cost of keeping vs acting",
    "find_next_flights": "Searched the United schedule",
    "submit_decision": "Submitted the decision",
}


def _risk_color(risk: float) -> str:
    if risk >= pipeline.REVIEW_BAND[1]:
        return "#c8102e"
    if risk >= pipeline.REVIEW_BAND[0]:
        return "#b25e00"
    return "#12805c"


def _min(hhmm) -> int:
    return pipeline._minutes(str(hhmm))


def _hhmm(minutes: float) -> str:
    return pipeline._hhmm(minutes)[:5]


def departed_at(row) -> str:
    """When the inbound flight actually took off: the moment the decision is made."""
    return _hhmm(_min(row["in_sched_arr"]) - float(row["in_sched_block_min"]) + float(row["in_dep_delay_min"]))


def costs(risk: float) -> tuple[float, float]:
    """Expected € of keeping the booking vs acting now (the agent's compare_costs tool)."""
    keep = risk * pipeline.MISS_COST_EUR
    act = risk * pipeline.MISS_COST_EUR * (1 - pipeline.EARLY_SAVING) + (1 - risk) * pipeline.FALSE_ALARM_COST_EUR
    return keep, act


def new_departure(row, b: dict) -> tuple[str, str] | None:
    """(date, hh:mm) of the flight the agent moved the passenger to, from the schedule."""
    flight = b.get("new_flight")
    if not flight:
        return None
    s = pipeline.schedule()
    day = Date.fromisoformat(str(row["date"]))
    days = [str(day), str(day + timedelta(days=1))]
    hit = s[(s["hub"] == row["hub"]) & (s["flight"] == flight) & (s["dest"] == row["out_dest"]) & (s["date"].astype(str).isin(days))]
    if b.get("decision") == "overnight":
        hit = hit.sort_values("date", ascending=False)
    if hit.empty:
        return None
    first = hit.iloc[0]
    return str(first["date"]), str(first["sched_dep"])[:5]


def _nice_date(iso: str, with_weekday=True) -> str:
    d = Date.fromisoformat(str(iso))
    return d.strftime("%A %-d %B" if with_weekday else "%-d %b")


# --- placeholders -------------------------------------------------------------------

def empty_card(text: str) -> str:
    return f'<div class="cr-card"><div class="cr-empty">{text}</div></div>'


def empty_strip() -> str:
    return ('<div class="cr-card"><h3>Connection</h3><div class="cr-empty">Pick an inbound flight that is running late and press '
            '<b>Check connection</b>. The risk model scores it the moment it takes off, the agent plans what to do, and the passenger '
            'gets the plan before landing.</div></div>')


def empty_phone() -> str:
    return phone_frame("09:41", "", '<div class="cr-notif"><div class="head">'
                       f'<img src="{data_uri("united_globe.png")}"/>United · now</div>'
                       '<b class="t">Connection Rescue</b>Passenger notifications appear here once a connection is checked.</div>')


# --- flight strip -------------------------------------------------------------------

def flight_strip(row, a: dict, b: dict) -> str:
    spare = a["minutes_to_spare"]
    delay = int(row["in_dep_delay_min"])
    changed = b.get("decision") in ("rebook", "overnight")
    chips = [
        ("Departed", f"{departed_at(row)}", f"{'+' if delay >= 0 else ''}{delay} min", "warn" if delay >= 15 else ""),
        ("Estimated arrival", a["estimated_arrival"][:5], f"scheduled {row['in_sched_arr']}", ""),
        ("Connection departs", a["connection_departs"][:5], row["out_flight"], ""),
        ("Minutes to spare", f"{spare:+d}", f"after {pipeline.MCT} min minimum connection", "bad" if spare < 0 else "ok"),
    ]
    chip_html = "".join(f'<div class="cr-chip {cls}">{label}<b>{value}</b>{sub}</div>' for label, value, sub, cls in chips)
    hub_city = geo.city(row["hub"])
    return f"""<div class="cr-card"><h3>Connection · {_nice_date(row['date'])} · hub {hub_city}</h3>
<div class="cr-strip">
  <div class="ap"><b>{row['in_origin']}</b><span>{geo.city(row['in_origin'])}</span></div>
  <div class="leg"><b>{row['in_flight']}</b><div class="line"></div>left {delay:+d} min late</div>
  <div class="ap hub"><b>{row['hub']}</b><span>{hub_city}</span></div>
  <div class="leg"><b>{row['out_flight']}</b> {row['out_sched_dep']}<div class="line {'bad' if changed else ''}"></div>{'will be missed' if changed else 'connection'}</div>
  <div class="ap"><b>{row['out_dest']}</b><span>{geo.city(row['out_dest'])}</span></div>
</div><div class="cr-chips">{chip_html}</div></div>"""


# --- route map ----------------------------------------------------------------------

def route_map(row, a: dict, b: dict, new_dep) -> str:
    codes = [row["in_origin"], row["hub"], row["out_dest"]]
    points = [geo.xy(c) for c in codes]
    if any(p is None for p in points):
        return ""
    o, h, d = points
    vb = geo.viewbox(points)
    s = vb[2] / 700
    decision = b.get("decision")
    changed = decision in ("rebook", "overnight")
    inbound = geo.arc(o, h, 0.2, away=d)
    original = geo.arc(h, d, 0.2, away=o)
    parts = [geo.svg_open(vb)]
    parts.append(f'<path d="{inbound}" fill="none" stroke="{geo.GOLD}" stroke-width="{2.6 * s:.2f}" stroke-linecap="round" filter="url(#glow)"/>')
    if changed:
        parts.append(f'<path d="{original}" fill="none" stroke="{geo.RED}" stroke-width="{2 * s:.2f}" stroke-dasharray="{6 * s:.1f} {5 * s:.1f}" opacity=".9"/>')
        new = geo.arc(h, d, 0.42, away=o)
        n = 2000 * s  # longer than any route: the line is drawn in after the inbound plane lands
        parts.append(f'<path d="{new}" fill="none" stroke="{geo.GREEN}" stroke-width="{2.6 * s:.2f}" stroke-linecap="round" filter="url(#glow)" '
                     f'stroke-dasharray="{n:.0f}"><animate attributeName="stroke-dashoffset" values="{n:.0f};{n:.0f};0" '
                     f'keyTimes="0;.6;1" dur="4.4s" fill="freeze"/></path>')
        parts.append(geo.moving_plane(inbound, s, 0.2, 2.6, color="#fff"))
        parts.append(geo.moving_plane(new, s, 3.0, 2.8, color=geo.GREEN))
        mx, my, _ = geo.point_on(h, d, 0.5, 0.2, away=o)
        parts.append(geo.tag(mx, my, f"✕ {row['out_flight']} {row['out_sched_dep']}", s, geo.RED))
        nx, ny, _ = geo.point_on(h, d, 0.5, 0.42, away=o)
        when = new_dep[1] if new_dep else ""
        if decision == "overnight" and new_dep:
            when = f"tomorrow {new_dep[1]}"
        parts.append(geo.tag(nx, ny, f"{b.get('new_flight', '')} {when}".strip(), s, geo.GREEN))
        if decision == "overnight":
            parts.append(f'<text x="{h[0]:.1f}" y="{h[1] + 30 * s:.1f}" font-size="{20 * s:.1f}" text-anchor="middle">🌙</text>'
                         f'<text x="{h[0]:.1f}" y="{h[1] + 44 * s:.1f}" font-size="{10 * s:.1f}" fill="#fff" text-anchor="middle">hotel tonight</text>')
    else:
        parts.append(f'<path d="{original}" fill="none" stroke="{geo.SKY}" stroke-width="{2.4 * s:.2f}" stroke-linecap="round"/>')
        parts.append(geo.moving_plane(inbound, s, 0.2, 2.6))
        parts.append(geo.moving_plane(original, s, 3.0, 2.6, color=geo.SKY))
    ix, iy, _ = geo.point_on(o, h, 0.5, 0.2, away=d)
    parts.append(geo.tag(ix, iy, f"{row['in_flight']} {int(row['in_dep_delay_min']):+d} min", s, geo.GOLD))
    left_of = lambda p, q: "end" if p[0] < q[0] else "start"  # noqa: E731
    parts.append(geo.airport_marker(row["in_origin"], s, sub=geo.city(row["in_origin"]), anchor=left_of(o, h)))
    parts.append(geo.airport_marker(row["out_dest"], s, sub=geo.city(row["out_dest"]), anchor=left_of(d, h)))
    parts.append(geo.airport_marker(row["hub"], s * 1.15, hub=True, sub=geo.city(row["hub"]),
                                    anchor="start" if d[0] >= h[0] else "end"))
    parts.append("</svg>")
    legend = (f'<i style="background:{geo.GOLD}"></i>Inbound (late)'
              + (f'<span><i style="background:{geo.RED}"></i>Original connection</span><span><i style="background:{geo.GREEN}"></i>New plan</span>'
                 if changed else f'<span><i style="background:{geo.SKY}"></i>Connection kept</span>'))
    return f'<div class="cr-map">{"".join(parts)}<div class="legend"><span>{legend}</span></div></div>'


# --- right-hand cards ------------------------------------------------------------------

def risk_card(a: dict) -> str:
    risk = a["risk"]
    cut = a.get("cutoff", pipeline.FLAG_AT)  # the act-now cut-off used for this case (bandit.py)
    low, high = pipeline.REVIEW_BAND
    color = _risk_color(risk)
    verdict = "Flagged: likely to miss" if a["flagged"] else ("In the review band" if risk >= low else "Likely to make it")
    return f"""<div class="cr-card"><h3>Component A · risk model</h3>
<div class="cr-risk"><div class="big" style="color:{color}">{risk:.0%}</div><div><b>{verdict}</b><div class="cr-muted">chance of missing the connection</div></div></div>
<div class="cr-gauge"><div class="thr" style="left:{cut:.0%}"></div><div class="marker" style="left:{min(risk, .995):.1%}"></div>
<div class="tick" style="left:{low / 2:.0%}">safe</div><div class="tick" style="left:{cut:.0%}">act at {cut:.0%}</div>
<div class="tick" style="left:{(high + 1) / 2:.0%}">likely miss</div></div>
<div class="cr-muted">Gradient boosting on what is known at take-off: departure delay, taxi time, scheduled slack, the connecting plane's previous leg and hub congestion. Amber band ({low:.0%}–{high:.0%}) goes to a person.</div></div>"""


def cost_card(a: dict) -> str:
    keep, act = costs(a["risk"])
    top = max(keep, act, 1)
    better_act = act < keep
    diff = abs(keep - act)
    msg = (f"Acting now saves about <b>€{diff:,.0f}</b> per passenger (expected)" if better_act
           else f"Keeping the booking is cheaper by about <b>€{diff:,.0f}</b> per passenger")
    return f"""<div class="cr-card"><h3>Expected cost per passenger</h3><div class="cr-bars">
<div class="row"><span>Keep booking</span><div class="bar"><i style="width:{keep / top:.0%};background:#c8102e"></i></div><span class="val">€{keep:,.0f}</span></div>
<div class="row"><span>Act now</span><div class="bar"><i style="width:{act / top:.0%};background:#1414d2"></i></div><span class="val">€{act:,.0f}</span></div></div>
<div class="cr-saving" style="background:{'#e7f6ef' if better_act else '#f3f5fa'};color:{'#0b5a40' if better_act else '#2b3550'}">{msg}</div>
<div class="cr-muted" style="margin-top:8px">Assumptions: a miss handled after landing costs €{pipeline.MISS_COST_EUR}; acting early saves {pipeline.EARLY_SAVING:.0%} of it; rebooking someone who would have made it costs €{pipeline.FALSE_ALARM_COST_EUR}. Break-even risk {pipeline.BREAK_EVEN_RISK:.0%} on these averages; the desk acts at <b>{a.get('cutoff', pipeline.FLAG_AT):.0%}</b> for this case, a cut-off learned from past outcomes that also counts what the rebooking itself costs (a hotel night or a cheap same-day flight).</div></div>"""


def decision_card(row, b: dict, new_dep) -> str:
    icon, label, bg, fg = DECISIONS.get(b.get("decision"), ("?", str(b.get("decision")), "#f0f1f5", "#5b6478"))
    detail = ""
    if b.get("new_flight"):
        when = f"{_nice_date(new_dep[0], False)} {new_dep[1]}" if new_dep else ""
        detail = f"{escape(b['new_flight'])} to {row['out_dest']} · {when}"
    elif b.get("decision") == "keep" and "out_flight" in row:
        detail = f"{row['out_flight']} to {row['out_dest']} at {row['out_sched_dep']}"
    mode = b.get("mode", "")
    who = (f"Gemini agent · {escape(b.get('model', ''))}" if mode == "gemini"
           else "No agent needed (low risk)" if mode.startswith("low risk") else "Rules fallback")
    return f"""<div class="cr-card"><h3>Component B · rebooking agent</h3>
<div class="cr-decision"><div class="icon" style="background:{bg};color:{fg}">{icon}</div>
<div class="what" style="color:{fg}">{label}<small>{detail}</small></div></div>
<div class="cr-reason">{escape(b.get('reason_for_desk', ''))}</div>
<div class="cr-chips"><span class="cr-pill">{who}</span>{f'<span class="cr-pill">confidence: {escape(str(b["confidence"]))}</span>' if b.get('confidence') else ''}</div></div>"""


def banner(record: dict) -> str:
    b = record["outputs"]["component_b"]
    meta = (f'<span class="cr-pill">{record["latency_s"]:.1f} s</span>'
            f'<span class="cr-pill">€{record["cost_eur"]:.4f}</span>'
            f'<span class="cr-pill">{record["tokens"]:,} tokens</span>')
    if record["review"]:
        reasons = "; ".join(escape(r) for r in b.get("review_reasons", []))
        return f'<div class="cr-banner warn"><span class="ico">⚠️</span><div><b>Sent to a person for review</b><br>{reasons}.<div class="meta">{meta}</div></div></div>'
    return f'<div class="cr-banner ok"><span class="ico">✅</span><div><b>Handled automatically</b><br>The plan goes straight to the passenger.<div class="meta">{meta}</div></div></div>'


# --- decision trace ------------------------------------------------------------------

def trace(row, a: dict, b: dict, record: dict) -> str:
    steps = []
    delay = int(row["in_dep_delay_min"])
    steps.append(("gold", "✈", "Operations feed", f"{row['in_flight']} took off from {row['in_origin']} at {departed_at(row)}",
                  f"{delay:+d} min late, taxi-out {int(row['in_taxi_out_min'])} min · connecting passengers on {row['out_flight']} to {row['out_dest']}"))
    if "risk" in a:
        steps.append(("", "A", "Risk model",
                      f"Scored {a['risk']:.0%} risk of missing{' · flagged' if a['flagged'] else ''}",
                      f"Estimated arrival {a['estimated_arrival'][:5]}, {a['minutes_to_spare']:+d} min to spare after the {pipeline.MCT}-min minimum connection"))
    mode = b.get("mode", "")
    keep_cost, act_cost = costs(a.get("risk", 0))
    if b.get("tool_calls"):
        for call in b["tool_calls"]:
            name, args = call.get("tool"), call.get("args", {})
            what = TOOL_LABELS.get(name, name)
            if name == "compare_costs":
                detail = f"Keep €{keep_cost:,.0f} vs act now €{act_cost:,.0f} (expected, per passenger)"
            elif name == "find_next_flights":
                detail = f"Flights to {escape(str(args.get('destination', row['out_dest'])))} from {escape(str(args.get('earliest_departure', '')))}"
            elif name == "submit_decision":
                detail = f"{escape(str(args.get('decision', '')))} {escape(str(args.get('new_flight', '')))}".strip()
            else:
                detail = "35-min minimum connection; rebook the same day if possible, otherwise overnight with a hotel"
            steps.append(("", "B", "Gemini agent", what, f'<code>{escape(str(name))}</code> {detail}'))
    elif mode.startswith("low risk"):
        steps.append(("grey", "B", "Agent skipped", f"Risk under {pipeline.AGENT_FROM:.0%} with time to spare", "No LLM call needed: saves cost and latency"))
    elif "risk" in a:
        why = mode[mode.find("(") + 1:-1] if "(" in mode else mode
        steps.append(("grey", "B", "Rules fallback", "Same tools and rules, no LLM", escape(why)))
        if b.get("decision") in ("rebook", "overnight"):
            steps.append(("", "B", "Rules fallback", TOOL_LABELS["find_next_flights"],
                          f"Earliest feasible flight to {row['out_dest']}: <b>{escape(b.get('new_flight', ''))}</b>"))
    if record["review"]:
        steps.append(("warn", "!", "Review gate", "Held for a person on the desk", "; ".join(escape(r) for r in b.get("review_reasons", []))))
    else:
        steps.append(("ok", "✓", "Review gate", "Passed all checks", "Not in the review band, flight exists in the schedule, hub trained"))
    steps.append(("ok" if not record["review"] else "grey", "✉", "Passenger app",
                  "Message sent before landing" if not record["review"] else "Message drafted, waiting for approval",
                  f"Decided in {record['latency_s']:.1f} s"))
    items = "".join(f'<li><div class="dot {cls}">{icon}</div><div class="who">{who}</div><div class="what">{what}</div>'
                    f'<div class="detail">{detail}</div></li>' for cls, icon, who, what, detail in steps)
    return f'<div class="cr-card"><h3>Decision trace</h3><ul class="cr-trace">{items}</ul></div>'


# --- passenger phone -----------------------------------------------------------------

def phone_frame(clock: str, date_text: str, body: str) -> str:
    return f"""<div class="cr-phone-wrap"><div class="cr-phone"><div class="screen">
<div class="notch"></div><img class="globe" src="{data_uri('united_globe.png')}"/>
<div class="status"><span>{clock}</span><span>✈︎ ▂▄▆ ▮</span></div>
<div class="clock">{clock}</div><div class="date">{date_text}</div>{body}</div></div></div>"""


def phone(row, b: dict, review: bool, new_dep) -> str:
    decision = b.get("decision")
    titles = {
        "keep": f"You're on track to {geo.city(row['out_dest'])}",
        "rebook": f"New flight to {geo.city(row['out_dest'])}: {b.get('new_flight', '')}",
        "overnight": f"Overnight in {geo.city(row['hub'])} · hotel arranged",
        "out_of_scope": "We're looking into your trip",
    }
    body = (f'<div class="cr-notif"><div class="head"><img src="{data_uri("united_globe.png")}"/>United · now</div>'
            f'<b class="t">{escape(titles.get(decision, "Trip update"))}</b>{escape(b.get("reply", ""))}</div>')
    if decision in ("rebook", "overnight", "keep") and "out_flight" in row:
        flight = b.get("new_flight") or row["out_flight"]
        dep_date, dep_time = new_dep if new_dep else (str(row["date"]), str(row["out_sched_dep"]))
        body += f"""<div class="cr-pass"><div class="top"><span>BOARDING PASS</span><span>{escape(flight)}</span></div>
<div class="route"><b>{row['hub']}</b><span>✈</span><b>{row['out_dest']}</b></div>
<div class="grid"><div><span>Date</span><b>{_nice_date(dep_date, False)}</b></div><div><span>Departs</span><b>{dep_time}</b></div>
<div><span>Gate</span><b>{'see app' if decision != 'keep' else 'B12'}</b></div></div><div class="barcode"></div></div>"""
    if review:
        body = '<div class="cr-hold">⏳ Draft held for desk review: not sent yet</div>' + body
    return phone_frame(departed_at(row), _nice_date(row["date"]), body)


# --- ground truth ----------------------------------------------------------------------

def truth(row, a: dict, b: dict) -> str:
    if "missed" not in row:
        return empty_card("No ground truth for this input.")
    arr = _min(row["in_sched_arr"]) + float(row["outcome_in_arr_delay_min"])
    out = _min(row["out_sched_dep"]) + float(row["outcome_out_dep_delay_min"])
    missed = bool(row["missed"])
    diverted = bool(row["outcome_in_diverted"])
    margin = int(out - arr - pipeline.MCT)
    acted = b.get("decision") in ("rebook", "overnight")
    m, e, f = pipeline.MISS_COST_EUR, pipeline.EARLY_SAVING, pipeline.FALSE_ALARM_COST_EUR
    if acted and missed:
        verdict, cls = f"✔ Right call: the passenger would have missed it. Acting early saved about €{m * e:,.0f} compared with fixing it after landing.", "ok"
    elif acted:
        verdict, cls = f"✘ False alarm: the passenger would have made it. Cost of an unnecessary change ≈ €{f}.", "bad"
    elif missed:
        verdict, cls = f"✘ Missed: the passenger is rebooked only after landing (≈ €{m}).", "bad"
    else:
        verdict, cls = "✔ Right call: the passenger made the connection; no one was disturbed.", "ok"
    chips = [
        ("Inbound actually landed", "diverted" if diverted else _hhmm(arr), f"{int(row['outcome_in_arr_delay_min']):+d} min vs schedule"),
        ("Connection actually left", _hhmm(out), f"{int(row['outcome_out_dep_delay_min']):+d} min vs schedule"),
        ("Real time to spare", f"{margin:+d} min", f"after the {pipeline.MCT}-min minimum"),
        ("Outcome", "Missed" if missed else "Made it", "from BTS on-time data"),
    ]
    chip_html = "".join(f'<div class="cr-chip {"bad" if (label == "Outcome" and missed) else ""}">{label}<b>{v}</b>{sub}</div>' for label, v, sub in chips)
    colors = {"ok": ("#e7f6ef", "#0b5a40"), "bad": ("#fdecee", "#8a0b20")}[cls]
    return (f'<div class="cr-card"><h3>What really happened</h3><div class="cr-truth">{chip_html}</div>'
            f'<div class="cr-verdict" style="background:{colors[0]};color:{colors[1]}">{verdict}</div>'
            f'<div class="cr-muted" style="margin-top:8px">The components never see these numbers: they are revealed afterwards from the real flight records.</div></div>')


# --- everything for one request ------------------------------------------------------------

def render(record: dict) -> dict:
    a, b = record["outputs"]["component_a"], record["outputs"]["component_b"]
    conn_id = record["input_summary"].split(":")[0]
    if "risk" not in a or conn_id not in pipeline.connections().index:
        msg = empty_card("This input is not a connection on today's list, so it was not scored. A person on the desk will look at it.")
        return {"strip": msg, "map": "", "trace": "", "cards": decision_card({}, b, None),
                "phone": phone_frame("09:41", "", f'<div class="cr-notif"><b class="t">We\'re looking into your trip</b>{escape(b.get("reply", ""))}</div>'),
                "banner": banner(record), "truth": ""}
    row = pipeline.connections().loc[conn_id].copy()
    row["hub"] = str(row["hub"])
    new_dep = new_departure(row, b)
    return {
        "strip": flight_strip(row, a, b),
        "map": route_map(row, a, b, new_dep),
        "trace": trace(row, a, b, record),
        "cards": risk_card(a) + cost_card(a) + decision_card(row, b, new_dep),
        "phone": phone(row, b, record["review"], new_dep),
        "banner": banner(record),
        "truth": truth(row, a, b),
    }
