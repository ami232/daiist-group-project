"""The Monitoring tab: KPI tiles, alerts, decision mix, drift bars and the latest requests."""

from html import escape

import pandas as pd

import monitor

MIX_COLORS = {"keep": "#12805c", "rebook": "#1414d2", "overnight": "#0a0a5c", "out_of_scope": "#9aa3b8"}
MIX_LABELS = {"keep": "Keep", "rebook": "Rebook", "overnight": "Overnight", "out_of_scope": "Out of scope"}


def _b(o) -> dict:
    return (o or {}).get("component_b", {}) if isinstance(o, dict) else {}


def _a(o) -> dict:
    return (o or {}).get("component_a", {}) if isinstance(o, dict) else {}


def _mode(v) -> str:
    v = (v or {}).get("component_b", "") if isinstance(v, dict) else ""
    if v.startswith("rules-fallback"):
        return "fallback"
    if v.startswith("no-agent"):
        return "no agent"
    return "gemini" if v and v != "-" else "out of scope"


def alerts(fired: list[str], has_reference: bool) -> str:
    if not has_reference:
        return ('<div class="cr-banner warn"><span class="ico">⚠️</span><div><b>No reference set yet</b><br>'
                'Run <code>uv run python main.py reference</code> and commit <code>monitoring/</code>.</div></div>')
    if fired:
        items = "".join(f"<li>{escape(m).replace('`', '')}</li>" for m in fired)
        return f'<div class="cr-banner bad"><span class="ico">🚨</span><div><b>{len(fired)} alert{"s" if len(fired) > 1 else ""}</b><ul style="margin:4px 0 0 18px;padding:0">{items}</ul></div></div>'
    return ('<div class="cr-banner ok"><span class="ico">✅</span><div><b>All systems normal</b><br>'
            f'No drift and no feedback alert over the last {monitor.WINDOW} requests.</div></div>')


def kpis(logs: pd.DataFrame) -> str:
    if logs.empty:
        return '<div class="cr-kpis"><div class="cr-kpi"><span>Requests</span><b>0</b><small>no traffic yet</small></div></div>'
    rated = logs["feedback"].dropna().astype(float)
    modes = logs["versions"].map(_mode)
    lat = logs["latency_s"].astype(float)
    tiles = [
        ("navy", "Requests", f"{len(logs):,}", f"since {logs['timestamp'].min():%d %b}"),
        ("green", "Automated", f"{1 - logs['review'].mean():.0%}", "no person needed"),
        ("", "Sent to review", f"{logs['review'].mean():.0%}", f"{int(logs['review'].sum())} requests"),
        ("blue", "Latency p50 / p95", f"{lat.median():.1f}s", f"p95 {lat.quantile(.95):.1f}s"),
        ("", "Cost per request", f"€{logs['cost_eur'].mean():.4f}", f"total €{logs['cost_eur'].sum():.2f}"),
        ("red" if (modes == "fallback").mean() > .2 else "", "Fallback rate", f"{(modes == 'fallback').mean():.0%}", "Gemini unavailable"),
        ("", "Feedback", f"{(rated > 0).mean():.0%} 👍" if len(rated) else "–", f"{len(rated)} rated"),
    ]
    return '<div class="cr-kpis">' + "".join(
        f'<div class="cr-kpi {cls}"><span>{label}</span><b>{value}</b><small>{sub}</small></div>' for cls, label, value, sub in tiles) + "</div>"


def mix(logs: pd.DataFrame) -> str:
    if logs.empty:
        return '<div class="cr-card"><h3>Decision mix</h3><div class="cr-empty">No decisions yet.</div></div>'
    decisions = logs["outputs"].map(lambda o: _b(o).get("decision", "out_of_scope")).value_counts()
    total = decisions.sum()
    bar = "".join(f'<i style="width:{n / total:.1%};background:{MIX_COLORS.get(k, "#9aa3b8")}">{n / total:.0%}</i>'
                  for k, n in decisions.items() if n)
    legend = "".join(f'<span><i style="background:{MIX_COLORS.get(k, "#9aa3b8")}"></i>{MIX_LABELS.get(k, k)} · {n}</span>'
                     for k, n in decisions.items())
    modes = logs["versions"].map(_mode).value_counts()
    mode_text = " · ".join(f"{k}: {v}" for k, v in modes.items())
    risks = logs["outputs"].map(lambda o: _a(o).get("risk")).dropna().astype(float)
    hist = ""
    if len(risks):
        counts = pd.cut(risks, bins=[i / 10 for i in range(11)], include_lowest=True).value_counts(sort=False)
        top = max(counts.max(), 1)
        for (interval, n), i in zip(counts.items(), range(10)):
            color = "#c8102e" if i >= 5 else "#e39100" if i >= 3 else "#6cace4"
            hist += f'<div title="{interval}: {n}" style="flex:1;display:flex;flex-direction:column;justify-content:end;align-items:center;gap:3px">' \
                    f'<div style="width:100%;height:{70 * n / top:.0f}px;background:{color};border-radius:4px 4px 0 0"></div>' \
                    f'<span style="font-size:10px;color:#5b6478">{i * 10}%</span></div>'
    return (f'<div class="cr-card"><h3>Decision mix</h3><div class="cr-mix">{bar}</div><div class="cr-legend">{legend}</div>'
            f'<div class="cr-muted" style="margin-top:8px">Who decided: {mode_text}</div>'
            f'<h3 style="margin-top:18px !important">Risk scores served</h3><div style="display:flex;gap:4px;height:92px;align-items:end">{hist}</div></div>')


def drift(table: pd.DataFrame | None, n_live: int) -> str:
    if table is None or table.empty:
        return '<div class="cr-card"><h3>Drift</h3><div class="cr-empty">No reference set.</div></div>'
    quiet = n_live < monitor.MIN_WINDOW
    top = max(float(table["psi"].max()), float(table["threshold"].max()), 0.01) * 1.15
    rows = ""
    for r in table.itertuples():
        color = "#c8102e" if r.alert else "#e39100" if r.psi > r.threshold * .6 else "#12805c"
        rows += (f'<div class="row"><span>{escape(r.feature)}</span><div class="track"><i style="width:{r.psi / top:.0%};background:{color}"></i>'
                 f'<div class="thr" style="left:{r.threshold / top:.0%}"></div></div><b style="text-align:right;color:{color}">{r.psi:.2f}</b></div>')
    sub = (f"Waiting for {monitor.MIN_WINDOW} requests ({n_live} so far)." if quiet
           else f"PSI of the last {min(n_live, monitor.WINDOW)} requests against the reference set; the dashed line is the alert threshold.")
    return f'<div class="cr-card cr-drift"><h3>Drift by feature</h3><div class="cr-muted" style="margin-bottom:6px">{sub}</div>{rows}</div>'


def recent(logs: pd.DataFrame, n: int = 10) -> str:
    if logs.empty:
        return ""
    rows = ""
    for r in logs.tail(n).iloc[::-1].itertuples():
        a, b = _a(r.outputs), _b(r.outputs)
        risk = a.get("risk")
        decision = b.get("decision", "")
        color = MIX_COLORS.get(decision, "#9aa3b8")
        fb = {1: "👍", -1: "👎"}.get(r.feedback if pd.notna(r.feedback) else 0, "")
        rows += (f'<tr><td style="white-space:nowrap">{r.timestamp:%d %b %H:%M}</td><td>{escape(str(r.input_summary))[:90]}</td>'
                 f'<td><b>{"–" if risk is None else f"{risk:.0%}"}</b></td>'
                 f'<td><span class="cr-pill" style="background:{color}1a;color:{color}">{MIX_LABELS.get(decision, decision)} {escape(b.get("new_flight", "") or "")}</span></td>'
                 f'<td>{"⚠️ review" if r.review else "auto"}</td><td>{float(r.latency_s):.1f}s</td><td>{fb}</td></tr>')
    return (f'<div class="cr-card"><h3>Latest requests</h3><table class="cr-table"><tr><th>Time (UTC)</th><th>Connection</th><th>Risk</th>'
            f'<th>Decision</th><th>Gate</th><th>Latency</th><th></th></tr>{rows}</table></div>')
