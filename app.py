"""
The app: an App tab and a Monitoring tab. `uv run python app.py`

Keep the logic in pipeline.py (or your own modules); this file only wires it to
the interface and the logs. Keep `serve()` and the `/run` endpoint: check.py
calls `serve()` locally and `/run` on your deployed app, with one input from
eval/cases.csv (text, or a file path).
"""

import html
import os
import time
from pathlib import Path

import gradio as gr

import curator
import env
import logbook
import monitor
import pipeline
import rl

env.load_env()
LOG_TARGET = logbook.start()

TITLE = "Art Discovery Engine"
DESCRIPTION = ("For museum curators and researchers: upload a photo of a painting and the engine "
               "reads it (style, motifs, colour and light), places it in the Prado collection "
               "(likely school, period and genre), proposes related works and hidden connections, "
               "and drafts a small exhibition around it that balances curatorial coherence with the "
               "visitors it can be expected to draw. Unsure cases are sent to a curator.")
EXAMPLES = sorted(str(p) for p in Path("eval/inputs").glob("ex_*.jpg"))


def serve(raw_input: str, lam: float | None = None, k: int | None = None) -> dict:
    """Run one request through the pipeline, log it, and return the logged record.

    lam / k (exhibition visitor weight and size) are optional: the website sends the
    values its controls show; the Gradio app and check.py use the curator's defaults."""
    started = time.perf_counter()
    style = rl.choose()
    extra = {k_: v for k_, v in (("lam", lam), ("k", k)) if v is not None}
    result = pipeline.run(raw_input, style=style, **extra)
    result["versions"] = result["versions"] | {"ranking_policy": rl.VERSION}
    return logbook.log_request(result | {"latency_s": round(time.perf_counter() - started, 3)})


# --- App tab -----------------------------------------------------------------

def _context_md(ctx: dict, decision: dict) -> str:
    if decision["out_of_scope"]:
        return "### Not recognised as a painting from this collection\nA curator will look at it."
    lines = ["| | Prediction | Confidence | Alternatives |", "|---|---|---|---|"]
    for t in ("school", "period", "genre"):
        c = ctx[t]
        alts = ", ".join(f"{k} {v:.0%}" for k, v in list(c["top3"].items())[1:])
        lines.append(f"| **{t.title()}** | {c['label']} | {c['prob']:.0%} | {alts} |")
    return "\n".join(lines)


def _motifs_md(a: dict) -> str:
    m = a["motifs"]
    if m["status"] in ("no_key", ) or m["status"].startswith("error"):
        return f"_Motif reading unavailable ({html.escape(m['status'][:60])}); ranking uses style only._"
    if not m["tags"]:
        return "_No motifs from the vocabulary detected._"
    return " ".join(f"`{k.replace('_', ' ')} {v:.0%}`" for k, v in
                    sorted(m["tags"].items(), key=lambda kv: -kv[1]))


def _cards(items: list[dict], hidden: bool = False) -> str:
    if not items:
        return "<p><i>None above the threshold.</i></p>"
    out = ['<div style="display:flex;flex-wrap:wrap;gap:12px">']
    for it in items:
        img = (f'<img src="{html.escape(it["thumb_url"])}" style="width:100%;height:150px;object-fit:cover;'
               f'border-radius:6px" loading="lazy">' if it.get("thumb_url") else
               '<div style="height:150px;display:flex;align-items:center;justify-content:center;'
               'background:#8882;border-radius:6px"><small>image not shown (rights)</small></div>')
        why = f'<br><b>{html.escape(it["why"])}</b>' if hidden and it.get("why") else ""
        motifs = (f'<br>shared: {html.escape(", ".join(it["shared_motifs"]))}' if it.get("shared_motifs") else "")
        link = f' · <a href="{html.escape(it["page"])}" target="_blank">source</a>' if it.get("page") else ""
        out.append(
            f'<div style="width:180px;font-size:12px;line-height:1.35">{img}'
            f'<b>{html.escape(str(it["title"] or "Untitled")[:70])}</b><br>{html.escape(str(it["creator"] or "Anonymous"))}'
            f' · {it["date"] or "?"}<br>{html.escape(str(it["school"] or "school unknown"))} · '
            f'{html.escape(str(it["genre"] or "genre unknown"))}'
            f'<br>link {it["link_prob"]:.0%} · {it["catalogue_number"] or ""}{link}{motifs}{why}</div>')
    out.append("</div>")
    return "".join(out)


def on_run(raw_input):
    if raw_input is None or not str(raw_input).strip():
        raise gr.Error("Upload an image of a painting first.")
    try:
        record = serve(raw_input)
    except ValueError as e:
        raise gr.Error(str(e))
    out = record["outputs"]
    b, d = out["component_b"], out["decision"]
    if d["review"]:
        status = "⚠️ **Sent to a curator for review:** " + "; ".join(d["reasons"]) + "."
    else:
        status = "✅ Confident enough to use as a research lead."
    status += (f"  \n<small>Ranking style: {b['style']} · latency {record['latency_s']} s · "
               f"cost €{record['cost_eur']:.5f} · request {record['id'][:8]}</small>")
    return (_context_md(b["context"], d), _motifs_md(out["component_a"]),
            _cards(b["related"]), _cards(b["hidden_connections"], hidden=True),
            status, out, record["id"], out.get("component_c", {}).get("query_id", ""))


def _fmt_int(v):
    return "–" if v is None else f"{int(v):,}"


def _collection_md(c: dict | None) -> str:
    if c is None:
        return "_No exhibition proposed: the painting is not recognised as part of this collection._"
    p, p0 = c.get("payoff") or {}, (c.get("curatorial_only") or {}).get("payoff") or {}
    if p.get("status") != "ok":
        vis, vis0 = "_payoff model not built_", "–"
    else:
        vis = f"**{_fmt_int(p['visitors'])}** (80 %: {_fmt_int(p['lo80'])}–{_fmt_int(p['hi80'])})"
        vis0 = _fmt_int(p0.get("visitors"))
    cap = f"{p['capture']:.1%}" if p.get("capture") else "–"
    cap0 = f"{p0['capture']:.1%}" if p0.get("capture") else "–"
    n_changed = len(c.get("changed_by_payoff") or [])
    lines = [f"**Theme:** {html.escape(c.get('theme') or '')}", "",
             f"| | This proposal (weight on visitors {c['lambda']:.2f}) | Curatorial only (weight 0) |",
             "|---|---|---|",
             f"| Coherence (0–1) | {c['coherence']} | {c['curatorial_only']['coherence']} |",
             f"| Expected visitors, {p.get('days', 90)}-day show in sala C or D | {vis} | {vis0} |",
             f"| Share of museum visitors who would see it | {cap} | {cap0} |", "",
             ("Closest past Prado shows: " + "; ".join(
                 f"{html.escape(str(x['title']))} ({x['visitors']:,} visitors, {x['vs_expected']:+.0%} vs. what its room "
                 "and length predict)" for x in p.get("similar_past_shows", [])) + "." if p.get("similar_past_shows") else ""),
             "",
             (f"The visitor term changed **{n_changed}** of the {c['k']} works." if n_changed
              else "The visitor term did not change the selection: the most coherent set is also the best bet."),
             f"<small>Guardrails: only the {curator.POOL_SIZE} works most connected to your painting are eligible; "
             f"visitors can weigh at most {curator.MAX_LAMBDA:.0%} of the score; ≤ {curator.MAX_PER_ARTIST} works "
             "per artist; at least one lesser-known work (no Wikipedia article). Expected visitors: a model of the "
             "share of museum visitors who see a show, fitted on the 16 exhibitions the Prado counted in its "
             "Jerónimos rooms in 2022–2025 (room, run length, and how shows with similar content did), times the "
             "museum's projected attendance. It is typically off by about ×1.25: treat it as an order of magnitude. "
             "Within a room, shows built around famous names did not draw more visitors, so fame is not rewarded."
             "</small>"]
    return "\n".join(lines)


def _collection_cards(c: dict | None) -> str:
    if not c or not c.get("works"):
        return ""
    for w in c["works"]:
        w["why"] = f"{w['role']} · coherence {w['coherence']:.2f}"
    return _cards(c["works"], hidden=True)


def on_rebuild(query_id, lam, k):
    if not query_id:
        return _collection_md(None), ""
    c = pipeline.rebuild_collection(query_id, lam, int(k))
    if c is None:
        return "_Run the painting again to rebuild the exhibition (the request has expired)._", ""
    return _collection_md(c), _collection_cards(c)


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
    return (alert_text, monitor.summary(logs), monitor.quality(logs), drift_table,
            monitor.feature_over_time(logs), monitor.prediction_mix(logs), rl.policy_table(logs))


with gr.Blocks(title=TITLE) as demo:
    gr.Markdown(f"# {TITLE}\n{DESCRIPTION}")
    if missing := env.missing():
        gr.Markdown(f"⚠️ **Missing environment variables:** {', '.join(missing)}. See SETUP.md.")

    with gr.Tab("App"):
        request_id = gr.State("")
        query_id = gr.State("")
        with gr.Row():
            with gr.Column(scale=1):
                raw_input = gr.Image(type="filepath", label="Painting (photo or scan)", height=360)
                run_button = gr.Button("Find connections", variant="primary")
                if EXAMPLES:
                    gr.Examples(EXAMPLES, raw_input, label="Examples (public-domain Prado works and one non-painting)")
            with gr.Column(scale=2):
                status = gr.Markdown()
                context_md = gr.Markdown(label="Where it fits")
                gr.Markdown("**Motifs read by the vision model**")
                motifs_md = gr.Markdown()
        gr.Markdown("### Most related works in the collection")
        related_html = gr.HTML()
        gr.Markdown("### Hidden connections: close in style, far in school or time")
        hidden_html = gr.HTML()
        gr.Markdown("### A small exhibition around it\n"
                    "Works chosen for how well they hang together with your painting and with each other, "
                    "and, with the weight below, for the visitors such a show can be expected to draw.")
        with gr.Row():
            lam = gr.Slider(0, curator.MAX_LAMBDA, value=curator.DEFAULT_LAMBDA, step=0.05,
                            label="Weight on expected visitors (0 = purely curatorial)")
            n_works = gr.Slider(4, 8, value=curator.DEFAULT_K, step=1, label="Number of works")
            rebuild = gr.Button("Rebuild exhibition")
        collection_md = gr.Markdown()
        collection_html = gr.HTML()
        gr.Markdown("Were these connections useful?")
        with gr.Row():
            up = gr.Button("👍 Useful")
            down = gr.Button("👎 Not useful")
        with gr.Accordion("Raw output (both components)", open=False):
            raw_json = gr.JSON()
        run_button.click(on_run, raw_input,
                         [context_md, motifs_md, related_html, hidden_html, status, raw_json, request_id, query_id],
                         api_name="run").success(on_rebuild, [query_id, lam, n_works],
                                                 [collection_md, collection_html], api_name=False)
        rebuild.click(on_rebuild, [query_id, lam, n_works], [collection_md, collection_html], api_name=False)
        up.click(lambda rid: on_feedback(rid, +1), request_id, None, api_name=False)
        down.click(lambda rid: on_feedback(rid, -1), request_id, None, api_name=False)

    with gr.Tab("Monitoring"):
        refresh = gr.Button("Refresh")
        alert_box = gr.Markdown()
        summary_table = gr.Dataframe(label="Summary", interactive=False)
        quality_plot = gr.LinePlot(x="time", y="value", color="signal", label="Quality over time", height=300)
        drift_table = gr.Dataframe(label=f"Drift: PSI of the last {monitor.WINDOW} requests against the reference set", interactive=False)
        feature_plot = gr.LinePlot(x="time", y="value", color="feature",
                                   label="Input features per request (brightness, colour, sharpness, similarity)", height=300)
        mix_table = gr.Dataframe(label="Predicted school mix of the last requests (an output drift view)", interactive=False)
        policy_table = gr.Dataframe(label="Ranking-style bandit (Thompson sampling): posterior per style", interactive=False)
        gr.Markdown(f"<small>{LOG_TARGET}</small>")
        outputs = [alert_box, summary_table, quality_plot, drift_table, feature_plot, mix_table, policy_table]
        refresh.click(on_refresh, None, outputs, api_name=False)
        demo.load(on_refresh, None, outputs, api_name=False)


if __name__ == "__main__":
    # The website (web.py, site/) is served at /, with this Gradio app mounted underneath:
    # its /run endpoint still answers check.py, and its interface is at /gradio.
    # Render gives the port in $PORT; locally it is 7860.
    import uvicorn

    import web
    uvicorn.run(web.create(demo), host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))
