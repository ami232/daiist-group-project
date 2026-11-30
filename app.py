"""
The app: an App tab and a Monitoring tab. `uv run python app.py`

The logic lives in pipeline.py (vision.py -> nutriscore.py -> agent.py); this file
wires it to the interface and the logs. `serve()` and the `/run` endpoint (one photo)
are what check.py calls.
"""

import html
import os
import tempfile
import time

import gradio as gr
from PIL import Image, ImageOps

import env
import logbook
import monitor
import pipeline

env.load_env()
LOG_TARGET = logbook.start()

TITLE = "Antojo sin culpa"
DESCRIPTION = ("Haz una foto a tu snack favorito: leemos la etiqueta, estimamos su **Nutri-Score** "
               "y te proponemos algo de sabor parecido con mejor nota, a ser posible de nuestra marca propia.")

COLORS = {"A": "#038141", "B": "#85BB2F", "C": "#FECB02", "D": "#EE8100", "E": "#E63E11"}


def serve(raw_input: str) -> dict:
    """Run one request through the pipeline, log it, and return the logged record."""
    started = time.perf_counter()
    result = pipeline.run(raw_input)
    return logbook.log_request(result | {"latency_s": round(time.perf_counter() - started, 3)})


def join_photos(back: str | None, front: str | None) -> str:
    """The pack's back (with the table) and, optionally, its front, side by side in one image."""
    paths = [p for p in (front, back) if p]
    if len(paths) == 1:
        return paths[0]
    ims = [ImageOps.exif_transpose(Image.open(p)).convert("RGB") for p in paths]
    h = min(1200, max(im.height for im in ims))
    ims = [im.resize((max(1, int(im.width * h / im.height)), h)) for im in ims]
    out = Image.new("RGB", (sum(im.width for im in ims) + 12, h), "white")
    x = 0
    for im in ims:
        out.paste(im, (x, 0))
        x += im.width + 12
    f = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    out.save(f.name, quality=90)
    return f.name


# --- App tab -----------------------------------------------------------------

def grade_badge(grade: str | None, confidence: float | None) -> str:
    letters = "".join(
        f'<span style="display:inline-block;width:{"54px" if g == grade else "34px"};height:{"54px" if g == grade else "34px"};'
        f'line-height:{"54px" if g == grade else "34px"};text-align:center;border-radius:8px;margin:0 2px;'
        f'font:700 {"30px" if g == grade else "18px"} sans-serif;color:#fff;background:{COLORS[g]};'
        f'opacity:{1 if g == grade else 0.35};vertical-align:middle">{g}</span>'
        for g in "ABCDE")
    conf = f'<div style="margin-top:6px;font-size:13px">Nutri-Score estimado · seguridad del modelo {confidence:.0%}</div>' if confidence else ""
    return f'<div><div style="display:flex;align-items:center">{letters}</div>{conf}</div>'


def render(record: dict) -> tuple[str, str, dict, str]:
    o = record["outputs"]
    if o.get("status") == "review":
        label = o.get("vision") or {}
        printed = label.get("printed_nutriscore")

        if printed in ("A", "B", "C", "D", "E"):
            badge = f"<div>Nutri-Score leído en el envase: <b>{printed}</b></div>"
        else:
            badge = "<div>Nutri-Score pendiente de revisión</div>"

        msg = "<p>La recomendación queda pendiente hasta que se revise la estimación.</p>"
        status = (
            f"⚠️ **Pendiente de revisión humana** · {record['latency_s']} s · "
            f"€{record['cost_eur']:.4f} · {record['tokens']} tokens"
        )
        return badge, msg, label, status
    pred = o.get("nutriscore")
    badge = grade_badge(pred["grade"], pred["confidence"]) if pred else '<div style="font-size:15px">Sin Nutri-Score</div>'
    swap = o.get("agent") or {}
    cards = "".join(
        f'<li><b>{html.escape(str(s["name"]))}</b> · {html.escape(str(s["brand"]))} '
        f'<span style="background:{COLORS[s["nutriscore"]]};color:#fff;border-radius:4px;padding:0 6px;font-weight:700">{s["nutriscore"]}</span>'
        f'{" · <i>marca propia</i>" if s["own_brand"] else ""}</li>'
        for s in swap.get("suggestions", []))
    msg = f'<p style="font-size:17px">{html.escape(o.get("message", ""))}</p>' + (f"<ul>{cards}</ul>" if cards else "")
    if record["review"]:
        why = "; ".join(o.get("review_reasons", []))
        status = f"⚠️ **Lo revisa una persona antes de darlo por bueno** ({why})."
    elif o.get("status") == "out_of_scope":
        status = "🚫 Fuera de alcance: no se aplica el Nutri-Score."
    else:
        status = "✅ Resuelto automáticamente."
    status += f"  ·  {record['latency_s']} s · €{record['cost_eur']:.4f} · {record['tokens']} tokens"
    return badge, msg, o.get("vision") or {}, status


def on_run(raw_input):
    """/run: one photo (file path). Used by check.py and the API."""
    if raw_input is None or not str(raw_input).strip():
        raise gr.Error("Sube primero una foto del envase.")
    try:
        record = serve(raw_input)
    except pipeline.llm.MissingKey as error:
        raise gr.Error(str(error))
    return (*render(record), record["id"])


def on_run_ui(back, front):
    if not back and not front:
        raise gr.Error("Sube al menos una foto del envase, mejor la de la tabla nutricional.")
    return on_run(join_photos(back, front))


def on_feedback(request_id, value):
    if not request_id:
        gr.Warning("Primero analiza un producto.")
        return
    logbook.log_feedback(request_id, value)
    gr.Info("¡Gracias por tu opinión!")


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
    return alert_text, monitor.summary(logs), monitor.quality(logs), drift_table, monitor.grades(logs)


with gr.Blocks(title=TITLE) as demo:
    gr.Markdown(f"# 🥨 {TITLE}\n{DESCRIPTION}\n\n<small>Prototipo universitario con datos de Open Food Facts. No es consejo médico.</small>")
    if missing := env.missing():
        gr.Markdown(f"⚠️ **Missing environment variables:** {', '.join(missing)}. See SETUP.md.")

    with gr.Tab("App"):
        request_id = gr.State("")
        with gr.Row():
            back = gr.Image(type="filepath", label="📷 Tabla nutricional (parte de atrás)", sources=["upload", "webcam"], height=300)
            front = gr.Image(type="filepath", label="📷 Parte delantera (opcional)", sources=["upload", "webcam"], height=300)
        run_button = gr.Button("Analizar", variant="primary")
        badge = gr.HTML()
        suggestion = gr.HTML()
        status = gr.Markdown()
        with gr.Row():
            up = gr.Button("👍 Me sirve")
            down = gr.Button("👎 No me sirve")
        with gr.Accordion("Lo que hemos leído en la etiqueta", open=False):
            reading = gr.JSON(label="Lectura de la etiqueta (componente 1)")
        outs = [badge, suggestion, reading, status, request_id]
        run_button.click(on_run_ui, [back, front], outs, api_name=False)
        # The one-photo endpoint for check.py and API clients
        api_photo = gr.Image(type="filepath", visible=False)
        api_button = gr.Button(visible=False)
        api_button.click(on_run, api_photo, outs, api_name="run")
        up.click(lambda rid: on_feedback(rid, +1), request_id, None, api_name=False)
        down.click(lambda rid: on_feedback(rid, -1), request_id, None, api_name=False)

    with gr.Tab("Monitoring"):
        refresh = gr.Button("Refresh")
        alert_box = gr.Markdown()
        summary_table = gr.Dataframe(label="Summary", interactive=False)
        quality_plot = gr.LinePlot(x="time", y="value", color="signal", label="Quality over time", height=300)
        drift_table = gr.Dataframe(label=f"Drift: PSI of the last {monitor.WINDOW} requests against the reference set", interactive=False)
        grade_table = gr.Dataframe(label="Predicted Nutri-Score: reference set vs live requests (share)", interactive=False)
        gr.Markdown(f"<small>{LOG_TARGET}</small>")
        outputs = [alert_box, summary_table, quality_plot, drift_table, grade_table]
        refresh.click(on_refresh, None, outputs, api_name=False)
        demo.load(on_refresh, None, outputs, api_name=False)


if __name__ == "__main__":
    # Render gives the port in $PORT; locally it is 7860.
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
