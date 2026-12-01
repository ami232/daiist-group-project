"""
The app: an App tab and a Monitoring tab. `uv run python app.py`

The logic is in pipeline.py; this file only wires it to the interface and the logs.
Keep `serve()` and the `/run` endpoint: check.py uses them.
"""

import os
import time

import gradio as gr

import bandit
import env
import logbook
import monitor
import pipeline

env.load_env()
LOG_TARGET = logbook.start()

TITLE = "Too Good To Be True"
DESCRIPTION = ("Paste a job or internship ad. A machine-learning model scores how likely it is to be a scam, "
               "then an AI assistant checks it against a scam checklist and tells you: **apply**, **be careful** or **don't apply**.")

# Example ads written by our team (fictional companies, no real names or contact details).
EXAMPLES = [
    "Marketing Intern (6 months, Madrid). We are a small sustainable-fashion brand founded in 2015 with 40 employees. "
    "You will help plan our social media calendar, write product descriptions and analyse campaign results. "
    "Requirements: business or marketing student, good written English and Spanish, basic Excel. "
    "Benefits: monthly stipend of 800 EUR, mentoring, lunch vouchers. Two interview rounds; apply through our careers page.",
    "WORK FROM HOME!!! Data entry assistant, earn up to $900 per week, no experience needed. URGENT: only 5 places left. "
    "To start you must buy the training kit ($85 fee, refunded after your first month). Contact our HR manager on WhatsApp now.",
    "Remote Payments Coordinator. Our international client base is growing and we are looking for a reliable coordinator "
    "to process incoming customer payments from home. Flexible hours, 2,500 EUR per month. You will receive transfers "
    "on your personal bank account and forward them to our partners. Please send a copy of your ID to get started.",
    "Can you help me write a cover letter for a marketing internship? I want it to sound confident.",
]

MIN_WORDS = 10  # shorter inputs can't be a job ad; the model would score them as scams (very short text)

VERDICT_TEXT = {
    "apply": "**Looks legitimate: you can apply** (still verify the basics)",
    "careful": "**Be careful: verify before applying**",
    "avoid": "**Don't apply: this looks like a scam**",
    "out_of_scope": "**This doesn't look like a job posting**",
    "unavailable": "**The AI assistant is off: GEMINI_API_KEY is missing** (see SETUP.md)",
    "error": "**The AI assistant failed**: try again in a minute",
}


VERDICT_COLOUR = {"apply": "green", "careful": "orange", "avoid": "red"}


def dot(colour: str | None) -> str:
    """A coloured dot shown before an answer (green = fine, orange = check first, red = scam). Nothing if no colour."""
    return f'<span class="dot dot-{colour}"></span>' if colour else ""


def model_colour(p: float) -> str:
    """Same bands as the pipeline: below the unsure band green, inside it orange, above it red."""
    return "green" if p < pipeline.BAND_LOW else "red" if p > pipeline.BAND_HIGH else "orange"


def serve(raw_input: str, style: str | None = None) -> dict:
    """Run one request through the pipeline, log it, and return the logged record.
    `style` = B's answer style chosen by the bandit (None = the default "detailed")."""
    started = time.perf_counter()
    result = pipeline.run(raw_input, style)
    return logbook.log_request(result | {"latency_s": round(time.perf_counter() - started, 3)})


# --- App tab -----------------------------------------------------------------

PLACEHOLDER_A = "*The scam probability and red flags will appear here.*"
PLACEHOLDER_B = "*The verdict and what to check will appear here.*"

def on_run(raw_input):
    if raw_input is None or not str(raw_input).strip():
        raise gr.Error("Paste a job ad first.")
    if len(str(raw_input).split()) < MIN_WORDS:
        raise gr.Error(f"This is too short to check: paste the full job ad (at least {MIN_WORDS} words).")
    style = bandit.choose(logbook.load())  # RL bonus: the bandit picks B's answer style from past thumbs up/down
    record = serve(raw_input, style)
    a, b = record["outputs"]["component_a"], record["outputs"]["component_b"]
    verdict = VERDICT_TEXT.get(b["verdict"], b["verdict"])
    model_text = f"{dot(model_colour(a['scam_probability']))}**Scam probability: {a['scam_probability']:.0%}**\n\n"
    if b["verdict"] == "out_of_scope":  # the model scores any text; for a non-ad the score means nothing
        model_text = "*Not a job ad, so the scam score doesn't apply.*"
    elif a["label"] == "scam" and a["red_flags"]:
        model_text += "Top red flags found by the model:\n" + "\n".join(f"- {f}" for f in a["red_flags"])
    else:  # below the threshold the "flags" are only small pushes, not warning signs: don't alarm the user
        model_text += "No strong red flags found by the model."
    reasons = "\n".join(f"- {r}" for r in b["reasons"])
    assistant_text = f"{dot(VERDICT_COLOUR.get(b['verdict']))}{verdict}\n\n{reasons}"
    if b["advice"] and b["verdict"] == "out_of_scope":
        assistant_text += f"\n\n{b['advice']}"
    elif b["advice"]:
        assistant_text += f"\n\n**What to check before applying:** {b['advice']}"
    status = "**Sent to the careers office for a human check.**" if record["review"] else "Handled automatically."
    status += f"  Answer style: {b['style']}.  Latency {record['latency_s']} s, cost €{record['cost_eur']:.5f}."
    return model_text, assistant_text, status, record["id"]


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
        alert_text = "### Alerts\n" + "\n".join(f"- {message}" for message in fired)
    else:
        alert_text = "### No alerts"
    if reference is not None and len(logs) >= monitor.MIN_WINDOW:
        drift_table = monitor.drift(reference, monitor.live_features(logs))
    else:  # too few requests for a meaningful PSI: say so instead of showing empty values
        drift_table = None
        alert_text += (f"\n\n*Drift check starts after {monitor.MIN_WINDOW} requests "
                       f"({len(logs)} so far).*")
    return alert_text, monitor.summary(logs), monitor.quality(logs), drift_table, bandit.state(logs), bandit.share_chosen(logs)


# --- Look and feel: white background, blue accents ---------------------------------

THEME = gr.themes.Soft(
    primary_hue="blue", secondary_hue="sky", neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "sans-serif"],
).set(
    body_background_fill="white",
    block_background_fill="white",
    block_border_color="#dbe4f0",
    block_radius="14px",
    button_primary_background_fill="#1d4ed8",
    button_primary_background_fill_hover="#1e40af",
)

CSS = """
.gradio-container { max-width: 1100px !important; margin: auto; }
#header { background: linear-gradient(120deg, #1e3a8a, #2563eb); color: white;
          padding: 28px 32px; border-radius: 16px; margin-bottom: 8px; }
#header h1 { color: white; margin: 0 0 6px 0; font-size: 2rem; }
#header p { color: #dbeafe; margin: 0; font-size: 1.05rem; }
.card { border: 1px solid #dbe4f0; border-radius: 14px; padding: 18px !important;
        background: #f8fbff; box-shadow: 0 2px 8px rgba(30, 64, 175, 0.06); }
.card h3 { color: #1e3a8a; margin-top: 0; }
#status { padding: 10px 14px; border-radius: 10px; background: #eff6ff; }
#feedback button { max-width: 120px; }
.dot { display: inline-block; width: 14px; height: 14px; border-radius: 50%; margin-right: 8px; vertical-align: -1px; }
.dot-green { background: #16a34a; }
.dot-orange { background: #f97316; }
.dot-red { background: #dc2626; }
"""

# Always light mode (white), even if the visitor's computer is in dark mode.
FORCE_LIGHT = "() => { document.body.classList.remove('dark'); }"

with gr.Blocks(title=TITLE) as demo:
    gr.HTML(f'<div id="header"><h1>{TITLE}</h1><p>{DESCRIPTION.replace("**", "")}</p></div>')
    if missing := env.missing():
        gr.Markdown(f"**Missing environment variables:** {', '.join(missing)}. See SETUP.md.")

    with gr.Tab("Check an ad"):
        request_id = gr.State("")
        raw_input = gr.Textbox(label="Job ad", placeholder="Paste the full text of the job or internship ad here. "
                               "Do not include your own personal data.", lines=10)
        gr.Examples(EXAMPLES, raw_input, label="Try an example (written by our team)")
        with gr.Row():
            run_button = gr.Button("Check this ad", variant="primary", size="lg", scale=3)
            clear_button = gr.Button("Clear", size="lg", scale=1, visible=False)
        with gr.Row(equal_height=True):
            with gr.Column(elem_classes="card"):
                gr.Markdown("### Machine-learning model")
                out_a = gr.Markdown(PLACEHOLDER_A)
            with gr.Column(elem_classes="card"):
                gr.Markdown("### AI assistant")
                out_b = gr.Markdown(PLACEHOLDER_B)
        status = gr.Markdown(elem_id="status")
        with gr.Row(elem_id="feedback"):
            gr.Markdown("**Was this answer useful?**")
            up = gr.Button("Yes", size="sm")
            down = gr.Button("No", size="sm")
        run_button.click(on_run, raw_input, [out_a, out_b, status, request_id], api_name="run").success(
            lambda: gr.update(visible=True), None, clear_button, api_name=False)
        clear_button.click(lambda: ("", PLACEHOLDER_A, PLACEHOLDER_B, "", "", gr.update(visible=False)), None,
                           [raw_input, out_a, out_b, status, request_id, clear_button], api_name=False)
        up.click(lambda rid: on_feedback(rid, +1), request_id, None, api_name=False)
        down.click(lambda rid: on_feedback(rid, -1), request_id, None, api_name=False)

    with gr.Tab("Monitoring"):
        refresh = gr.Button("Refresh", variant="primary")
        alert_box = gr.Markdown()
        summary_table = gr.Dataframe(label="Summary", interactive=False)
        quality_plot = gr.LinePlot(x="time", y="value", color="signal", label="Quality over time", height=300)
        drift_table = gr.Dataframe(label=f"Drift: PSI of the last {monitor.WINDOW} requests against the reference set", interactive=False)
        gr.Markdown("### RL bonus: which answer style the bandit prefers\n"
                    "`sim_*` = SIMULATED warm-up ratings (weight 0.5); `real_*` = Yes/No ratings from this app's logs.")
        bandit_table = gr.Dataframe(label="Bandit belief per style (Beta(alpha, beta))", interactive=False)
        bandit_share = gr.BarPlot(x="style", y="share", label="How often each style is chosen now", height=250)
        gr.Markdown(f"<small>{LOG_TARGET}</small>")
        outputs = [alert_box, summary_table, quality_plot, drift_table, bandit_table, bandit_share]
        refresh.click(on_refresh, None, outputs, api_name=False)
        demo.load(on_refresh, None, outputs, api_name=False)


if __name__ == "__main__":
    # Render gives the port in $PORT; locally it is 7860.
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)), theme=THEME, css=CSS, js=FORCE_LIGHT)
