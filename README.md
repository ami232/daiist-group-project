# 🥨 Antojo sin culpa

**El snack que te gusta, pero mejor.** Haz una foto a un paquete (patatas, galletas, un yogur…): Gemini lee la tabla nutricional, un modelo entrenado con Open Food Facts estima su Nutri-Score, y un agente busca en el catálogo algo de sabor parecido con mejor nota, a ser posible de la marca propia del supermercado.

DAIIST group assignment: two connected AI components (vision → tabular ML, plus an agentic LLM), deployed on Render, logged and monitored. The full write-up is in [REPORT.md](REPORT.md); setup in [SETUP.md](SETUP.md).

```
photo ─► [1 vision: Gemini reads the label] ─► [2 tabular ML: Nutri-Score A–E] ─► [3 agent: search_catalog → swap + message]
```

| | |
|---|---|
| Nutri-Score on real pack photos | 74% exact, 96% within one letter (customer's guess: 19% / 56%) |
| Model on held-out data | 91% (official formula on label data only: 73%) |
| Agent suggestions | 94% pass the guardrail (2 intercepted: they dropped *gluten-free*), 86% accepted in our labels, 88% include own brand |
| Cost and latency | €0.0012 and 2.2 s per scan (median) |

## Run it

```bash
uv sync
cp .env.example .env      # paste GEMINI_API_KEY
uv run python app.py      # http://127.0.0.1:7860
uv run python check.py    # what the professor runs
```

## Files

| File | What it does |
|---|---|
| `pipeline.py` | The chain: image features → `vision.py` → `nutriscore.py` → `agent.py`, review rule, out-of-scope rule |
| `vision.py` | Component 1: Gemini reads the label into numbers (structured output) |
| `nutriscore.py` | Component 2: the scikit-learn model (`data/nutriscore_model.joblib`) |
| `agent.py` | Component 3: Gemini with the `search_catalog` tool over `data/catalog.csv`, plus the guardrail |
| `llm.py` | Gemini client, retries, token cost, cache of the eval answers (`cache/gemini.json`) |
| `judge.py` | Judge for the swap: rule checks first (grades, type, dietary claims, message), then the LLM rubric; 91% agreement with our labels, 100% precision on pass |
| `app.py`, `monitor.py`, `logbook.py` | App and Monitoring tabs, drift and alerts, logs |
| `evaluate.py`, `latency.py` | Evaluation (`main.py evaluate`) and the uncached latency benchmark |
| `training/` | Rebuild the data, the model and the catalogue from Open Food Facts |
| `eval/` | Test cases, reference and shifted photos (from Open Food Facts, CC BY-SA, see `eval/sources.csv`), results |

Data: [Open Food Facts](https://world.openfoodfacts.org) (database ODbL, images CC BY-SA). University prototype; not medical advice.
