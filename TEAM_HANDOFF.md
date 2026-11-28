# Maintenance Triage team handoff

Use `maintenance-triage` as the project integration branch. Start one branch per person from the same integration branch and merge through pull requests to the team fork. Share this file with each coding assistant before it edits the project.

| Work area | Files and responsibilities |
| --- | --- |
| Fault model | `maintenance_model.py`, `train_risk.py`, `data/risk_tree.json`, `data/risk_evaluation.json`. Current work is on `javier/fault-model`. |
| Routing agent | `routing_agent.py`. Owns approved queue choices, the Gemini tool call, and agent evaluation. |
| App and deployment | `app.py`, Render configuration, and the live demo. Keep `serve()` and the `/run` API endpoint. |
| Monitoring | `monitor.py`, `monitoring/`, and reference and shifted inputs. Coordinate Monitoring tab edits with the app owner. |
| Product evaluation | `evaluate.py`, `eval/cases.csv`, and coordination of the report. The team writes the cases and agrees the baseline and scoring criteria. |

Coordinate edits to `pipeline.py` before changing how the components connect. Use GitHub reviews to agree changes across work areas. Record student contributions in `CONTRIBUTIONS.md` and disclose AI coding assistance in `REPORT.md`.

## Data contract

- A request is CSV text with product variant (L, M, or H), air temperature (K), process temperature (K), speed (rpm), torque (Nm), and wear (min), followed optionally by `no_history`, `recent_service`, or `repeat_alert`.
- `maintenance_model.parse_readings(raw)` returns the input vector and approved maintenance context. `maintenance_model.assess(values)` returns `{"fault_score": float, "outside_training_range": bool}`. Treat the score as a ranking signal. Out-of-range readings should go to data review when the agent is available.
- The app and evaluation use `pipeline.run(raw)`. Its `outputs.component_a` contains the fault assessment and its `outputs.component_b` contains the queue action, status, and human-readable label. Keep these fields and the template's required log fields.
- Fault model evaluation is reproducible with `uv run python train_risk.py /path/to/ai4i2020.csv`. Its synthetic holdout measures the model alone. The team must evaluate the complete workflow against the agreed business baseline.
