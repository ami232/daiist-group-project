# Contributions

## Members

| Contributor | Main Contributions |
|---|---|
| Jimena | Project planning and initial dataset preparation; development and finalisation of the computer vision component, including DINOv2-small ONNX int8 export and colour/light analysis; collection indexing and holdout preparation. |
| Sofía Siso | Development of the tabular ML component, including school, period and genre models, artwork link scoring, and the Gemini-based motif tagger. |
| Clara | Development of the reinforcement learning component, including Thompson-sampling bandit, reward logic, recommendation strategy, review-selection mechanism and integration into the application. |
| Sofía (2) | Development of the evaluation framework, including evaluation cases and reference/shifted datasets; implementation of monitoring, drift detection and alerts; development of `evaluate.py` and initial `REPORT.md`. |
| All team | Joint definition and agreement on the final project plan and overall Art Discovery Engine architecture. |

## Log

*One line per piece of work: the date, who did it (more than one name is fine), and what. Code done in pair programming counts for both, even if only one of you committed it.*

| Date | Who | What |
|---|---|---|
| 2026-11-30 | All team | Defined and agreed on the final project plan (PLAN.md): Art Discovery Engine, combining computer vision with tabular ML. |
| 2026-12-01 | Jimena | Started working with the Museo del Prado dataset, preparing the collection data and developing the computer vision component. |
| 2026-12-01 | Jimena | Finalised the vision component: DINOv2-small ONNX int8 export and port of the MdP colour/light analysis code. |
| 2026-12-01 | Sofía Siso | Took charge of the tabular ML component: school, period and genre classification models, and the artwork link scorer. |
| 2026-12-01 | Sofía Siso | Developed the Gemini-based motif tagger. |
| 2026-12-01 | Jimena | Built the collection index and established the holdout dataset using the Museo del Prado collection. |
| 2026-12-02 | Clara | Developed the reinforcement learning component, including the Thompson-sampling bandit, reward logic, artwork recommendation strategy and review-selection mechanism. |
| 2026-12-02 | Clara | Integrated the reinforcement learning workflow into the application, including the review rule and decision-making logic. |
| 2026-12-02 | Sofía (2) | Developed the evaluation framework, including evaluation cases, reference datasets and shifted datasets. |
| 2026-12-02 | Sofía (2) | Worked on monitoring: drift features, drift detection, alert generation and the Monitoring tab. |
| 2026-12-02 | All team | Discovered that Gradio supports custom HTML, so we designed the page first and then implemented the custom HTML version. |
| 2026-12-02 | Sofía (2) | Developed `evaluate.py` |
| 2026-12-02 | All team | Wrote Report |
