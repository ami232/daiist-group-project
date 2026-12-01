# Feedback campaign: policy before and after

- Eligible real ratings: start 0, end 28 (operational target 30; reference design 150).
- Response rate of eligible requests: 0.80; median reward delay: 12 s.
- Policy updated by real ratings: **yes** (31 posterior updates in policy_history.csv).
- Pre-registered reading: **Tentative preference: root_cause (P(best) 0.74, 7 counted ratings); weak evidence.**

| Style | Mean at start | P(best) at start | Positive / negative | Posterior mean (95% interval) | P(best) at end |
|---|---|---|---|---|---|
| checklist | 0.50 | 0.33 | 0 / 1 | 0.33 (0.01–0.84) | 0.01 |
| cost | 0.50 | 0.34 | 17 / 3 | 0.82 (0.64–0.95) | 0.25 |
| root_cause | 0.50 | 0.33 | 7 / 0 | 0.89 (0.63–1.00) | 0.74 |

**Sensitivity check, not pre-registered:** without the 5 ratings counted in `eval/rl_evidence/provisional_2026-11-28_P06` (23 ratings left).

| Style | Positive / negative | Posterior mean (95% interval) | P(best) |
|---|---|---|---|
| checklist | 0 / 0 | 0.50 (0.03–0.97) | 0.09 |
| cost | 13 / 3 | 0.78 (0.57–0.93) | 0.16 |
| root_cause | 7 / 0 | 0.89 (0.63–1.00) | 0.75 |

Limits: all raters are team members (not technicians); 5 readings each; adaptive sampling bends interval coverage; the style changes only the text, never the decision or the review.
