# Provisional export (28 Nov 2026, 22:15): not the campaign result

Exported while the campaign was running, after the first participant session (sheet P06) and before the other five. It is kept, unchanged, to document that the loop works on real logs. The campaign result is `eval/rl_evidence/end` and `eval/rl_evidence/analysis.md`.

- **What it shows.** 5 eligible real ratings from one session (4 👍, 1 👎; one more request in that session had a typing error in the machine type, was entered again and left unrated). Each rating moved the posterior of the style it rated by one (alpha or beta + 1), and the selection probabilities logged with each next request match `policy_history.csv`: `cost` 0.34 → 0.50 → 0.60 → 0.70 → 0.76 → 0.80, so the app served `cost` more often as its ratings arrived (4 of the 5 rated orders were `cost`).
- **What it does not show.** A preference: 5 ratings from one participant cannot. The participant entered the readings and gave the ratings in the app, under the same eligibility rules as every other session; all 5 ratings are counted in the final result.
- **No reading here.** The pre-registered reading is applied once, at the end of the campaign, to all eligible ratings.
