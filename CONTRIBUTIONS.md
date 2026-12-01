# Contributions

*Fill this in as you go, not on the last day. It is checked against the commits and against the peer assessment. A first name and a GitHub username are enough: this repo is public.*

## Members

| First name | GitHub username | Main areas |
|---|---|---|
| Javier | jarcelopez | Evaluation and deployment (with Claude Code); vision labels; accounts and setup; contact with the professor |
| Daniel | dgarciaieu2022-netizen | Test cases and their expected decisions |
| Sofía | SofiaHervas | Labels for the agent's explanations; covering personal data on the photos |
| Isabella | isabellalentini | Choice of the problem; App tab and drift fix (with Claude Code) |
| Arturo | arturovelilla | Expense policy; receipt reader, policy agent and pipeline (with Claude Code) |
| Roberto | rfalcato | Monitoring tab and prompt bandit (with Claude Code); live rating session and log export |

All six collected and photographed the receipts, agreed the thresholds and the go/no-go conditions, and reviewed the report.

**About the commits.** Every commit in this repo is under Javier's account. The other members worked offline on their parts and sent him their code and files, and he committed them. The log below says who did each piece of work; rows marked "committed by Javier" are work by someone else that he committed for them.

## Log

*One line per piece of work: the date, who did it (more than one name is fine), and what. Code done in pair programming counts for both, even if only one of you committed it.*

| Date | Who | What |
|---|---|---|
| 23 Nov | Javier | Forked the repo and invited the five teammates |
| 24 Nov | Isabella | Chose the problem: receipts from business trips in Spain |
| 24 Nov | Javier | Created the Gemini and Roboflow API keys; Render account, Blueprint, Postgres database and secret settings |
| 26 Nov | Javier | Talked with the professor: Gemini accepted on condition of comparing it with a detector; Tesseract suggested as a second baseline |
| 27 Nov | Javier (with Claude Code) | Project plan and setup (tasks 0.1–0.4) |
| 27–29 Nov | All | Gathered 31 receipts from real business trips plus a parking fine; photographed them (49 photos, some twice) and found the 13 old photocopies |
| 28 Nov | Sofía (with Claude Code) | Covered names, personal tax IDs and card digits on every photo; checked that no photo carries location data |
| 28–29 Nov | Javier | Typed the correct values for 51 photos × 13 fields by hand (`eval/vision_labels.csv`) |
| 28 Nov | Arturo | Set the expense policy: meal caps from the IRPF amounts, no tips, €150 review limit, hotels and travel booked centrally |
| 28 Nov | Javier (with Claude Code), checked by the team | Drafted the 16 trips and the paid-receipts list around the real receipts |
| 28 Nov | Daniel | Wrote the expected decision for the 33 test cases (`eval/cases.csv`) |
| 28–29 Nov | Arturo (with Claude Code) | Receipt reader, quality check, policy agent and full pipeline (tasks 2.1–3.4); committed by Javier |
| 29 Nov | Isabella (with Claude Code) | App tab and drift fix (tasks 4.1, 4.2, 6.1, 6.3); committed by Javier |
| 29–30 Nov | Javier (with Claude Code) | Evaluation: vision, detector and Tesseract comparison, agent, end to end, cost and latency (tasks 5.1–5.7) |
| 29 Nov–1 Dec | All | Agreed the thresholds, the review rule and the go/no-go conditions |
| 30 Nov | Sofía | Marked each of the agent's 33 explanations good or bad before seeing Gemini's verdicts (`eval/human_labels.csv`) |
| 30 Nov | Roberto (with Claude Code) | Monitoring tab and prompt bandit (tasks 6.2, 7.1, 7.2, 7.4); committed by Javier |
| 30 Nov | Roberto | Acted as reviewer on the live app (11:44–11:57): uploaded 32 receipts and rated each 👍 or 👎; exported the logs over a phone hotspot because the campus network blocks the database |
| 1 Dec | Javier (with Claude Code) | Wrote REPORT.md and the two charts (task 8.2) |
| 1 Dec | All | Read the report draft, raised questions (detector, the AI not paying, VAT) and rewrote sections; the edits were committed by Javier |
