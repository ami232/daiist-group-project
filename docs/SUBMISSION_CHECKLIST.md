# Submission checklist (Monday 30 Nov 2026, 23:59)

From the assignment brief (README.md, "What you submit" and "Grading"). Tick each line only after checking it on the final version.

## Before the tag

- [ ] All open pull requests merged into `main`, or closed with a reason: WP2 (#21), campaign kit (#23), final closure.
- [ ] REPORT.md: Team and Section filled in; every `[pending]` or `[to fill]` replaced by a real number or left out with its reason; about 3,000 words without tables (`docs/REPORT_EXTENDED.md` keeps the full text).
- [ ] Agent-v2 evaluation committed (`eval/agent_v2/`) and its new human labels (`eval/agent_v2/human_labels.csv`, at least 20, blind, by team members).
- [ ] WP2: the single test-split run of the sensitivity grid (criterion 1) committed and reported.
- [ ] RL bonus: start and end evidence exported (`eval/rl_evidence/start`, `eval/rl_evidence/end`, aggregated only, never `logs/`) and the RL section updated with the real numbers, or with the number reached and why.
- [ ] CONTRIBUTIONS.md: a line for every piece of work, with who did it and how AI was used.
- [ ] No secrets or personal data: `.env` and `logs/` are not tracked; no keys, database URLs, e-mails or participant names in any file (search before tagging).
- [ ] `uv run python check.py` passes in a **fresh clone** with a `.env` holding only `GEMINI_API_KEY` (steps 1–5).
- [ ] `uv run python check.py --url https://maintai-238a.onrender.com` passes once (step 6; the test reading is critical, so about 3 Gemini requests, at most 9 with retries).
- [ ] With `LLM_CACHE=off` in `.env`, one new reading in the local app returns a non-degraded agent order (the professor's path).
- [ ] The online app shows the latest commit (Render → Events → *Live*), and Monitoring loads.

## Tag and submit (once per team)

- [ ] `git tag final && git push --tags` on the last commit of `main`.
- [ ] Fill in **Final commit** in REPORT.md before tagging, or write "tag `final`".
- [ ] Open a pull request from our fork to https://github.com/ami232/daiist-group-project.
- [ ] Blackboard: the PR link, the app link (https://maintai-238a.onrender.com) and a zip of the repo (`git archive --format=zip -o maintai.zip final`).
- [ ] After the deadline, only fixes that keep the app running.

## Presentation (1–3 Dec)

- [ ] Script and questions: [docs/PRESENTATION.md](PRESENTATION.md). Every member can explain every part.
- [ ] Backup video recorded with the same demo.
- [ ] Logs exported after the presentation (`main.py export-logs`), because Render deletes free databases 30 days after creation.
- [ ] Peer assessment on Blackboard, each member individually.
