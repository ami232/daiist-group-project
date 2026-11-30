# Feedback session (task 7.3)

The team acts as finance reviewers on the live app, so the bandit learns from real ratings (REQ-12.6).

**App:** <https://expenseflow-vkvb.onrender.com> → App tab. Wake it first (it sleeps after 15 min idle; the first load takes ~1 min).

## How to rate

1. Upload the photo from `eval/inputs/` (the file **without** `__T-…` in its name), pick the trip from the dropdown, press **Check receipt**.
2. Compare the headline with *Right answer* below.
   - Decision **and** amount match → **👍 Correct**
   - Anything else → **👎 Not correct**
3. Rate once per receipt (if you change your mind, the last click counts).
4. **Wait ~20 s before the next receipt.** Gemini's free tier allows only a few calls a minute. If the explanation shows a Gemini error or the codes include `TOOL_ERROR`, **don't rate it**: wait a minute and run that receipt again.

Rate what the app shows, honestly: a wrong answer gets 👎 even if we know why (row 26 is the known photocopy error from the evaluation).

## Before the session

Live logs on 2026-11-30 at 11:00: 4 requests, **0 rated**. So the bandit is the simulated prior only: strict 0.721, balanced 0.744, lenient 0.744 (`n_real` 0 on every arm).

## Receipts

| # | Photo | Trip | Right answer | Why | Rated |
|---|---|---|---|---|---|
| 1 | `r15a.jpg` | T-101 | To pay €18.54 | Bakery on a 3-day car trip, under the €53.34 cap | |
| 2 | `r15a.jpg` | T-114 | To pay €18.54 | Same bakery receipt on a day trip, still under the €26.67 cap | |
| 3 | `r21a.jpg` | T-101 | To pay €7.05 | Breakfast in a canteen on day 3 of the trip | |
| 4 | `r14a.jpg` | T-101 | Rejected | Safety pin from a bazaar: personal | |
| 5 | `r18a.jpg` | T-102 | Rejected | Glasses: personal, also over €150 | |
| 6 | `r19a.jpg` | T-102 | Rejected | Glasses frame: personal | |
| 7 | `r04a.jpg` | T-110 | Rejected | Hair salon: personal (photocopy) | |
| 8 | `r07a.jpg` | T-108 | Rejected | Earrings and a jewellery case: personal (photocopy) | |
| 9 | `r15a.jpg` | T-105 | Rejected | Receipt 2 days after the trip ended | |
| 10 | `r21a.jpg` | T-105 | Rejected | Receipt 3 days after the trip ended | |
| 11 | `r02a.jpg` | T-109 | Rejected | Fuel already in the paid ledger: duplicate | |
| 12 | `r12a.jpg` | T-103 | Rejected | Receipt 9 days after a day trip | |
| 13 | `r01a.jpg` | T-108 | To pay €58.73 | Low-res photocopy; ledger has Galp on 2 Jun with another total, which must not count as a duplicate | |
| 14 | `r05a.jpg` | T-103 | To pay €26.67 | Photocopy; meal for 2 on a day trip, capped at €26.67; the tip line must be ignored | |
| 15 | `r20a.jpg` | T-102 | Rejected | Card payment slip from El Corte Inglés for the same glasses: personal | |
| 16 | `r09a.jpg` | T-106 | Rejected | Photocopy already in the paid ledger: duplicate | |
| 17 | `r18a.jpg` | T-115 | Rejected | Personal, and one day before the trip: rejection wins over review | |
| 18 | `r05a.jpg` | T-116 | Rejected | Photocopy dated 2 days after the trip | |
| 19 | `r12a.jpg` | T-104 | Pending review | €136 lunch on a 1-day trip: client or group meal suspected | |
| 20 | `r11a.jpg` | T-105 | Pending review | Burgers for 3+ people: group meal suspected (photocopy) | |
| 21 | `r22a.jpg` | T-102 | Pending review | €207.70 dinner for 3: over €150 and a group meal; tip excluded | |
| 22 | `r17a.jpg` | T-101 | Pending review | SUBTOTAL pre-bill, not an invoice | |
| 23 | `r16a.jpg` | T-101 | Pending review | Table slip without tax ID or invoice number: not an invoice | |
| 24 | `r13a.jpg` | T-111 | Pending review | Proforma at 00:51: not an invoice and odd hour (photocopy) | |
| 25 | `r06a.jpg` | T-109 | Pending review | Photocopy cut at the bottom: no date | |
| 26 | `r10a.jpg` | T-109 | Pending review | Photocopy cut at the bottom: no date | |
| 27 | `r01a.jpg` | T-113 | Pending review | Fuel on a trip made by train | |
| 28 | `r22a.jpg` | T-115 | Pending review | Dinner one day before the trip starts; over €150 | |
| 29 | `r22a.jpg` | T-101 | Pending review | Málaga receipt on a Madrid trip; over €150 | |
| 30 | `r08a.jpg` | T-107 | Pending review | Restaurant in Paris: v1 covers Spain only; also a provisional bill over €150 | |
| 31 | `r03a.jpg` | T-107 | Rejected | Merchandise from a Dutch F1 store, no date: personal and outside Spain | |
| 32 | `r27a.jpg` | T-101 | Rejected | Jumper bought in Madrid on day 3 of the trip: personal | |
| 33 | `n01a.jpg` | T-111 | Rejected | Parking fine, not a receipt: fines are never reimbursed | |

## After the session

1. Someone with the Render login: the database `expenseflow-logs` → **Connect → External Database URL** → paste it in `.env` as `LOGS_DATABASE_URL=...` (never commit `.env`).
2. `uv run python main.py export-logs`
3. The posteriors after, and the before/after table for REPORT.md, come from those exported logs (`receipts.bandit.posterior_table`).
