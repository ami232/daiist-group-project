# Prado exhibitions, Dec 2020 – Dec 2026, and visitors per exhibition

Data behind the app's third component: the small exhibition the curator proposes around an
uploaded painting, balancing coherence with expected visitors (`curator.py`, `payoff.py`).

## Files

| File | What it is |
|---|---|
| `exhibitions.json` | 73 temporary exhibitions at the Prado's Madrid site that were open at some point between 1 Dec 2020 and 2 Dec 2026. Full records: dates (with extensions), building and room, format, curators, own-words description, themes, main artists, schools, period, genres, number of works, lenders, sponsors, listed works, visitor figure with source, ticketing notes, sources, notes on conflicting sources. |
| `exhibitions.csv` | The same, flat (lists joined with `; `). |
| `exhibition_works.csv` | 861 listed works (one row per work and exhibition), matched to the Prado catalogue: 176 by catalogue number (P00xxxx), 52 by title and artist; 200 are in the app's searchable collection. |
| `visitors_per_exhibition.csv` | One row per exhibition: museum traffic during its run, attendance signals, the published or inferred visitor figure with its basis and 80 % interval. |
| `artist_fame.csv` | Main artists → Wikidata QID and sitelinks (Wikipedia language editions). |
| `catalogue_wikidata.csv`, `wikidata_sitelinks.csv` | CC0 extracts from Wikidata (Prado paintings; sitelinks of paintings and artists). |
| `raw/research_YYYY.json` | Research notes by opening year (2020–21 … 2026), with excluded items, yearly attendance notes, search logs and, in 2025, the ticketing policy. |
| `raw/memoria_visitors.json` | 23 visitor counts from the Prado's annual reports. |

Rebuild: `build/compile_exhibitions.py` → `build/infer_exhibition_visitors.py` → `build/train_payoff.py`.

## Sources and limits

- **museodelprado.es is behind a Cloudflare bot challenge and was never scripted around** (same rule as
  the MdP project, decision D05). Records come from the museum's own **annual reports (Memoria de
  Actividades 2021–2025)** on its file server (`content3.cdnprado.net`), BOE state-indemnity orders (full
  loan lists), sponsors' press dossiers (Fundación AXA, BBVA), news agencies and the art press,
  Wikipedia and Wikidata. Every record lists its URLs.
- **Visitor counts exist only for the Jerónimos exhibition rooms.** The Memorias state that shows hung in
  the Villanueva galleries are not counted. Those 45 displays get the museum traffic during their run
  (an upper bound) and `visitors_basis = not_counted`. No number is invented for them.
- **Work lists are partial** for most shows (14 complete lists); the full checklist sits on the museum's
  site. Loans are listed where a BOE order or press dossier gave them.
- Where press and the Memoria disagree, the Memoria wins and both are kept in `notes` (e.g. *Reversos*:
  151,348 in a sponsor release, 103,058 in the Memoria).
- Ticketing: the general ticket includes temporary exhibitions; in the last two opening hours (free for
  the collection) they cost 50 %. No source defines the "otros precios" bucket.
- The 2026 research ran out of web-search budget; small 2026 displays may be missing.

## Inferring visitors per exhibition (`build/infer_exhibition_visitors.py`)

No ticket type corresponds to exhibitions, so visitors are inferred from the monthly attendance in
`data/visitors/`. Every method is scored leave-one-out on the 23 counted exhibitions, on the log of the
capture rate (visitors ÷ museum visitors while the show was open). Monthly, not weekly: weekly totals
exist only for November 2026.

| Method | Mean abs. log error | 90th pct | Rank corr. |
|---|---|---|---|
| M0 one capture rate for all | 0.401 | 0.93 | 0.59 |
| M1 capture rate by room/format (the proposed "capture-rate ratio") | 0.384 | 0.98 | 0.61 |
| M2 "otros precios" spike | 0.472 | 0.93 | 0.58 |
| M3 seasonal lift, excess visitors shared among open shows | 0.686 | 1.63 | −0.01 |
| **M4 hybrid: room + size + run length + both lift signals + COVID share, ridge** | **0.329** | **0.52** | 0.60 |

- **M3 fails** because since 2022 monthly totals barely move (residual SD ≈ 3 %): the museum runs near
  capacity, and shows redistribute visitors rather than add them. It only works for a blockbuster like
  Bosch 2016 (+14 % total, +42 % otros precios).
- **M2 is informative but noisy**: the bucket is ~3 % of visitors.
- **M1 misses the COVID era**, when the one show open captured up to a third of a much smaller public.
- **M4 keeps the best of each** and has the smallest large errors. It is used for the 5 counted 2026 shows
  without a figure. Interim figures (Juan Muñoz, Mengs, at 31 Dec 2025) are scaled to the full run.

## Payoff model (`build/train_payoff.py`, `payoff.py`)

16 counted shows outside the COVID limits, published figures only, leave-one-out on log capture:

| Model | Mean abs. log error | Rank corr. |
|---|---|---|
| constant | 0.285 | – |
| room + run length | 0.248 | 0.41 |
| **room + run length + how the 5 most similar past shows did (school, genre, period), halved** | **0.219** | **0.52** |
| ridge on all candidate features | 0.231 | 0.45 |
| room + run length + star power (non-negative) | 0.247 | 0.41 |

Star power (Wikipedia reach of the best-known artist) gets **weight 0**. Within a room, shows built around
famous names did not draw more visitors. Guadalupe (+72 % vs. its room and length) and Veronese (+47 %) did
best; Polke and *Reversos* did worst. So the payoff term never rewards fame for its own sake. It rewards
content profiles that have drawn people before, with an 80 % interval of about ×0.7–×1.45.
