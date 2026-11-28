"""
Reduced campaign sheets (deviation of 28 Nov 2026): 6 team participants x 5 readings, taken from the
original 15-reading sheets P01-P06. Fixed before any feedback was collected and without reading any reward.

    uv run python eval/rl_campaign/make_short_sheets.py

Rule (reproducible, written before the campaign):
1. Participant n keeps the readings of their original sheet (select_rl_scenarios.participant_order, first 15).
2. From those 15, 2 readings whose risk band is not low and 3 low-risk readings are drawn with
   random.Random(1000 + n) (fewer non-low ones if the sheet has fewer; the rest low). The band is component
   A's output stored in eval/rl_scenarios.csv; no failure label, reward or rating is used.
3. The 5 readings keep their relative order from the original sheet.

Writes eval/rl_campaign/sheets_short/P01.md ... P06.md (inputs only: no scenario id, label, failure mode,
band or style) and eval/rl_campaign/sheets_short/selection.csv (original row numbers, for the coordinator).
The original sheets eval/rl_campaign/sheets/P01-P12.md and eval/rl_scenarios.csv are not changed.
"""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from select_rl_scenarios import participant_order  # noqa: E402

OUT = ROOT / "eval" / "rl_campaign" / "sheets_short"
PARTICIPANTS, KEEP, NON_LOW = 6, 5, 2
FIELDS = [("type", "Tipo"), ("air_temperature_k", "Temp. aire (K)"), ("process_temperature_k", "Temp. proceso (K)"),
          ("rotational_speed_rpm", "Velocidad (rpm)"), ("torque_nm", "Par (Nm)"), ("tool_wear_min", "Desgaste (min)")]

HEADER = """# Hoja del participante {p}

App: https://maintai-238a.onrender.com · Pestaña **App** · Tiempo estimado: **unos 5 minutos**

1. Abre la app en una ventana normal del navegador y **no la recargues** durante la sesión.
2. Introduce cada lectura **en este orden**, una por una: tipo de máquina (L / M / H) y los cinco valores. Pulsa **Analyse machine**.
3. Lee la orden de trabajo como si fueras el responsable de mantenimiento que tiene que aprobarla: *¿me ayudaría a decidir y actuar?*
4. Valora **todas** las órdenes: 👍 **Useful** o 👎 **Not useful**. Una vez por orden (puedes corregir un error una sola vez).
5. Valora por tu cuenta, sin comentar las órdenes con nadie hasta que todos hayan terminado. El estilo se muestra después de votar: no intentes adivinarlo.
6. Si algo falla (un error o una orden vacía), valora con sinceridad y avisa a Manuela al terminar.

"""


def fmt(v) -> str:
    return str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)  # as in the original sheets


def main() -> None:
    with (ROOT / "eval" / "rl_scenarios.csv").open(newline="", encoding="utf-8") as f:
        table = [r for r in csv.DictReader(f) if r["status"] == "final"]
    by_id = {r["scenario_id"]: r for r in table}
    OUT.mkdir(parents=True, exist_ok=True)
    selection = []
    for n in range(1, PARTICIPANTS + 1):
        ids = [f"S{i:02d}" for i in participant_order(len(table), n)][:15]
        non_low = [i for i, s in enumerate(ids) if by_id[s]["risk_band"] != "low"]
        low = [i for i, s in enumerate(ids) if by_id[s]["risk_band"] == "low"]
        rng = random.Random(1000 + n)
        k = min(NON_LOW, len(non_low))
        rows = sorted(rng.sample(non_low, k) + rng.sample(low, KEEP - k))
        p = f"P{n:02d}"
        lines = [HEADER.format(p=p), "| # | " + " | ".join(h for _, h in FIELDS) + " | Hecha |",
                 "|---" * (len(FIELDS) + 2) + "|"]
        for j, i in enumerate(rows, 1):
            reading = json.loads(by_id[ids[i]]["raw_input"])
            lines.append(f"| {j} | " + " | ".join(fmt(reading[k]) for k, _ in FIELDS) + " | ☐ |")
            selection.append({"participant": p, "short_row": j, "original_row": i + 1,
                              "band_group": "not low" if i in non_low else "low"})
        (OUT / f"{p}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (OUT / "selection.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["participant", "short_row", "original_row", "band_group"])
        w.writeheader()
        w.writerows(selection)
    calls = sum(3 if s["band_group"] == "not low" else 1 for s in selection)
    print(f"Wrote {OUT.relative_to(ROOT)}/P01-P{PARTICIPANTS:02d}.md and selection.csv: {len(selection)} readings, "
          f"{calls} Gemini calls expected (1 per low-risk order, 3 otherwise).")


if __name__ == "__main__":
    main()
