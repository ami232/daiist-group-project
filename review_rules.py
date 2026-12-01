"""Compara reglas de revision humana sobre las predicciones ya hechas (no llama a Gemini).

Uso: uv run python review_rules.py eval/component_a_test/predictions_gemini-3.5-flash-lite-p1.csv
"""
import csv, sys

rows = list(csv.DictReader(open(sys.argv[1])))
DAMAGE = {"Electrical-damage", "Physical-Damage"}
rules = {
    "ninguna": lambda r: False,
    "confianza < 0.6": lambda r: float(r["confidence"]) < 0.6,
    "confianza < 0.8": lambda r: float(r["confidence"]) < 0.8,
    "predice dano (Elec/Phys)": lambda r: r["pred"] in DAMAGE,
    "predice dano o conf < 0.8": lambda r: r["pred"] in DAMAGE or float(r["confidence"]) < 0.8,
    "predice Clean": lambda r: r["pred"] == "Clean",
    "todo menos Clean/Dusty": lambda r: r["pred"] not in {"Clean", "Dusty"},
}
errors = [r for r in rows if r["pred"] != r["label"]]
miss = [r for r in rows if r["label"] in DAMAGE and r["pred"] not in DAMAGE]
print(f"{len(rows)} fotos, {len(errors)} errores, {len(miss)} danos reales no detectados como dano\n")
print(f"{'regla':32} {'revisa':>7} {'errores':>8} {'danos perdidos':>15}")
for name, f in rules.items():
    rev = [r for r in rows if f(r)]
    caught = sum(r["pred"] != r["label"] for r in rev)
    caught_miss = sum(r in miss for r in rev)
    print(f"{name:32} {len(rev)/len(rows):7.0%} {caught:>3}/{len(errors):<4} {caught_miss:>8}/{len(miss)}")
