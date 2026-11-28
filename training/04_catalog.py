"""Build data/catalog.csv: the products the agent may suggest. Run after 02:
    uv run python training/04_catalog.py
Spanish Open Food Facts products with a Nutri-Score, in the snack groups the app covers,
the most scanned ones per group (a stand-in for the chain's own catalogue).
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_parquet(ROOT / "training" / "work" / "graded.parquet")
GROUPS = ["salty_snacks", "biscuits_cakes", "chocolate_sweets", "dairy_desserts", "breakfast_cereals", "nuts", "beverages"]
df = df[df.group.isin(GROUPS) & df.name.notna() & (df.name.str.len() > 3)]
df["name"] = df.name.str.strip().str.slice(0, 80)
df["brand"] = df.brand.fillna("").str.slice(0, 40)
df = df.sort_values(["scans", "completeness"], ascending=False).drop_duplicates(["name", "brand"])
cat = df.groupby("group").head(700)
cols = ["code", "name", "brand", "group", "grade", "own_brand", "energy_kcal", "sugars", "saturated_fat", "salt", "fiber"]
cat[cols].round(2).to_csv(ROOT / "data" / "catalog.csv", index=False)
print(cat.groupby("group").grade.value_counts().unstack().fillna(0).astype(int))
print(len(cat), "products,", f"{cat.own_brand.mean():.0%} own brand")
