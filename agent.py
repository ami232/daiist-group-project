"""
Component 3 (agentic LLM): with the product that component 1 read and the grade that
component 2 predicted, a Gemini agent searches the catalogue with a tool and suggests
a product of similar taste with a better Nutri-Score, preferring the chain's own brand.

Tool: search_catalog(keywords, better_than, own_brand_only). The agent decides the
keywords (flavour, type), may search more than once (e.g. first own brand only,
then any brand), and writes a short message for the customer. A code guardrail
then checks every suggestion: it must exist in the catalogue, be of the same
product type and have a strictly better grade; anything else is dropped.
"""

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import pandas as pd

import llm

ROOT = Path(__file__).resolve().parent
CATALOG_FILE = ROOT / "data" / "catalog.csv"
PROMPT_VERSION = "swap-agent-v2"
MAX_TURNS = 4
GRADES = "ABCDE"

SYSTEM = """Eres el asistente de una app de supermercado en España. El cliente ha hecho una foto a un producto que le gusta.
Tu tarea: encontrar en el catálogo 1 o 2 productos de sabor y tipo parecidos con MEJOR Nutri-Score, y explicárselo.
Reglas:
- Usa la herramienta search_catalog (puedes llamarla hasta 3 veces). Prueba primero con own_brand_only=true (marca propia del súper) y, si no hay nada parecido, sin ese filtro.
- Elige solo productos que devuelva la herramienta. Nunca inventes productos ni notas.
- Prioriza el parecido de sabor/tipo; entre parecidos, la marca propia y la mejor nota.
- No des consejos médicos ni hables de dietas. No digas que el producto original es "malo": es un capricho, ofrece una alternativa.
Responde al final SOLO con JSON: {"codes": ["<code>", ...], "message": "<mensaje para el cliente en español, máximo 45 palabras, que empiece por 'Si te gusta'>"}
Si no hay ninguna alternativa razonable, devuelve {"codes": [], "message": "<explica amablemente que no hay una alternativa parecida mejor>"}."""


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text).lower())
    return "".join(c for c in text if not unicodedata.combining(c))


@lru_cache(maxsize=1)
def catalog() -> pd.DataFrame:
    df = pd.read_csv(CATALOG_FILE, dtype={"code": str})
    df["grade"] = df["grade"].str.upper()
    df["brand"] = df["brand"].fillna("")
    df["name"] = df["name"].fillna("")
    df["_text"] = (df["name"].fillna("") + " " + df["brand"].fillna("")).map(_norm)
    return df


def search_catalog(group: str, keywords: str, better_than: str, own_brand_only: bool = False, exclude: str = "") -> list[dict]:
    df = catalog()
    df = df[(df["group"] == group) & (df["grade"] < better_than)]
    if own_brand_only:
        df = df[df["own_brand"]]
    if exclude:
        df = df[df["_text"] != _norm(exclude)]
    words = [w for w in re.findall(r"[a-z0-9]+", _norm(keywords)) if len(w) > 2]
    if words:
        score = sum(df["_text"].str.contains(w, regex=False).astype(int) for w in words)
    else:
        score = pd.Series(0, index=df.index)
    df = df.assign(match=score + 0.3 * df["own_brand"].astype(int))
    df = df.sort_values(["match", "grade"], ascending=[False, True]).head(8)
    return [
        {"code": r.code, "name": r.name, "brand": r.brand, "nutriscore": r.grade, "own_brand": bool(r.own_brand),
         "sugars_100g": None if pd.isna(r.sugars) else r.sugars, "salt_100g": None if pd.isna(r.salt) else r.salt,
         "match_words": int(r.match)}
        for r in df.itertuples()
    ]


def _tool_decl():
    from google.genai import types

    return types.Tool(function_declarations=[types.FunctionDeclaration(
        name="search_catalog",
        description="Busca en el catálogo del supermercado productos del mismo tipo con mejor Nutri-Score.",
        parameters=types.Schema(type="OBJECT", properties={
            "keywords": types.Schema(type="STRING", description="Palabras de sabor/tipo en español, p. ej. 'patatas barbacoa'"),
            "own_brand_only": types.Schema(type="BOOLEAN", description="Solo marca propia del supermercado"),
        }, required=["keywords"]),
    )])


def _parse_final(text: str) -> dict:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return {"codes": [], "message": (text or "").strip()[:300]}
    try:
        out = json.loads(m.group(0))
        return {"codes": [str(c) for c in out.get("codes", [])][:2], "message": str(out.get("message", ""))[:400]}
    except json.JSONDecodeError:
        return {"codes": [], "message": ""}


def suggest(label: dict, prediction: dict) -> dict:
    """Returns {"suggestions": [...], "message", "tool_calls", "tokens_in", "tokens_out", "cost_eur", "valid"}."""
    grade, group = prediction["grade"], prediction["group"]
    base = {"suggestions": [], "tool_calls": [], "tokens_in": 0, "tokens_out": 0, "cost_eur": 0.0}
    if grade == "A":
        return base | {"message": "¡Este producto ya tiene la mejor nota (A)! Disfrútalo.", "valid": True, "skipped": "already A"}
    if group not in set(catalog()["group"]):
        return base | {"message": "Todavía no tenemos alternativas para este tipo de producto.", "valid": True, "skipped": "group not in catalogue"}

    product = {k: label.get(k) for k in ("product_name", "brand", "flavour", "category")}
    key = llm.cache_key("agent", llm.MODEL, PROMPT_VERSION, json.dumps(product, sort_keys=True, ensure_ascii=False), grade, group)
    if (hit := llm.cache_get(key)) is not None:
        return hit | {"cached": True}

    from google.genai import types

    config = types.GenerateContentConfig(temperature=0.2, system_instruction=SYSTEM, tools=[_tool_decl()],
                                         automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
    user = (f"Producto de la foto: {json.dumps(product, ensure_ascii=False)}. "
            f"Nutri-Score estimado: {grade}. Busca alternativas con nota mejor que {grade}.")
    contents = [types.Content(role="user", parts=[types.Part(text=user)])]
    tin = tout = 0
    calls, seen = [], {}
    final = {"codes": [], "message": ""}
    for turn in range(MAX_TURNS):
        response, a, b = llm.generate(contents, config)
        tin, tout = tin + a, tout + b
        cand = response.candidates[0].content
        fcalls = [p.function_call for p in (cand.parts or []) if p.function_call]
        if not fcalls or turn == MAX_TURNS - 1:
            final = _parse_final(response.text or "")
            break
        contents.append(cand)
        parts = []
        for fc in fcalls:
            args = dict(fc.args or {})
            results = search_catalog(group, args.get("keywords", ""), grade, bool(args.get("own_brand_only", False)),
                                     exclude=f"{label.get('product_name') or ''} {label.get('brand') or ''}")
            for r in results:
                seen[r["code"]] = r
            calls.append({"keywords": args.get("keywords", ""), "own_brand_only": bool(args.get("own_brand_only", False)), "n_results": len(results)})
            parts.append(types.Part.from_function_response(name="search_catalog", response={"results": results}))
        contents.append(types.Content(role="user", parts=parts))

    # guardrail: only products the tool returned, same group, strictly better grade
    cat = catalog().set_index("code")
    suggestions = []
    for code in final["codes"]:
        if code in seen and code in cat.index and cat.loc[code, "group"] == group and cat.loc[code, "grade"] < grade:
            r = cat.loc[code]
            suggestions.append({"code": code, "name": r["name"], "brand": r["brand"], "nutriscore": r["grade"], "own_brand": bool(r["own_brand"])})
    valid = len(suggestions) == len(final["codes"])
    message = final["message"] if (suggestions or not final["codes"]) else "No hemos encontrado una alternativa fiable para este producto."
    out = {"suggestions": suggestions, "message": message, "tool_calls": calls, "tokens_in": tin, "tokens_out": tout,
           "cost_eur": llm.cost_eur(tin, tout), "valid": valid}
    llm.cache_put(key, out)
    return out | {"cached": False}
