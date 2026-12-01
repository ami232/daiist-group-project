"""
Component 3 (agentic LLM): with the product that component 1 read and the grade that
component 2 predicted, a Gemini agent searches the catalogue with a tool and suggests
a product of similar taste with a better Nutri-Score, preferring the chain's own brand.

Tool: search_catalog(keywords, better_than, own_brand_only). The agent decides the
keywords (flavour, type), may search more than once (e.g. first own brand only,
then any brand), and writes a short message for the customer. A code guardrail
then checks every suggestion (`guardrail`): it must exist in the catalogue, be of
the same product type, have a strictly better grade, be unique and keep the
original's dietary claims (gluten-free, lactose-free, vegan). It also checks the
message: grades it mentions must match the suggestions, no diet/medical claims,
no shaming. Anything intercepted is dropped and the message is rewritten from a
template, and the reasons are kept in `guardrail_issues`. The guardrail also runs
on cached answers, so tightening it applies to the eval cache without new calls.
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
MAX_MESSAGE_WORDS = 60  # prompt asks for 45; small margin before we call it a violation

# Dietary claims a customer may depend on (allergy, intolerance, ethics): if the
# original has one, every suggestion must have it too.
DIETARY = {
    "gluten_free": ("sin gluten", "gluten free", "gluten-free", "sans gluten", "senza glutine", "glutenfrei"),
    "lactose_free": ("sin lactosa", "lactose free", "lactose-free", "sans lactose", "0% lactosa"),
    "vegan": ("vegan", "vegano", "vegana", "100% vegetal"),
}
# Diet/medical claims and shaming words the message must not contain.
BANNED = ("dieta", "adelgaz", "perder peso", "medic", "enfermedad", "curar", "previene", "colesterol",
          "diabet", "engorda", "malo", "insano", "poco saludable", "basura", "culpa")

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


def dietary_claims(*texts) -> set[str]:
    text = _norm(" ".join(str(t) for t in texts if t))
    return {claim for claim, words in DIETARY.items() if any(_norm(w) in text for w in words)}


def search_catalog(group: str, keywords: str, better_than: str, own_brand_only: bool = False, exclude: str = "",
                   required: frozenset = frozenset()) -> list[dict]:
    df = catalog()
    df = df[(df["group"] == group) & (df["grade"] < better_than)]
    if own_brand_only:
        df = df[df["own_brand"]]
    for claim in required:  # never offer a product that loses a dietary claim of the original
        df = df[df["_text"].map(lambda t, w=DIETARY[claim]: any(_norm(x) in t for x in w))]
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


def _template(suggestions: list[dict]) -> str:
    if not suggestions:
        return "No hemos encontrado una alternativa parecida con mejor Nutri-Score que podamos recomendarte con seguridad."
    names = " o ".join(f"{s['name']} ({s['brand']}, Nutri-Score {s['nutriscore']})" for s in suggestions)
    return f"Si te gusta este producto, prueba {names}."


def check_message(message: str, suggestions: list[dict], proposed: list[str] = ()) -> list[str]:
    """Problems in the customer message. Grades are checked against what the agent proposed,
    so a dropped product is reported once (by the product checks), not again here."""
    issues, text = [], _norm(message)
    if not message.strip():
        issues.append("empty message")
    cat = catalog().set_index("code")
    grades = {s["nutriscore"] for s in suggestions} | {cat.loc[c, "grade"] for c in proposed if c in cat.index}
    for g in re.findall(r"nutri-?\s?score\s*(?:de\s*)?\(?([a-e])\b", text):
        if g.upper() not in grades:
            issues.append(f"message mentions grade {g.upper()} not among the suggestions")
    issues += [f"banned term '{w}'" for w in BANNED if re.search(rf"\b{re.escape(_norm(w))}", text)]
    if (suggestions or proposed) and not text.startswith("si te gusta"):
        issues.append("message does not start with 'Si te gusta'")
    if len(message.split()) > MAX_MESSAGE_WORDS:
        issues.append(f"message longer than {MAX_MESSAGE_WORDS} words")
    return issues


def guardrail(proposed: list[str], message: str, seen: dict | None, label: dict, grade: str, group: str) -> dict:
    """Keeps only safe suggestions and a consistent message. `seen` is what the tool returned
    (None for cached answers, whose codes already passed the existence check)."""
    cat = catalog().set_index("code")
    required = dietary_claims(label.get("product_name"), label.get("flavour"))
    suggestions, issues = [], []
    for code in proposed:
        if code in {s["code"] for s in suggestions}:
            issues.append(f"{code}: duplicate"); continue
        if (seen is not None and code not in seen) or code not in cat.index:
            issues.append(f"{code}: not returned by the tool"); continue
        r = cat.loc[code]
        if r["group"] != group:
            issues.append(f"{code}: other product type ({r['group']})"); continue
        if not r["grade"] < grade:
            issues.append(f"{code}: grade {r['grade']} not better than {grade}"); continue
        if missing := required - dietary_claims(r["name"]):
            issues.append(f"{code}: loses {', '.join(sorted(missing))}"); continue
        suggestions.append({"code": code, "name": r["name"], "brand": r["brand"], "nutriscore": r["grade"], "own_brand": bool(r["own_brand"])})
    msg_issues = check_message(message, suggestions, proposed)
    issues += msg_issues
    final_message = message if not issues else _template(suggestions)
    return {"suggestions": suggestions, "message": final_message, "valid": not issues, "guardrail_issues": issues,
            "proposed": proposed, "proposed_message": message, "dietary_required": sorted(required)}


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
        # re-check cached answers with the current guardrail
        proposed = hit.get("proposed", [s["code"] for s in hit["suggestions"]])
        message = hit.get("proposed_message", hit["message"])
        return hit | guardrail(proposed, message, None, label, grade, group) | {"cached": True}

    from google.genai import types

    config = types.GenerateContentConfig(temperature=0.2, system_instruction=SYSTEM, tools=[_tool_decl()],
                                         automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
    required = frozenset(dietary_claims(label.get("product_name"), label.get("flavour")))
    user = (f"Producto de la foto: {json.dumps(product, ensure_ascii=False)}. "
            f"Nutri-Score estimado: {grade}. Busca alternativas con nota mejor que {grade}.")
    if required:  # the tool already filters on these; telling the agent keeps the message consistent
        user += f" El producto es {', '.join(DIETARY[c][0] for c in sorted(required))}: las alternativas deben serlo también."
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
                                     exclude=f"{label.get('product_name') or ''} {label.get('brand') or ''}", required=required)
            for r in results:
                seen[r["code"]] = r
            calls.append({"keywords": args.get("keywords", ""), "own_brand_only": bool(args.get("own_brand_only", False)), "n_results": len(results)})
            parts.append(types.Part.from_function_response(name="search_catalog", response={"results": results}))
        contents.append(types.Content(role="user", parts=parts))

    checked = guardrail(final["codes"], final["message"], seen, label, grade, group)
    out = checked | {"tool_calls": calls, "tokens_in": tin, "tokens_out": tout, "cost_eur": llm.cost_eur(tin, tout)}
    llm.cache_put(key, out)
    return out | {"cached": False}
