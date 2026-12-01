"""
Component 1 (vision): Gemini reads the photo of the pack and returns the
nutrition table as numbers, plus what kind of product it is.

Input: a photo (front and/or back of the pack; the App tab joins two photos side by side).
Output: a dict with the nutrients per 100 g / 100 ml, the product type, the label
language and how legible the table was. This dict is the input of the Nutri-Score model.
"""

import io
from typing import Literal, Optional

from PIL import Image, ImageOps
from pydantic import BaseModel, Field

import llm

PROMPT_VERSION = "label-reader-v3"

CATEGORIES = Literal[
    "salty_snacks", "biscuits_cakes", "chocolate_sweets", "dairy_desserts", "breakfast_cereals", "nuts",
    "beverages", "cheese", "fats_oils", "other_food", "alcohol", "supplement", "fresh_unpackaged", "not_food",
]


class Label(BaseModel):
    is_packaged_food: bool = Field(description="True if the photo shows a packaged food or non-alcoholic drink")
    category: CATEGORIES = Field(description=(
        "salty_snacks (crisps, crackers, popcorn, savoury snacks), biscuits_cakes (biscuits, cookies, cakes, pastries), "
        "chocolate_sweets (chocolate, sweets, candy, cocoa), dairy_desserts (yogurts, puddings, dairy desserts), "
        "breakfast_cereals (cereals, cereal bars), nuts (nuts, seeds, dried fruit snacks), beverages (soft drinks, juices, "
        "plant drinks, milk drinks), cheese, fats_oils (oils, butter, margarine), other_food (any other packaged food), "
        "alcohol (wine, beer, spirits), supplement (food supplements, protein powders), fresh_unpackaged (loose fruit, "
        "vegetables), not_food"))
    product_name: Optional[str] = Field(description="Product name as printed, short, or null")
    brand: Optional[str] = Field(description="Brand as printed, or null")
    flavour: Optional[str] = Field(description="Flavour or main characteristic in Spanish, e.g. 'barbacoa', 'chocolate negro', 'natural', or null")
    label_language: str = Field(description="ISO 639-1 code of the main language of the nutrition table, e.g. 'es', 'fr', 'de'")
    nutrition_table_visible: bool = Field(description="True if a nutrition table is visible and readable in the photo")
    values_per: Literal["100g", "100ml", "serving_only", "none"] = Field(description="What the values you report refer to")
    energy_kcal: Optional[float] = Field(description="Energy in kcal per 100 g/ml (if only kJ is shown, divide by 4.184)")
    fat: Optional[float] = Field(description="Fat, g per 100 g/ml")
    saturated_fat: Optional[float] = Field(description="Saturated fat, g per 100 g/ml")
    carbohydrates: Optional[float] = Field(description="Carbohydrates, g per 100 g/ml")
    sugars: Optional[float] = Field(description="Sugars, g per 100 g/ml")
    fiber: Optional[float] = Field(description="Fibre, g per 100 g/ml, null if not printed")
    proteins: Optional[float] = Field(description="Protein, g per 100 g/ml")
    salt: Optional[float] = Field(description="Salt, g per 100 g/ml (if only sodium is shown, multiply by 2.5)")
    printed_nutriscore: Optional[Literal["A", "B", "C", "D", "E"]] = Field(description="The Nutri-Score letter printed on the pack, or null")
    legibility: float = Field(description="0 to 1: how sure you are that every number you report is read correctly")


INSTRUCTIONS = """You read food labels for a supermarket app.
Look at the photo (it may show the front and the back of one pack side by side).
Fill every field. Report nutrition values per 100 g (or per 100 ml for drinks), exactly as printed.
If the table only gives values per serving, set values_per to "serving_only" and leave the nutrients null.
Never guess a number you cannot read: use null. Use a comma or a dot as printed, but return numbers.
Write product_name, brand and flavour exactly as on the pack, never any person's name."""

NUTRIENTS = ["energy_kcal", "fat", "saturated_fat", "carbohydrates", "sugars", "fiber", "proteins", "salt"]


def prepare_image(path: str, max_side: int = 1600) -> bytes:
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return buf.getvalue()


def read_label(path: str) -> dict:
    """Returns {"label": {...}, "tokens_in", "tokens_out", "cost_eur", "cached"}."""
    from google.genai import types

    data = prepare_image(path)
    key = llm.cache_key("vision", llm.MODEL, PROMPT_VERSION, data)
    if (hit := llm.cache_get(key)) is not None:
        return hit | {"cached": True}
    config = types.GenerateContentConfig(
        temperature=0,
        system_instruction=INSTRUCTIONS,
        response_mime_type="application/json",
        response_schema=Label,
    )
    response, tin, tout = llm.generate([types.Part.from_bytes(data=data, mime_type="image/jpeg"), "Read this label."], config)
    label = Label.model_validate_json(response.text).model_dump()
    out = {"label": label, "tokens_in": tin, "tokens_out": tout, "cost_eur": llm.cost_eur(tin, tout)}
    llm.cache_put(key, out)
    return out | {"cached": False}
