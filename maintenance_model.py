"""Local scoring and operating readings for the AI4I prototype."""

import json
import math
from functools import lru_cache
from pathlib import Path

MODEL_FILE = Path(__file__).parent / "data" / "risk_tree.json"
MODEL_VERSION = "ai4i-tree-v1"
FEATURES = ("air_k", "process_k", "speed_rpm", "torque_nm", "wear_min", "type_m", "type_h")
VARIANTS = {"L", "M", "H"}
MAINTENANCE_CONTEXTS = {"no_history", "recent_service", "repeat_alert"}


def feature_vector(variant, air, process, speed, torque, wear):
    return [air, process, speed, torque, wear, int(variant == "M"), int(variant == "H")]


def parse_readings(raw):
    parts = [part.strip() for part in raw.split(",")]
    if len(parts) not in (6, 7) or parts[0].upper() not in VARIANTS:
        raise ValueError("Enter variant L, M or H followed by five readings and optional maintenance context.")
    context = parts[6].lower() if len(parts) == 7 else "no_history"
    if context not in MAINTENANCE_CONTEXTS:
        raise ValueError("Use no_history, recent_service or repeat_alert as the maintenance context.")
    try:
        air, process, speed, torque, wear = map(float, parts[1:6])
    except ValueError:
        raise ValueError("Enter numbers for each reading.") from None
    if not all(math.isfinite(value) for value in (air, process, speed, torque, wear)):
        raise ValueError("Readings must be finite numbers.")
    if min(air, process, speed) <= 0 or min(torque, wear) < 0:
        raise ValueError("Temperatures and speed must be positive. Torque and wear must be nonnegative.")
    return feature_vector(parts[0].upper(), air, process, speed, torque, wear), context


@lru_cache(maxsize=1)
def load_tree():
    return json.loads(MODEL_FILE.read_text(encoding="utf-8"))


def assess(values):
    model = load_tree()
    outside_training_range = any(
        value < low or value > high
        for value, (low, high) in zip(values[:5], model["ranges"], strict=True)
    )
    nodes = model["nodes"]
    index = 0
    while "feature" in nodes[index]:
        node = nodes[index]
        index = node["left"] if values[node["feature"]] <= node["threshold"] else node["right"]
    return {
        "fault_score": nodes[index]["score"],
        "outside_training_range": outside_training_range,
    }
