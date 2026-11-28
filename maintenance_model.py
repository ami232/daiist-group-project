"""Local scoring and operating readings for the AI4I prototype."""

import json
import math
import struct
from functools import lru_cache
from pathlib import Path

MODEL_FILE = Path(__file__).parent / "data" / "risk_tree.json"
MODEL_VERSION = "ai4i-tree-v2"
FEATURES = ("air_k", "process_k", "speed_rpm", "torque_nm", "wear_min", "type_m", "type_h")
DERIVED_FEATURES = ("temperature_gap_k", "mechanical_power_w", "torque_times_wear")
VARIANTS = {"L", "M", "H"}
MAINTENANCE_CONTEXTS = {"no_history", "recent_service", "repeat_alert"}


def feature_vector(variant, air, process, speed, torque, wear):
    return [air, process, speed, torque, wear, int(variant == "M"), int(variant == "H")]


def model_features(values, feature_names):
    """Select and order the features recorded in the fitted model."""
    air, process, speed, torque, wear = values[:5]
    by_name = dict(zip(FEATURES, values, strict=True))
    by_name.update(zip(DERIVED_FEATURES, (process - air, torque * speed * math.tau / 60, torque * wear)))
    return [by_name[name] for name in feature_names]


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


def tree_score(values, model):
    """Score one reading with the exported tree, using sklearn's input precision."""
    vector = model_features(values, model["features"])
    vector = [struct.unpack("!f", struct.pack("!f", value))[0] for value in vector]
    nodes = model["nodes"]
    index = 0
    while "feature" in nodes[index]:
        node = nodes[index]
        index = node["left"] if vector[node["feature"]] <= node["threshold"] else node["right"]
    return nodes[index]["score"]


def assess(values):
    model = load_tree()
    # Route unsupported readings for review and keep their model features inside the fitted ranges.
    bounded = [min(max(value, low), high) for value, (low, high) in zip(values[:5], model["ranges"], strict=True)]
    return {
        "fault_score": tree_score(bounded + list(values[5:]), model),
        "outside_training_range": bounded != list(values[:5]),
    }
