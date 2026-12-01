"""Compare compact AI4I classifiers and export the selected fault model."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.tree import DecisionTreeClassifier

from maintenance_model import (
    DERIVED_FEATURES, FEATURES, MODEL_FILE, MODEL_VERSION, feature_vector, model_features, tree_score,
)

SENSOR_COLUMNS = (
    "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
    "Torque [Nm]", "Tool wear [min]",
)
CANDIDATES = {
    "raw_tree": (FEATURES, 7, 12),
    "derived_shallow_tree": (FEATURES + DERIVED_FEATURES, 4, 24),
    "derived_tree": (FEATURES + DERIVED_FEATURES, 7, 12),
}
THRESHOLDS = (0.08, 0.15, 0.25, 0.35, 0.50)
EVALUATION_FILE = MODEL_FILE.with_name("risk_evaluation.json")


def read_dataset(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    readings = [
        feature_vector(row["Type"], *(float(row[name]) for name in SENSOR_COLUMNS))
        for row in rows
    ]
    targets = np.array([int(row["Machine failure"]) for row in rows])
    return readings, targets


def ranges(readings):
    return [[min(column), max(column)] for column in list(zip(*readings))[:len(SENSOR_COLUMNS)]]


def bound_readings(readings, limits):
    return [
        [min(max(value, low), high) for value, (low, high) in zip(row[:5], limits, strict=True)] + row[5:]
        for row in readings
    ]


def train_candidate(spec, readings, labels):
    names, depth, leaf_size = spec
    estimator = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf_size, random_state=42)
    estimator.fit([model_features(row, names) for row in readings], labels)
    return estimator


def split_summary(labels):
    return {"rows": len(labels), "faults": int(labels.sum()), "fault_share": float(labels.mean())}


def threshold_result(labels, scores, threshold):
    fault = labels == 1
    selected = scores >= threshold
    true_positives = int(np.sum(fault & selected))
    false_positives = int(np.sum(~fault & selected))
    routed = int(selected.sum())
    return {
        "threshold": threshold,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": int(fault.sum()) - true_positives,
        "true_negatives": len(labels) - int(fault.sum()) - false_positives,
        "precision": true_positives / routed if routed else None,
        "recall": true_positives / int(fault.sum()) if fault.any() else None,
        "score_at_or_above_threshold_share": routed / len(labels),
    }


def export_tree(estimator, feature_names, limits):
    tree = estimator.tree_
    nodes = []
    for index in range(tree.node_count):
        left, right = int(tree.children_left[index]), int(tree.children_right[index])
        if left == right:
            weights = tree.value[index][0]
            nodes.append({"score": float(weights[1] / sum(weights))})
        else:
            nodes.append({
                "feature": int(tree.feature[index]),
                "threshold": float(tree.threshold[index]),
                "left": left,
                "right": right,
            })
    return {"version": MODEL_VERSION, "features": list(feature_names), "ranges": limits, "nodes": nodes}


def train(path):
    readings, labels = read_dataset(path)
    train_end = int(len(readings) * 0.55)
    validation_end = int(len(readings) * 0.70)
    train_rows, train_labels = readings[:train_end], labels[:train_end]
    validation, validation_labels = readings[train_end:validation_end], labels[train_end:validation_end]
    validation_bounded = bound_readings(validation, ranges(train_rows))

    validation_results = {}
    for name, spec in CANDIDATES.items():
        estimator = train_candidate(spec, train_rows, train_labels)
        estimates = estimator.predict_proba([model_features(row, spec[0]) for row in validation_bounded])[:, 1]
        validation_results[name] = {
            "average_precision": float(average_precision_score(validation_labels, estimates)),
            "features": list(spec[0]),
            "max_depth": spec[1],
            "min_samples_leaf": spec[2],
        }
    selected = max(validation_results, key=lambda name: validation_results[name]["average_precision"])
    training, training_labels = readings[:validation_end], labels[:validation_end]
    final_tree = train_candidate(CANDIDATES[selected], training, training_labels)
    limits = ranges(training)
    exported = export_tree(final_tree, CANDIDATES[selected][0], limits)

    holdout, holdout_labels = readings[validation_end:], labels[validation_end:]
    holdout_bounded = bound_readings(holdout, limits)
    scores = np.array([tree_score(row, exported) for row in holdout_bounded])
    sklearn_scores = final_tree.predict_proba([model_features(row, exported["features"]) for row in holdout_bounded])[:, 1]
    np.testing.assert_allclose(scores, sklearn_scores, rtol=0, atol=1e-12)
    wear_only = [row[4] for row in holdout]
    summary = {
        "model_version": MODEL_VERSION,
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "split_order": "original UCI CSV row order",
        "train": split_summary(train_labels),
        "validation": split_summary(validation_labels),
        "validation_candidates": validation_results,
        "selected_candidate": selected,
        "final_fit": split_summary(training_labels),
        "holdout": split_summary(holdout_labels) | {
            "model_average_precision": float(average_precision_score(holdout_labels, scores)),
            "wear_only_average_precision": float(average_precision_score(holdout_labels, wear_only)),
            "brier_loss": float(brier_score_loss(holdout_labels, scores)),
            "outside_training_ranges": sum(before != after for before, after in zip(holdout, holdout_bounded, strict=True)),
            "thresholds": [threshold_result(holdout_labels, scores, threshold) for threshold in THRESHOLDS],
        },
    }
    MODEL_FILE.write_text(json.dumps(exported, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    EVALUATION_FILE.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Selected {selected} using validation average precision. Exported {len(exported['nodes'])} nodes.")
    print(json.dumps(summary["holdout"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    train(parser.parse_args().csv_path)
