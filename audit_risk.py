"""Audit the exported fault model on the public AI4I holdout."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from maintenance_model import MODEL_FILE, MODEL_VERSION, assess, model_features
from train_risk import (
    CANDIDATES, EVALUATION_FILE, bound_readings, ranges, read_dataset, split_summary,
    threshold_result, train_candidate,
)

AUDIT_FILE = MODEL_FILE.with_name("risk_audit.json")
REVIEW_SCORE = 0.25
REVIEW_BUDGETS = (0.01, 0.02, 0.05)
FAILURE_MODES = {
    "TWF": "tool wear",
    "HDF": "heat dissipation",
    "PWF": "power",
    "OSF": "overstrain",
    "RNF": "random",
}
BOOTSTRAP_BLOCK_ROWS = 100
BOOTSTRAP_REPLICATES = 1000
EXPERIMENTAL_WEAR_REVIEW_MINUTES = 200
REPLAY_WARMUP_SHARE = 0.30
SENSOR_LIMITS = {
    "temperature_gap_k": "low",
    "mechanical_power_w": "both",
    "torque_times_wear": "high",
    "wear_min": "high",
}


def sensor_rule_scores(fit_rows, fit_labels, readings):
    """Rank by the rarest sensor tail, using nonfault training rows as reference."""
    reference = np.array([
        model_features(row, SENSOR_LIMITS)
        for row, label in zip(fit_rows, fit_labels, strict=True) if label == 0
    ])
    current = np.array([model_features(row, SENSOR_LIMITS) for row in readings])
    n_reference = len(reference)
    if not n_reference:
        raise ValueError("The sensor rule needs nonfault training examples.")

    tail_scores = []
    for column, direction in enumerate(SENSOR_LIMITS.values()):
        values = np.sort(reference[:, column])
        low = (1 + np.searchsorted(values, current[:, column], side="right")) / (n_reference + 1)
        high = (1 + n_reference - np.searchsorted(values, current[:, column], side="left")) / (n_reference + 1)
        if direction == "low":
            tail = low
        elif direction == "high":
            tail = high
        else:
            tail = np.minimum(1, 2 * np.minimum(low, high))
        tail_scores.append(1 - tail)
    return np.max(tail_scores, axis=0)


def at_capacity(labels, ranking_scores, capacity):
    """Evaluate top-k using CSV row order to resolve equal scores."""
    ranked = np.argsort(-ranking_scores, kind="stable")
    selected = ranked[:capacity]
    cutoff = ranking_scores[selected[-1]]
    ahead = ranking_scores > cutoff
    tied = ranking_scores == cutoff
    slots = capacity - int(ahead.sum())
    faults_ahead = int(labels[ahead].sum())
    faults_in_tie = int(labels[tied].sum())
    lowest = faults_ahead + max(0, slots - (int(tied.sum()) - faults_in_tie))
    highest = faults_ahead + min(slots, faults_in_tie)
    caught = int(labels[selected].sum())
    return {
        "faults_caught": caught,
        "nonfaults_flagged": capacity - caught,
        "recall": caught / int(labels.sum()),
        "cutoff_tie_fault_bounds": [lowest, highest],
    }


def ap_block_intervals(labels, model_scores, wear_scores, sensor_scores):
    """Resample contiguous blocks together so the AP comparison stays paired."""
    blocks = np.split(np.arange(len(labels)), np.arange(BOOTSTRAP_BLOCK_ROWS, len(labels), BOOTSTRAP_BLOCK_ROWS))
    rng = np.random.default_rng(42)
    estimates = []
    for _ in range(BOOTSTRAP_REPLICATES):
        sampled = np.concatenate([blocks[index] for index in rng.integers(len(blocks), size=len(blocks))])
        sample_labels = labels[sampled]
        if not sample_labels.any():
            continue
        model_ap = average_precision_score(sample_labels, model_scores[sampled])
        wear_ap = average_precision_score(sample_labels, wear_scores[sampled])
        sensor_ap = average_precision_score(sample_labels, sensor_scores[sampled])
        estimates.append([model_ap, wear_ap, model_ap - wear_ap, sensor_ap, model_ap - sensor_ap])
    if not estimates:
        raise ValueError("Cannot calculate average precision intervals without faults.")
    bounds = np.quantile(estimates, [0.025, 0.975], axis=0).T
    metrics = ("model_ap", "wear_ap", "paired_ap_difference", "sensor_rule_ap", "model_minus_sensor_rule_ap")
    return {
        "block_rows": BOOTSTRAP_BLOCK_ROWS,
        "replicates_used": len(estimates),
        "central_95_percent": dict(zip(metrics, bounds.tolist(), strict=True)),
    }


def fault_mode_results(metadata, labels, flagged):
    flag_matrix = np.array([[row[column] == "1" for column in FAILURE_MODES] for row in metadata])
    categories = {}
    for column, (code, description) in enumerate(FAILURE_MODES.items()):
        mode = flag_matrix[:, column]
        categories[code] = {
            "description": description,
            "labeled_faults": int(np.sum(mode & labels)),
            "caught_by_score_threshold": int(np.sum(mode & labels & flagged)),
            "missed_by_score_threshold": int(np.sum(mode & labels & ~flagged)),
            "mode_flag_without_machine_failure_label": int(np.sum(mode & ~labels)),
        }
    no_mode = ~flag_matrix.any(axis=1)
    categories["no_mode_flag"] = {
        "labeled_faults": int(np.sum(no_mode & labels)),
        "caught_by_score_threshold": int(np.sum(no_mode & labels & flagged)),
        "missed_by_score_threshold": int(np.sum(no_mode & labels & ~flagged)),
    }
    return {
        "categories_can_overlap": True,
        "labeled_faults_with_multiple_modes": int(np.sum(labels & (flag_matrix.sum(axis=1) > 1))),
        "categories": categories,
    }


def expanding_window_diagnostics(readings, labels, metadata, candidate, end):
    """Replay earlier windows, fitting each tree only on the preceding readings."""
    start = int(len(readings) * REPLAY_WARMUP_SHARE)
    boundaries = np.linspace(start, end, num=5, dtype=int)
    replay_labels, replay_flags, replay_rows, windows = [], [], [], []
    for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
        training = readings[:left]
        estimator = train_candidate(candidate, training, labels[:left])
        window = bound_readings(readings[left:right], ranges(training))
        window_labels = labels[left:right]
        scores = estimator.predict_proba([model_features(row, candidate[0]) for row in window])[:, 1]
        windows.append(
            {"training_rows": int(left)}
            | split_summary(window_labels)
            | threshold_result(window_labels, scores, REVIEW_SCORE)
        )
        replay_labels.extend(window_labels == 1)
        replay_flags.extend(scores >= REVIEW_SCORE)
        replay_rows.extend(metadata[left:right])
    return {
        "windows": windows,
        "by_reported_failure_mode": fault_mode_results(
            replay_rows, np.array(replay_labels), np.array(replay_flags)
        ),
    }


def audit(path):
    training_record = json.loads(EVALUATION_FILE.read_text(encoding="utf-8"))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if training_record["model_version"] != MODEL_VERSION or digest != training_record["source_sha256"]:
        raise ValueError("Dataset or version differs from the training record. Rerun train_risk.py first.")

    all_readings, all_labels = read_dataset(path)
    first_holdout_row = training_record["final_fit"]["rows"]
    readings, labels = all_readings[first_holdout_row:], all_labels[first_holdout_row:]
    if not labels.any():
        raise ValueError("The holdout has no positive examples.")

    with path.open(encoding="utf-8-sig", newline="") as stream:
        all_metadata = list(csv.DictReader(stream))
    metadata = all_metadata[first_holdout_row:]
    assessments = [assess(row) for row in readings]
    model_scores = np.array([result["fault_score"] for result in assessments])
    outside = np.array([result["outside_training_range"] for result in assessments])
    wear_scores = np.array([row[4] for row in readings])
    sensor_scores = sensor_rule_scores(
        all_readings[:first_holdout_row], all_labels[:first_holdout_row], readings,
    )
    flagged = model_scores >= REVIEW_SCORE
    positive = labels == 1
    additional_wear_reviews = (wear_scores >= EXPERIMENTAL_WEAR_REVIEW_MINUTES) & ~flagged

    model_ap = float(average_precision_score(labels, model_scores))
    if not np.isclose(model_ap, training_record["holdout"]["model_average_precision"], rtol=0, atol=1e-12):
        raise ValueError("The application model does not reproduce the training record.")

    capacity_comparison = []
    for budget in REVIEW_BUDGETS:
        capacity = max(1, round(len(labels) * budget))
        capacity_comparison.append({
            "target_review_share": budget,
            "flagged_by_each_method": capacity,
            "model": at_capacity(labels, model_scores, capacity),
            "wear_only": at_capacity(labels, wear_scores, capacity),
            "sensor_rule": at_capacity(labels, sensor_scores, capacity),
        })

    variants = {}
    product_types = np.array([row["Type"] for row in metadata])
    for variant in sorted(set(product_types)):
        mask = product_types == variant
        variants[variant] = split_summary(labels[mask]) | threshold_result(labels[mask], model_scores[mask], REVIEW_SCORE)

    chronological_slices = []
    for slice_id, indices in enumerate(np.array_split(np.arange(len(labels)), 3), 1):
        chronological_slices.append(
            {"slice": slice_id} | split_summary(labels[indices])
            | threshold_result(labels[indices], model_scores[indices], REVIEW_SCORE)
        )

    results = {
        "model_version": MODEL_VERSION,
        "source_sha256": digest,
        "export_sha256": hashlib.sha256(MODEL_FILE.read_bytes()).hexdigest(),
        "holdout": split_summary(labels),
        "diagnostic_score_threshold": REVIEW_SCORE,
        "average_precision": {
            "model": model_ap,
            "wear_only": float(average_precision_score(labels, wear_scores)),
            "sensor_rule": float(average_precision_score(labels, sensor_scores)),
        },
        "matched_review_capacity": capacity_comparison,
        "paired_average_precision_intervals": ap_block_intervals(labels, model_scores, wear_scores, sensor_scores),
        "by_reported_failure_mode": fault_mode_results(metadata, positive, flagged),
        "earlier_expanding_window_replay": expanding_window_diagnostics(
            all_readings, all_labels, all_metadata,
            CANDIDATES[training_record["selected_candidate"]], first_holdout_row,
        ),
        "experimental_wear_override": {
            "wear_minutes_at_or_above": EXPERIMENTAL_WEAR_REVIEW_MINUTES,
            "additional_reviews": int(additional_wear_reviews.sum()),
            "additional_faults_caught": int(np.sum(additional_wear_reviews & positive)),
            "additional_nonfaults_flagged": int(np.sum(additional_wear_reviews & ~positive)),
            "by_reported_failure_mode": fault_mode_results(metadata, positive, flagged | additional_wear_reviews),
        },
        "by_product_variant": variants,
        "by_holdout_period": chronological_slices,
        "outside_training_range": {
            "readings": int(outside.sum()),
            "faults": int(np.sum(outside & positive)),
            "additional_reviews_if_all_outside_are_reviewed": int(np.sum(outside & ~flagged)),
        },
    }
    AUDIT_FILE.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for row in capacity_comparison:
        print(f"{row['flagged_by_each_method']} reviews each: model catches {row['model']['faults_caught']}, "
              f"wear-only catches {row['wear_only']['faults_caught']}, and the sensor rule catches "
              f"{row['sensor_rule']['faults_caught']} of {int(labels.sum())} faults.")
    print(f"Wrote {AUDIT_FILE.relative_to(MODEL_FILE.parent.parent)}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    audit(parser.parse_args().csv_path)
