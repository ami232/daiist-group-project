"""Train and export the compact tree from UCI's AI4I CSV."""

import argparse
import csv
import json

from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.tree import DecisionTreeClassifier

from maintenance_model import FEATURES, MODEL_FILE, feature_vector

SENSOR_COLUMNS = (
    "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
    "Torque [Nm]", "Tool wear [min]",
)
PROTOTYPE_THRESHOLD = 0.25


def train(csv_path):
    with open(csv_path, encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    values = [feature_vector(row["Type"], *(float(row[name]) for name in SENSOR_COLUMNS)) for row in rows]
    labels = [int(row["Machine failure"]) for row in rows]
    split = int(len(rows) * 0.7)
    train_values, holdout_values = values[:split], values[split:]
    train_labels, holdout_labels = labels[:split], labels[split:]
    model = DecisionTreeClassifier(max_depth=7, min_samples_leaf=12, random_state=42)
    model.fit(train_values, train_labels)
    probabilities = model.predict_proba(holdout_values)[:, 1]
    predictions = probabilities >= PROTOTYPE_THRESHOLD
    print(f"Holdout: {len(holdout_labels)} rows. Fault prevalence: {sum(holdout_labels) / len(holdout_labels):.1%}")
    print(f"Average precision: {average_precision_score(holdout_labels, probabilities):.3f}")
    print(f"At {PROTOTYPE_THRESHOLD:.2f}: precision {precision_score(holdout_labels, predictions, zero_division=0):.3f}, "
          f"recall {recall_score(holdout_labels, predictions, zero_division=0):.3f}")

    tree = model.tree_
    nodes = []
    for index in range(tree.node_count):
        left, right = int(tree.children_left[index]), int(tree.children_right[index])
        if left == right:
            weight = tree.value[index][0]
            nodes.append({"score": round(float(weight[1] / sum(weight)), 6)})
        else:
            nodes.append({"feature": int(tree.feature[index]), "threshold": float(tree.threshold[index]),
                          "left": left, "right": right})
    ranges = [[min(values), max(values)] for values in list(zip(*train_values))[:5]]
    MODEL_FILE.write_text(json.dumps({"features": FEATURES, "ranges": ranges, "nodes": nodes}, indent=2) + "\n")
    print(f"Exported {len(nodes)} decision tree nodes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path")
    train(parser.parse_args().csv_path)
