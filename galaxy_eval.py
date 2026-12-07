"""Shared evaluation utilities for every classifier (classical and deep).

All models are scored by the same function so that numbers are comparable:
macro F1 (primary), accuracy, balanced accuracy, per-class precision / recall / F1,
macro one-vs-rest ROC-AUC, per-class ROC-AUC and PR-AUC (threshold-free), and the
row-normalized confusion matrix.

Threshold-free per-class metrics (ROC-AUC, PR-AUC) matter for hypothesis H1:
recall depends on the decision rule and on class weighting, so a recall gap alone
could be a calibration artifact. Reporting PR-AUC for Disturbed / Merging guards
against that.
"""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score)

CLASSES = ["Disturbed", "Merging", "Round Smooth", "In-between Round Smooth",
           "Cigar-Shaped Smooth", "Barred Spiral", "Unbarred Tight Spiral",
           "Unbarred Loose Spiral", "Edge-on without Bulge", "Edge-on with Bulge"]
N_CLASSES = len(CLASSES)
H1_CLASSES = (0, 1)  # Disturbed, Merging


def load_split_indices(root, data_version="data_v1"):
    """Frozen original-row indices of the shared train / validation / test split."""
    folder = Path(root) / "metadata" / data_version
    return {s: np.array(json.loads((folder / f"{s}_indices.json").read_text()), dtype=np.int64)
            for s in ("train", "validation", "test")}


def balanced_class_weights(y, n_classes=N_CLASSES):
    """w_c = n / (K * n_c), the same rule as scikit-learn's class_weight='balanced'."""
    counts = np.bincount(y, minlength=n_classes).astype(float)
    return len(y) / (n_classes * np.maximum(counts, 1))


def compute_metrics(y_true, proba):
    """Score class-probability predictions. proba has shape (n, 10) and rows sum to 1."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=np.float64)
    y_pred = proba.argmax(1)
    labels = np.arange(N_CLASSES)
    p, r, f, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    onehot = np.eye(N_CLASSES)[y_true]
    per_class = []
    for c in labels:
        has_both = 0 < onehot[:, c].sum() < len(y_true)
        per_class.append({
            "class_id": int(c), "class_name": CLASSES[c], "support": int(support[c]),
            "precision": float(p[c]), "recall": float(r[c]), "f1": float(f[c]),
            "roc_auc": float(roc_auc_score(onehot[:, c], proba[:, c])) if has_both else float("nan"),
            "pr_auc": float(average_precision_score(onehot[:, c], proba[:, c])) if has_both else float("nan"),
        })
    try:
        macro_auc = float(roc_auc_score(y_true, proba, multi_class="ovr", average="macro", labels=labels))
    except ValueError:
        macro_auc = float("nan")
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "n": int(len(y_true)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_roc_auc_ovr": macro_auc,
        "min_class_recall": float(r.min()),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_row_normalized": (cm / np.maximum(cm.sum(1, keepdims=True), 1)).round(4).tolist(),
    }


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def save_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    for r in rows[1:]:
        fields += [k for k in r if k not in fields]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def save_predictions(path, original_indices, y_true, proba):
    """Per-image probabilities, kept for paired tests, bootstrap CIs and error galleries."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, original_indices=np.asarray(original_indices), y=np.asarray(y_true),
                        proba=np.asarray(proba, dtype=np.float32))


def write_run_outputs(out_dir, split_name, original_indices, y_true, proba):
    """Write metrics JSON, per-class CSV and predictions for one evaluated split."""
    out_dir = Path(out_dir)
    metrics = compute_metrics(y_true, proba)
    save_json(out_dir / f"{split_name}_metrics.json", metrics)
    save_csv(out_dir / f"{split_name}_per_class.csv", metrics["per_class"])
    save_predictions(out_dir / f"{split_name}_predictions.npz", original_indices, y_true, proba)
    return metrics


def softmax(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)
