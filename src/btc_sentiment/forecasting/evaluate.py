"""Pooled, quarterly, and matched metrics on chronologically aligned predictions."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score)


def metrics(frame):
    truth = frame.target.to_numpy()
    predicted = frame.prediction.to_numpy()
    tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
    both = tn + fp > 0 and fn + tp > 0
    probability = frame.probability
    if probability.notna().any() and not probability.notna().all():
        raise ValueError("A prediction run has partial probability output")
    has_probability = probability.notna().all()
    return {
        "rows": len(frame), "negative": int(tn + fp), "positive": int(fn + tp),
        "accuracy": float(accuracy_score(truth, predicted)),
        "balanced_accuracy": float((tn / (tn + fp) + tp / (tp + fn)) / 2) if both else None,
        "precision": float(precision_score(truth, predicted, zero_division=0)),
        "recall": float(recall_score(truth, predicted, zero_division=0)),
        "f1": float(f1_score(truth, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(truth, probability)) if has_probability and both else None,
        "log_loss": float(log_loss(truth, probability, labels=[0, 1])) if has_probability else None,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


COHORTS = {"common": None, "matched_strict": "matched_strict_eligible",
           "matched_retrospective": "matched_retrospective_eligible",
           "matched_cross_policy": "matched_both_eligible"}


def cohort_frame(frame, cohort):
    mask = COHORTS[cohort]
    return frame if mask is None else frame.loc[frame[mask]]


def paired(left, right):
    columns = ["date", "target_date", "target", "fold"]
    pd.testing.assert_frame_equal(left[columns].reset_index(drop=True), right[columns].reset_index(drop=True))
    a, b = metrics(left), metrics(right)
    left_correct = left.prediction.to_numpy() == left.target.to_numpy()
    right_correct = right.prediction.to_numpy() == right.target.to_numpy()
    result = {"rows": len(left), "left_only_correct": int(np.sum(left_correct & ~right_correct)),
              "right_only_correct": int(np.sum(right_correct & ~left_correct))}
    for metric in ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "log_loss"):
        result[f"delta_{metric}"] = a[metric] - b[metric] if a[metric] is not None and b[metric] is not None else None
    return result
