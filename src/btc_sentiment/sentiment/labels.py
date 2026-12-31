"""Read checkpoint semantics instead of assuming the classifier's label ordering."""
import numpy as np

CLASSES = ["negative", "neutral", "positive"]
ALIASES = {"negative": "negative", "bearish": "negative", "neutral": "neutral",
           "positive": "positive", "bullish": "positive"}


def resolve_labels(id2label, label2id=None):
    result = {}
    for index, label in id2label.items():
        if str(label).lower() not in ALIASES:
            raise ValueError(f"Unknown checkpoint label: {label}; manual source verification required")
        result[int(index)] = ALIASES[str(label).lower()]
        if label2id is not None and int(label2id[label]) != int(index):
            raise ValueError("Checkpoint id2label and label2id disagree")
    if set(result) != {0, 1, 2} or set(result.values()) != set(CLASSES):
        raise ValueError("Expected exactly one positive/bullish, negative/bearish and neutral label")
    return result


def neural_result(probabilities, labels):
    values = np.asarray(probabilities, dtype=float)
    if values.shape != (3,) or not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError("Invalid classifier probabilities")
    if not np.isclose(values.sum(), 1, atol=1e-5):
        raise ValueError("Classifier probabilities do not sum to one")
    semantic = {labels[i]: float(value) for i, value in enumerate(values)}
    return {"positive_probability": semantic["positive"],
            "negative_probability": semantic["negative"],
            "neutral_probability": semantic["neutral"],
            "predicted_class": labels[int(values.argmax())],
            "sentiment_score": semantic["positive"] - semantic["negative"]}
