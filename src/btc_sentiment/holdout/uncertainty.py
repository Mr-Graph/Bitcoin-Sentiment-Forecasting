"""Paired calendar-block bootstrap for fixed predictions."""
import numpy as np


def moving_block_indices(days, block, resamples, seed):
    if not 1 <= block <= days or resamples < 1:
        raise ValueError("Invalid block size or resample count")
    rng = np.random.default_rng(seed)
    blocks_per_sample = (days + block - 1) // block
    starts = rng.integers(0, days - block + 1, size=(resamples, blocks_per_sample))
    return (starts[:, :, None] + np.arange(block)).reshape(resamples, -1)[:, :days]


def paired_intervals(labels, left, right, matched, indices, confidence):
    """Resample the calendar first, and then filter each sample by its coverage mask."""
    labels, left, right = (np.asarray(series) for series in (labels, left, right))
    matched = np.asarray(matched, dtype=bool)
    if not all(np.isin(item, [0, 1]).all() for item in (labels, left, right)):
        raise ValueError("Bootstrap requires paired, binary outcomes and predictions")
    correct_delta = (left == labels).astype(int) - (right == labels).astype(int)

    def differences(y, delta, keep):
        positive = keep & (y == 1)
        negative = keep & (y == 0)
        counts = keep.sum(axis=-1)
        pos_counts, neg_counts = positive.sum(axis=-1), negative.sum(axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            accuracy = (delta * keep).sum(axis=-1) / counts
            balanced = ((delta * positive).sum(axis=-1) / pos_counts
                        + (delta * negative).sum(axis=-1) / neg_counts) / 2
        return counts, accuracy, balanced

    observed_n, observed_accuracy, observed_balanced = differences(labels, correct_delta, matched)
    rows, accuracy, balanced = differences(labels[indices], correct_delta[indices], matched[indices])

    def summarize(observed, samples):
        valid = samples[np.isfinite(samples)]
        tail = (1 - confidence) / 2
        return {"observed_difference": float(observed) if np.isfinite(observed) else None,
                "interval": np.quantile(valid, [tail, 1 - tail]).tolist() if len(valid) else None,
                "valid_resamples": len(valid), "invalid_resamples": len(samples) - len(valid)}

    return {"observed_pairs": int(observed_n), "min_resampled_pairs": int(rows.min()),
            "max_resampled_pairs": int(rows.max()), "empty_resamples": int((rows == 0).sum()),
            "accuracy": summarize(observed_accuracy, accuracy),
            "balanced_accuracy": summarize(observed_balanced, balanced)}
