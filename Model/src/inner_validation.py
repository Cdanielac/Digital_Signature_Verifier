"""Pure helpers for the inner-validation sensitivity check of the Exp 8 cross-validation.

Nothing here touches the global RNG, the disk or a model, so every function is unit tested.
"""

import math
import os
import random

import numpy as np
from sklearn.metrics import auc as sk_auc, roc_curve


def select_epoch(aucs, patience=4):
    """Replicates the Exp 8 early-stopping rule on an AUC curve.

    Returns (best_idx, stop_idx), both 0-based. Best starts at 0.0 and an improvement must be
    strictly greater; the counter resets on improvement and training stops when it reaches
    `patience`. If it never stops, stop_idx is the last epoch.
    """
    if len(aucs) == 0:
        raise ValueError("aucs must not be empty")
    best_auc, best_idx, without_improvement = 0.0, 0, 0
    for idx, value in enumerate(aucs):
        if value > best_auc:
            best_auc, best_idx, without_improvement = value, idx, 0
        else:
            without_improvement += 1
            if without_improvement >= patience:
                return best_idx, idx
    return best_idx, len(aucs) - 1


def inner_split(personas, n_val, seed):
    """Picks `n_val` validation signers with a local RNG; returns them sorted."""
    if not 0 < n_val < len(personas):
        raise ValueError(f"n_val must be between 1 and {len(personas) - 1}, got {n_val}")
    return sorted(random.Random(seed).sample(list(personas), n_val))


def compute_metrics(dists, labels):
    """(AUC, EER, threshold) with the exact Exp 8 formula; threshold is in -distance units."""
    dists = np.asarray(dists)
    fpr, tpr, thresholds = roc_curve(labels, -dists)
    fnr = 1 - tpr
    idx = np.argmin(np.abs(fpr - fnr))
    return sk_auc(fpr, tpr), (fpr[idx] + fnr[idx]) / 2, thresholds[idx]


def threshold_to_similarity(threshold):
    """Converts a threshold in -distance units into the 1 - d/2 similarity scale."""
    return 1.0 - (-threshold) / 2.0


def is_skilled_pair(img1, img2, label):
    """Skilled-forgery negative: one of the two images is a 'falsa' file."""
    if label != 0:
        return False
    names = (os.path.basename(p.replace("\\", "/")).lower() for p in (img1, img2))
    return any(name.startswith("falsa") for name in names)


def _rate(numerator, denominator):
    return numerator / denominator if denominator else math.nan


def rates_at_threshold(sims, labels, skilled, threshold):
    """FRR / FAR at a similarity threshold. A pair is accepted when sim >= threshold.

    A rate whose denominator is empty is NaN (e.g. far_skilled with no skilled negatives).
    """
    if not len(sims) == len(labels) == len(skilled):
        raise ValueError("sims, labels and skilled must have the same length")
    sims = np.asarray(sims, dtype=float)
    labels = np.asarray(labels).astype(int)
    skilled = np.asarray(skilled, dtype=bool)
    accepted = sims >= threshold
    genuine = labels == 1
    negative = ~genuine
    skilled_neg = negative & skilled
    return {
        "frr": _rate(int((genuine & ~accepted).sum()), int(genuine.sum())),
        "far_all": _rate(int((negative & accepted).sum()), int(negative.sum())),
        "far_skilled": _rate(int((skilled_neg & accepted).sum()), int(skilled_neg.sum())),
        "n_genuine": int(genuine.sum()),
        "n_negative": int(negative.sum()),
        "n_skilled": int(skilled_neg.sum()),
    }
