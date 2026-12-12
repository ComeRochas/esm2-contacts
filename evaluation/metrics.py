"""Long-range precision and paired uncertainty at the protein level."""

import numpy as np


def precision_at_l(y, scores, length):
    """Expected precision for an unbiased tie-break at rank L, even for flat probes."""
    y = np.asarray(y, dtype=bool)
    scores = np.asarray(scores)
    if y.ndim != 1 or scores.shape != y.shape or not 1 <= length <= len(y):
        raise ValueError("Need at least L valid pairs with one score per pair.")
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite score")
    threshold = np.partition(scores, -length)[-length]
    better = scores > threshold
    tied = scores == threshold
    remaining = length - int(better.sum())
    true_positives = y[better].sum() + remaining * y[tied].mean()
    return float(true_positives / length)


def interval(values, indices):
    """Pass the same draw indices for every probe. For a contrast, pass paired deltas."""
    values = np.asarray(values, dtype=float)
    means = values[indices].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"mean": float(values.mean()), "lo": float(lo), "hi": float(hi)}


def cluster_weights(topologies, n_boot, seed):
    """Resample groups of chains sharing CATH topology, including transitive links."""
    # Labels in different groups must be disjoint, including for multi-domain chains.
    groups = []
    for i, labels in enumerate(topologies):
        group = {i}
        labels = set(labels)
        keep = []
        for g, tags in groups:
            if labels & tags:
                group.update(g)
                labels.update(tags)
            else:
                keep.append((g, tags))
        groups = keep + [(group, labels)]
    membership = np.zeros((len(groups), len(topologies)))
    for i, (group, _) in enumerate(groups):
        membership[i, list(group)] = 1
    counts = np.random.default_rng(seed).multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)), size=n_boot
    )
    # A sampled group brings all its chains. The number of chains per draw varies.
    weights = counts @ membership
    return weights / weights.sum(axis=1, keepdims=True), len(groups)
