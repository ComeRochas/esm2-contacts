"""P2/P3. Independent layer probes and depth-matched validation selection."""

import numpy as np

from models.probes import fit_probe


def train(x, y, *, heads, C, seed):
    return [
        fit_probe(x[:, start : start + heads], y, C=C, seed=seed)
        for start in range(0, x.shape[1], heads)
    ]


def score(probes, x):
    """Score only the heads of each layer with its corresponding weights."""
    weights = np.stack([p.weights for p in probes])
    bias = np.asarray([p.intercept for p in probes], dtype=np.float32)
    return np.einsum("nlh,lh->nl", x.reshape(len(x), *weights.shape), weights) + bias


def candidate_layers(n_layers):
    """One-based candidates nearest to 1/6, 2/6, ..., 1. Half-integers round up."""
    return sorted({max(1, (k * n_layers + 3) // 6) for k in range(1, 7)})


def select_layer(val_by_layer):
    """Choose from the same number of depths per model, ties favor shallower layers."""
    candidates = candidate_layers(len(val_by_layer))
    means = {k: float(np.mean(val_by_layer[k])) for k in candidates}
    if not np.isfinite(list(means.values())).all():
        raise ValueError("Missing validation scores")
    return {
        "candidates": candidates,
        "validation_means": means,
        "selected": max(means, key=means.get),
    }


if __name__ == "__main__":
    from experiments.cli import main

    main("layers")
