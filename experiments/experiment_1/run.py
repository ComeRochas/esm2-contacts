"""P1. Fit a single all-layer probe per checkpoint."""

from models.probes import fit_probe


def train(x, y, *, C, seed):
    return fit_probe(x, y, C=C, seed=seed)


def score(probe, x):
    return probe.logits(x)


if __name__ == "__main__":
    from experiments.cli import main

    main("global")
