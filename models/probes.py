"""Small supervised L1 readouts. ESM-2 is outside this optimization."""

import warnings
from dataclasses import dataclass

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression


@dataclass
class Probe:
    weights: np.ndarray
    intercept: float
    n_iter: int

    def logits(self, x):
        # sigmoid is monotone. Ranking logits avoids saturation of probabilities.
        return x @ self.weights + self.intercept


def fit_probe(x, y, C=0.15, seed=42):
    """Minimize ||w||_1 + C * sum(binary cross entropy). liblinear also penalizes bias."""
    if len(np.unique(y)) != 2:
        raise ValueError("Training needs both positive and negative contact pairs.")
    # sklearn >= 1.8 deprecates the 'penalty' parameter.
    major, minor = map(int, sklearn_version.split(".")[:2])
    opts = {"l1_ratio": 1.0} if (major, minor) >= (1, 8) else {"penalty": "l1"}
    model = LogisticRegression(
        solver="liblinear", C=C, random_state=seed, max_iter=500, tol=1e-5, **opts
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(x, y)
    return Probe(
        model.coef_[0].astype(np.float32), float(model.intercept_[0]), int(model.n_iter_[0])
    )
