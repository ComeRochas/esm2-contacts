"""Check the frozen-probe replication from the stored per-chain results."""

from pathlib import Path

import numpy as np
import pytest

from data.assets import MODELS
from evaluation.report import records
from evaluation.robustness import summarize
from experiments.experiment_2.extend_test import load_probes


def test_replicated_means(tmp_path):
    ref = Path(__file__).parents[1] / "reference"
    rows = summarize(ref, ref / "extension", tmp_path)
    for name in MODELS:
        by_subset = {row["subset"]: row for row in rows if row["model"] == name}
        a, b, total = [by_subset[s] for s in ["original", "extra", "total"]]
        assert [x["n"] for x in [a, b, total]] == [100, 200, 300]
        for key in ["global_mean", "single_mean", "gain"]:
            assert total[key] == pytest.approx((a[key] + 2 * b[key]) / 3)
    for file in ("groups.csv", "profiles.csv", "summary.csv"):
        saved = records(ref / "extension" / file)
        remade = records(tmp_path / file)
        assert len(saved) == len(remade)
        for old, new in zip(saved, remade):
            for k, v in old.items():
                if k in {"model", "subset", "group"}:
                    assert v == new[k]
                else:
                    assert float(new[k]) == pytest.approx(float(v), abs=1e-10)


def test_load_reference_probe_weights():
    root = Path(__file__).parents[1] / "reference" / "650M"
    full, local = load_probes(root, 33)
    assert len(local) == 33 and full.weights.shape == (660,)
    with np.load(root / "probes.npz") as fitted:
        np.testing.assert_array_equal(local[-1].weights, fitted["layer_33_w"])
