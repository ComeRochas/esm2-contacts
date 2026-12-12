"""Tests without network access or pretrained weights."""

from itertools import combinations

import numpy as np
import pytest
import torch

from data.cath import EVAL_SEP, TRAIN_SEP, Chain, load_sample
from evaluation.metrics import cluster_weights, interval, precision_at_l
from experiments.experiment_1 import run as exp1
from experiments.experiment_2 import run as exp2
from models.esm2 import correct_attention


def test_apc_on_known_matrix():
    attention = torch.tensor([[[1.0, 2.0], [3.0, 5.0]]], dtype=torch.float64)
    s = np.array([[2, 5], [5, 10]])
    expected = s - np.outer([7, 15], [7, 15]) / 22
    out = correct_attention(attention)
    np.testing.assert_allclose(out[0], expected)
    torch.testing.assert_close(out, out.transpose(-1, -2))
    torch.testing.assert_close(out.sum(-1), torch.zeros((1, 2), dtype=out.dtype))
    assert torch.isfinite(correct_attention(torch.zeros_like(attention))).all()


def test_pair_mask_and_cutoff():
    # Missing residues stay in the sequence. Exactly 8 A is excluded.
    ca = np.full((26, 3), np.nan)
    ca[0] = [0, 0, 0]
    ca[24] = [7.9, 0, 0]
    ca[25] = [8, 0, 0]
    chain = Chain("toy.A", "A" * 26, ca)
    i, j, y = chain.pairs(24)
    assert list(zip(i, j, y)) == [(0, 24, True), (0, 25, False)]


def test_precision_exact_and_tied():
    y = np.array([1, 0, 1, 1, 0], dtype=bool)
    assert precision_at_l(y, [5, 3, 4, 0, 1], 2) == 1
    assert precision_at_l(y, [5, 3, 3, 0, 1], 2) == 0.75
    assert precision_at_l(y, [0] * 5, 2) == pytest.approx(0.6)
    with pytest.raises(ValueError):
        precision_at_l(y, [0] * 5, 6)


def test_paired_and_group_bootstrap():
    zeros = np.zeros(4)
    draws = np.random.default_rng(42).integers(4, size=(40, 4))
    assert interval(zeros, draws) == dict(mean=0.0, lo=0.0, hi=0.0)
    weights, n = cluster_weights([["a"], ["b"], ["a", "b"], ["d"]], 50, 42)
    assert n == 2
    np.testing.assert_allclose(weights.sum(1), 1)
    np.testing.assert_array_equal(weights[:, 0], weights[:, 1])
    np.testing.assert_array_equal(weights[:, 0], weights[:, 2])


def test_candidate_grid_and_selection():
    for depth in (6, 12, 30, 33):
        grid = exp2.candidate_layers(depth)
        assert len(set(grid)) == 6 and grid[-1] == depth
    # The largest score from a non-candidate layer cannot affect this selection.
    values = {k: [0.1, 0.2] for k in range(1, 13)}
    values[3] = [1, 1]
    values[4] = [0.3, 0.5]
    assert exp2.select_layer(values)["selected"] == 4


def test_separate_probes_and_logits():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(500, 40)).astype("float32")
    y = x[:, 0] > 0
    full = exp1.train(x, y, C=0.15, seed=8)
    heads = exp2.train(x, y, C=0.15, seed=8, heads=20)
    assert exp1.score(full, x).shape == (500,)
    assert full.weights.shape == (40,)
    assert len(heads) == 2 and heads[0].weights.shape == (20,)
    np.testing.assert_allclose(exp2.score(heads, x)[:, 1], heads[1].logits(x[:, 20:]), atol=1e-5)
    assert ((exp2.score(heads, x)[:, 0] > 0) == y).mean() > 0.95


def test_included_sample():
    splits = load_sample()
    assert [len(chains) for chains in splits.values()] == [20, 20, 100]
    sets = []
    for chains in splits.values():
        sets.append(set(t for chain in chains for t in chain.topologies))
        for chain in chains:
            assert 80 <= chain.length <= 256 and chain.valid.mean() >= 0.9
            assert len(chain.pairs(EVAL_SEP)[2]) >= chain.length
    assert all(not a & b for a, b in combinations(sets, 2))
    pairs = [p.pairs(TRAIN_SEP)[2] for p in splits["train"]]
    assert sum(map(len, pairs)) == 297944 and np.concatenate(pairs).sum() == 5661


@pytest.mark.parametrize("module", ["experiments.experiment_1.run", "experiments.experiment_2.run"])
def test_standalone_entrypoints(module):
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", module, "--help"], capture_output=True, check=True, text=True
    )
    assert "--models" in result.stdout and "--device" in result.stdout
