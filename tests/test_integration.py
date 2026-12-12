"""Offline end-to-end trials with the true HF ESM architecture at toy scale."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from data.assets import DEFAULT_CACHE, SOURCES, fetch
from data.cath import load_sample
from evaluation.report import records, report
from experiments import pipeline
from models.esm2 import FrozenESM


@pytest.fixture(scope="module")
def tiny_esm(tmp_path_factory):
    from transformers import EsmConfig, EsmForMaskedLM

    folder = tmp_path_factory.mktemp("tiny")
    vocab = (
        ["<cls>", "<pad>", "<eos>", "<unk>"]
        + list("LAGVSERTIDPKQNFYMHWCXBUZO.-")
        + ["<null_1>", "<mask>"]
    )
    (folder / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    config = EsmConfig(
        vocab_size=len(vocab),
        num_hidden_layers=6,
        num_attention_heads=20,
        hidden_size=40,
        intermediate_size=80,
        pad_token_id=1,
        mask_token_id=32,
        position_embedding_type="rotary",
        token_dropout=True,
    )
    torch.manual_seed(0)
    torch.set_num_threads(2)
    EsmForMaskedLM(config).save_pretrained(folder, safe_serialization=True)
    return folder


def test_real_8m_if_cached():
    p = DEFAULT_CACHE / Path(SOURCES["8M"]["repo"]).name / "model.safetensors"
    if not p.exists():
        pytest.skip("Optional integration check. Run python run.py prepare --models 8M.")
    torch.set_num_threads(2)
    model = FrozenESM(fetch("8M", offline=True), "cpu")
    assert model.check_reference(load_sample()["train"][0].seq) < 2e-5
    assert not any(p.requires_grad for p in model.model.parameters())


@pytest.mark.parametrize("mode", ["global", "layers", "both"])
def test_complete_pipeline(monkeypatch, tmp_path, tiny_esm, mode):
    monkeypatch.setattr(pipeline, "fetch", lambda *a, **kw: tiny_esm)
    data = {s: sorted(chains, key=lambda p: p.length)[:3] for s, chains in load_sample().items()}
    (tmp_path / "config.json").write_text(json.dumps({"bootstrap": 50, "seed": 42}))
    pipeline.save_csv(
        tmp_path / "chains.csv",
        [
            dict(split=s, chain=p.name, cath=",".join(p.topologies))
            for s, v in data.items()
            for p in v
        ],
    )
    folder = tmp_path / "8M"
    pipeline.run_model(
        "8M",
        data,
        folder,
        mode=mode,
        C=0.15,
        seed=42,
        device=torch.device("cpu"),
        cache=tmp_path,
        offline=True,
    )
    report(tmp_path)
    assert (tmp_path / "figure1_scaling.png").exists() == (mode != "layers")
    assert (tmp_path / "figure2_layers.pdf").exists() == (mode != "global")
    assert (folder / "selection.json").exists() == (mode != "global")
    assert all(0 <= float(row["mean"]) <= 1 for row in records(tmp_path / "scaling.csv"))
    assert all(row["split"] == "test" for row in records(folder / "test.csv"))
    with np.load(folder / "probes.npz") as weights:
        if mode != "layers":
            assert weights["all_w"].shape == (120,)
        if mode != "global":
            assert weights["layer_1_w"].shape == (20,)
