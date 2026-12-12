"""Evaluate the frozen reference probes on extra CATH test chains only."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from data.assets import DEFAULT_CACHE, MODELS, fetch, sha256
from data.cath import DEFAULT_SAMPLE, load_sample
from experiments.pipeline import evaluate, save_csv, save_json
from models.esm2 import FrozenESM, choose_device
from models.probes import Probe


def additional_chains(path):
    base = load_sample()
    expanded = load_sample(path)
    for split, chains in base.items():
        new = expanded[split]
        if split != "test" and len(chains) != len(new):
            raise ValueError(f"{split} size changed")
        if [c.record() for c in new[: len(chains)]] != [c.record() for c in chains]:
            raise ValueError(f"Expected original {split} records in the same order")
    extra = expanded["test"][len(base["test"]) :]
    if not extra:
        raise ValueError("No additional chains")
    used = {t for s in ("train", "validation") for p in base[s] for t in p.topologies}
    if used.intersection(t for p in extra for t in p.topologies):
        raise ValueError("The added chains share training or validation topologies")
    return extra


def load_probes(folder, depth):
    with np.load(folder / "probes.npz", allow_pickle=False) as weights:

        def read(tag):
            return Probe(weights[tag + "_w"], float(weights[tag + "_b"]), 0)

        return read("all"), [read(f"layer_{i}") for i in range(1, depth + 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, default=Path("runs/extension.json.gz"))
    parser.add_argument("--reference", type=Path, default=Path("reference"))
    parser.add_argument("--out", type=Path, default=Path("runs/extension"))
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    base = json.loads((args.reference / "config.json").read_text())
    if base["sample_sha256"] != sha256(DEFAULT_SAMPLE) or base["mode"] != "both":
        raise ValueError("Expected the combined run on the original sample")
    extra = additional_chains(args.sample)
    device = choose_device(args.device)
    torch.set_num_threads(args.threads)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    args.out.mkdir(parents=True, exist_ok=True)
    save_csv(
        args.out / "chains.csv",
        [dict(chain=p.name, length=p.length, cath=",".join(p.topologies)) for p in extra],
    )
    sources = {}
    with threadpool_limits(limits=1, user_api="blas"):
        for name in MODELS:
            print(f"{name} on {len(extra)} additional test chains", flush=True)
            folder = args.reference / name
            sources[name] = sha256(folder / "probes.npz")
            model = FrozenESM(fetch(name, args.cache, args.offline), device)
            full, local = load_probes(folder, model.layers)
            rows = evaluate(model, extra, full, local, name, "test")
            save_csv(args.out / (name + ".csv"), rows)
            del model
    save_json(
        args.out / "extension.json",
        dict(
            sample_sha256=sha256(args.sample),
            n_extra=len(extra),
            probe_sha256=sources,
            device=str(device),
        ),
    )


if __name__ == "__main__":
    main()
