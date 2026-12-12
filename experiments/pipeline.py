"""One forward per chain for both studies. Only training features stay in memory."""

import csv
import json
import sys
import time

import numpy as np
import torch

from data.assets import SOURCES, fetch
from data.cath import EVAL_SEP, TRAIN_SEP
from evaluation.metrics import precision_at_l
from experiments.experiment_1 import run as global_probe
from experiments.experiment_2 import run as layer_probes
from models.esm2 import FrozenESM


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def peak_rss_gib():
    try:
        import resource
    except ImportError:
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (2**30 if sys.platform == "darwin" else 2**20)


def training_matrix(model, chains):
    pairs = [p.pairs(TRAIN_SEP) for p in chains]
    y = np.concatenate([t[2] for t in pairs])
    x = np.empty((len(y), model.dim), dtype=np.float32)
    pos = 0
    for p, (i, j, _) in zip(chains, pairs):
        x[pos : pos + len(i)] = model.features(p.seq, i, j)
        pos += len(i)
    return x, y


def evaluate(model, chains, full, local, model_name, split):
    rows = []
    for idx, chain in enumerate(chains, 1):
        i, j, y = chain.pairs(EVAL_SEP)
        x = model.features(chain.seq, i, j)
        meta = dict(
            model=model_name,
            split=split,
            chain=chain.name,
            length=chain.length,
            eligible=len(y),
            contacts=int(y.sum()),
        )
        rows.append(dict(**meta, probe="random", layer=0, p_at_l=float(y.mean())))
        if full is not None:
            v = precision_at_l(y, global_probe.score(full, x), chain.length)
            rows.append(dict(**meta, probe="all", layer=0, p_at_l=v))
        if local:
            for layer, scores in enumerate(layer_probes.score(local, x).T, 1):
                v = precision_at_l(y, scores, chain.length)
                rows.append(dict(**meta, probe="layer", layer=layer, p_at_l=v))
        del x
        if idx % 20 == 0 or idx == len(chains):
            print(f"  {split} {idx}/{len(chains)}", flush=True)
    return rows


def save_probes(out, full, local):
    weights = {}
    summary = []
    for label, probe in ([("all", full)] if full is not None else []) + [
        (f"layer_{i}", p) for i, p in enumerate(local, 1)
    ]:
        weights[label + "_w"] = probe.weights
        weights[label + "_b"] = probe.intercept
        summary.append(
            {
                "probe": label,
                "features": len(probe.weights),
                "active": np.count_nonzero(probe.weights),
                "iterations": probe.n_iter,
            }
        )
    np.savez_compressed(out / "probes.npz", **weights)
    save_csv(out / "probe_stats.csv", summary)


def run_model(name, splits, out, *, mode, C, seed, device, cache, offline):
    out.mkdir(parents=True, exist_ok=True)
    timings = {}
    start = last = time.perf_counter()

    def checkpoint(stage):
        nonlocal last
        if device.type == "cuda":
            torch.cuda.synchronize()
        now = time.perf_counter()
        timings[stage] = round(now - last, 3)
        last = now
        print(f"  {stage}: {timings[stage]:.2f}s", flush=True)

    print(f"\n{name} on {device}", flush=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    folder = fetch(name, cache, offline)
    checkpoint("fetch_verify")
    model = FrozenESM(folder, device)
    if model.heads != 20:
        raise ValueError("The fixed-size comparison requires 20 heads per layer.")
    # P0 uses only a training protein and the original readout, never test labels.
    ref = min(splits["train"], key=lambda p: p.length)
    error = model.check_reference(ref.seq)
    checkpoint("load_and_check")
    x, y = training_matrix(model, splits["train"])
    print(f"  {len(y):,} training pairs, {y.sum():,} contacts, {x.nbytes / 1e6:.1f} MB", flush=True)
    checkpoint("train_features")
    full = None
    local = []
    if mode in ("both", "global"):
        full = global_probe.train(x, y, C=C, seed=seed)
        checkpoint("fit_global")
    if mode in ("both", "layers"):
        local = layer_probes.train(x, y, heads=model.heads, C=C, seed=seed)
        checkpoint("fit_layers")
    del x
    save_probes(out, full, local)
    val = evaluate(model, splits["validation"], full, local, name, "validation")
    save_csv(out / "validation.csv", val)
    selection = None
    if local:
        validation = {
            k: [r["p_at_l"] for r in val if r["layer"] == k] for k in range(1, len(local) + 1)
        }
        selection = layer_probes.select_layer(validation)
        save_json(out / "selection.json", selection)
        print(f"  validation-selected layer {selection['selected']}/{model.layers}", flush=True)
    checkpoint("validation")
    # Selection is sealed here. Scores for every layer on test are descriptive.
    test = evaluate(model, splits["test"], full, local, name, "test")
    save_csv(out / "test.csv", test)
    checkpoint("test")
    result = {
        "model": name,
        "source": SOURCES[name]["repo"],
        "revision": SOURCES[name]["revision"],
        "layers": model.layers,
        "heads": model.heads,
        "reference_chain": ref.name,
        "reference_max_abs_error": error,
        "n_pairs": int(len(y)),
        "n_positive": int(y.sum()),
        "selected_layer": selection["selected"] if local else None,
        "device": str(device),
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "gpu_peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30
        if device.type == "cuda"
        else None,
        "process_peak_rss_gib": peak_rss_gib(),
        "seconds": timings,
        "total_seconds": round(time.perf_counter() - start, 3),
    }
    # Written last so interrupted models are never marked complete.
    save_json(out / "complete.json", result)
    print(f"  {name} complete in {result['total_seconds']:.1f}s", flush=True)
