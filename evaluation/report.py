"""Recompute both figures and all confidence intervals from the per-chain CSVs."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from data.assets import MODELS
from evaluation.metrics import cluster_weights, interval


def records(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_table(path, rows):
    cols = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


def read_scores(path, order):
    """Align chains explicitly before paired inference. Do not rely on row order."""
    scores = defaultdict(dict)
    for row in records(path):
        key = int(row["layer"]) if row["probe"] == "layer" else row["probe"]
        if row["chain"] in scores[key]:
            raise ValueError(f"Duplicated chain in {path} for {key}")
        scores[key][row["chain"]] = float(row["p_at_l"])
    if any(set(values) != set(order) for values in scores.values()):
        raise ValueError(f"Missing or mismatched chain identifiers in {path}")
    return {k: np.array([v[chain] for chain in order]) for k, v in scores.items()}


def report(root):
    root = Path(root)
    config = json.loads((root / "config.json").read_text())
    names = [k for k in MODELS if (root / k / "complete.json").is_file()]
    if not names:
        raise ValueError("No complete model yet.")
    chains = records(root / "chains.csv")
    order = {s: [c["chain"] for c in chains if c["split"] == s] for s in ("validation", "test")}
    n = len(order["test"])
    draws = np.random.default_rng(config["seed"]).integers(n, size=(config["bootstrap"], n))
    topologies = [c["cath"].split(",") if c["cath"] else [] for c in chains if c["split"] == "test"]
    weights, n_groups = cluster_weights(topologies, config["bootstrap"], config["seed"])
    scaling, profile, diffs, timings = [], [], [], []
    previous = {}

    def contrast(label, a, b):
        group_lo, group_hi = np.quantile(weights @ (a - b), [0.025, 0.975])
        diffs.append(
            dict(
                contrast=label,
                **interval(a - b, draws),
                n_groups=n_groups,
                topology_lo=group_lo,
                topology_hi=group_hi,
            )
        )

    for name in names:
        folder = root / name
        info = json.loads((folder / "complete.json").read_text())
        depth = info["layers"]
        timings.append(
            {
                "model": name,
                **info["seconds"],
                **{
                    k: info[k]
                    for k in (
                        "total_seconds",
                        "device",
                        "gpu",
                        "gpu_peak_allocated_gib",
                        "process_peak_rss_gib",
                        "reference_max_abs_error",
                    )
                },
            }
        )
        val = read_scores(folder / "validation.csv", order["validation"])
        selected = info["selected_layer"]
        if selected is not None:
            # Secondary comparison: allow all depths. This gives deeper models more candidates.
            best = max(range(1, depth + 1), key=lambda k: val[k].mean())
        test = read_scores(folder / "test.csv", order["test"])
        curves = {"random": test["random"]}
        if "all" in test:
            curves["all"] = test["all"]
        if selected is not None:
            curves.update(selected=test[selected], best_val=test[best], last=test[depth])
            for layer in range(1, depth + 1):
                profile.append(
                    dict(
                        model=name,
                        layer=layer,
                        depth=depth,
                        relative=layer / depth,
                        selected=int(layer == selected),
                        best_val=int(layer == best),
                        val_mean=val[layer].mean(),
                        **interval(test[layer], draws),
                    )
                )
        for key, values in curves.items():
            layer = {"selected": selected, "last": depth}.get(key, 0)
            if key == "best_val":
                layer = best
            val_scores = val[layer or key]
            scaling.append(
                dict(
                    model=name,
                    millions=int(name[:-1]),
                    probe=key,
                    layer=layer,
                    n_test=n,
                    val_mean=float(val_scores.mean()),
                    **interval(values, draws),
                )
            )
            if key in previous and key != "random":
                prev_name, prev_scores = previous[key]
                contrast(f"{key}: {name} - {prev_name}", values, prev_scores)
            previous[key] = (name, values)
        if "all" in curves:
            for key in ("random", "selected", "best_val", "last"):
                if key in curves:
                    contrast(f"{name}: all - {key}", curves["all"], curves[key])
        if selected is not None:
            contrast(f"{name}: best_val - last", curves["best_val"], curves["last"])
    write_table(root / "scaling.csv", scaling)
    write_table(root / "timings.csv", timings)
    if diffs:
        write_table(root / "paired_differences.csv", diffs)
    if profile:
        write_table(root / "layers.csv", profile)
    for row in scaling:
        if row["probe"] in ("all", "selected", "best_val"):
            print(
                f"{row['model']:>4}  {row['probe']:>8}  {row['mean']:6.2%} "
                f"[{row['lo']:.2%}, {row['hi']:.2%}]"
            )
    if any(row["probe"] == "all" for row in scaling):
        from experiments.experiment_1.plot import plot_scaling

        plot_scaling(scaling, root)
    if profile:
        from experiments.experiment_2.plot import plot_layers

        plot_layers(profile, scaling, root)
    print("Saved tables and figures in", root)
