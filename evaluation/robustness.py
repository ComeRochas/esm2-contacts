"""Compare the original and additional test chains with all probe weights fixed."""

import argparse
import json
from pathlib import Path

import numpy as np

from data.assets import MODELS, sha256
from evaluation.metrics import cluster_weights, interval
from evaluation.report import read_scores, records, write_table


def summarize(reference, extra, out, seed=42, draws=2000):
    chains = [row for row in records(reference / "chains.csv") if row["split"] == "test"]
    new = records(extra / "chains.csv")
    ids = [row["chain"] for row in chains + new]
    if len(set(ids)) != len(ids):
        raise ValueError("Both test samples must contain distinct chains")
    manifest = json.loads((extra / "extension.json").read_text())
    if manifest["n_extra"] != len(new):
        raise ValueError("Incomplete extension")
    summaries, profiles, groups = [], [], []
    original = len(chains)
    subsets = {
        "original": slice(None, original),
        "extra": slice(original, None),
        "total": slice(None),
    }
    for name in MODELS:
        folder = reference / name
        if manifest["probe_sha256"][name] != sha256(folder / "probes.npz"):
            raise ValueError(f"{name} probes do not match")
        info = json.loads((folder / "complete.json").read_text())
        selected = info["selected_layer"]
        a = read_scores(folder / "test.csv", ids[:original])
        b = read_scores(extra / (name + ".csv"), ids[original:])
        if a.keys() != b.keys():
            raise ValueError("Incompatible probes")
        values = {k: np.concatenate([a[k], b[k]]) for k in a}
        delta = values["all"] - values[selected]
        for label, ix in subsets.items():
            rows = (chains + new)[ix]
            n = len(rows)
            topology = [r["cath"].split(",") for r in rows]
            weights, n_groups = cluster_weights(topology, draws, seed)
            indices = np.random.default_rng(seed).integers(n, size=(draws, n))
            lo, hi = np.quantile(weights @ delta[ix], [0.025, 0.975])
            stats = interval(delta[ix], indices)
            summaries.append(
                dict(
                    model=name,
                    subset=label,
                    n=n,
                    selected_layer=selected,
                    random=values["random"][ix].mean(),
                    global_mean=values["all"][ix].mean(),
                    single_mean=values[selected][ix].mean(),
                    gain=stats["mean"],
                    lo=stats["lo"],
                    hi=stats["hi"],
                    n_groups=n_groups,
                    topology_lo=lo,
                    topology_hi=hi,
                )
            )
            for layer in range(1, info["layers"] + 1):
                profiles.append(
                    dict(
                        model=name,
                        subset=label,
                        layer=layer,
                        **interval(values[layer][ix], indices),
                    )
                )
        # Descriptive groups on the original 100 chains, defined without using scores.
        tags = np.array([c["cath"] for c in chains])
        common = ("3.40.30", "3.10.450")
        for tag in (*common, "others"):
            mask = tags == tag if tag in common else ~np.isin(tags, common)
            if mask.any():
                groups.append(
                    dict(
                        model=name,
                        group=tag,
                        n=int(mask.sum()),
                        global_mean=a["all"][mask].mean(),
                        single_mean=a[selected][mask].mean(),
                        gain=delta[:original][mask].mean(),
                    )
                )
    out.mkdir(exist_ok=True, parents=True)
    write_table(out / "summary.csv", summaries)
    write_table(out / "profiles.csv", profiles)
    write_table(out / "groups.csv", groups)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("reference"))
    parser.add_argument("--extra", type=Path, default=Path("reference/extension"))
    parser.add_argument("--out", type=Path, default=Path("runs/robustness"))
    args = parser.parse_args()
    for r in summarize(args.reference, args.extra, args.out):
        print(
            f"{r['model']:>4} {r['subset']:<9} {r['n']:3} chains | "
            f"global {r['global_mean']:.2%} | single {r['single_mean']:.2%} | "
            f"gain {100 * r['gain']:+.2f} pp"
        )


if __name__ == "__main__":
    main()
