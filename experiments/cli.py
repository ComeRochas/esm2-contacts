"""Common entrypoints for data preparation, checks, both studies and plotting."""

import argparse
import importlib.metadata
import json
import platform
from pathlib import Path

from data.assets import DEFAULT_CACHE, MODELS, fetch, sha256
from data.cath import CUTOFF, DEFAULT_SAMPLE, EVAL_SEP, TRAIN_SEP, load_sample


def parser_for(mode):
    p = argparse.ArgumentParser(description=__doc__)
    if mode is None:
        p.add_argument("command", choices=["prepare", "check", "run", "plot"])
        p.add_argument("--experiment", choices=["both", "global", "layers"], default="both")
    else:
        p.set_defaults(command="run", experiment=mode)
    p.add_argument(
        "--models",
        nargs="+",
        choices=MODELS,
        help="By default, 8M for check and all sizes otherwise",
    )
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--offline", action="store_true", help="Require local verified weights")
    p.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    p.add_argument("--out", type=Path, help="Default runs/<experiment>")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--threads", type=int, default=4, help="CPU threads for PyTorch")
    p.add_argument(
        "--C", type=float, default=0.15, help="scikit-learn inverse regularization strength"
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bootstrap", type=int, default=2000)
    return p


def manifest(root, sample, splits, args):
    from experiments.pipeline import save_csv, save_json

    packages = ["torch", "transformers", "safetensors", "numpy", "scikit-learn", "matplotlib"]
    config = {
        "mode": args.experiment,
        "sample_sha256": sha256(sample),
        "C": args.C,
        "seed": args.seed,
        "bootstrap": args.bootstrap,
        "threads": args.threads,
        "train_separation": TRAIN_SEP,
        "eval_separation": EVAL_SEP,
        "cutoff_angstrom": CUTOFF,
        "counts": {k: len(v) for k, v in splits.items()},
        "sources_sha256": sha256(Path(__file__).parents[1] / "data" / "sources.json"),
        "python": platform.python_version(),
        "versions": {key: importlib.metadata.version(key) for key in packages},
    }
    root.mkdir(exist_ok=True, parents=True)
    file = root / "config.json"
    if file.exists() and json.loads(file.read_text()) != config:
        raise ValueError(f"{root} contains another configuration. Choose a new --out directory.")
    save_json(file, config)
    save_csv(
        root / "chains.csv",
        [
            dict(
                split=s,
                chain=p.name,
                length=p.length,
                known_ca=int(p.valid.sum()),
                cath=",".join(p.topologies),
            )
            for s, chains in splits.items()
            for p in chains
        ],
    )


def main(mode=None):
    parser = parser_for(mode)
    args = parser.parse_args()
    root = args.out or Path("runs") / args.experiment
    if args.command == "plot":
        from evaluation.report import report

        report(root)
        return
    if not (args.threads > 0 and args.C > 0 and args.bootstrap > 0):
        parser.error("--threads, --C, --bootstrap must be positive.")
    names = args.models or (["8M"] if args.command == "check" else MODELS)
    if args.command == "prepare":
        for name in names:
            print("Verified", fetch(name, args.cache, args.offline), flush=True)
        return
    import torch
    from threadpoolctl import threadpool_limits

    from experiments.pipeline import run_model
    from models.esm2 import FrozenESM, choose_device

    device = choose_device(args.device)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    splits = load_sample(args.sample)
    if args.command == "check":
        chain = min(splits["train"], key=lambda p: p.length)
        for name in names:
            model = FrozenESM(fetch(name, args.cache, args.offline), device)
            err = model.check_reference(chain.seq)
            print(
                f"P0 passed: {name}, {model.layers} x {model.heads}, {chain.name}, max |delta|={err:.3g}"
            )
            del model
        return
    manifest(root, args.sample, splits, args)
    with threadpool_limits(limits=1, user_api="blas"):
        for name in names:
            folder = root / name
            if (folder / "complete.json").exists():
                print(f"Reusing completed {name} in {folder}", flush=True)
                continue
            run_model(
                name,
                splits,
                folder,
                mode=args.experiment,
                C=args.C,
                seed=args.seed,
                device=device,
                cache=args.cache,
                offline=args.offline,
            )
    from evaluation.report import report

    report(root)
