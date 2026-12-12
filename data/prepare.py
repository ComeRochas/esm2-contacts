"""Reproduce the included sample or create a new split-preserving sample."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from data.assets import DEFAULT_CACHE, SOURCES, fetch
from data.cath import ALPHABET, EVAL_SEP, SPLITS, Chain, load_sample


def priority(seed, split, name):
    return hashlib.sha256(f"{seed}/{split}/{name}".encode()).digest()


def sample_cath(folder, sizes, seed, min_len, max_len):
    """Prioritize evaluation splits so increasing n_train preserves val and test."""
    chosen = {}
    seen_seq, seen_pdb = set(), set()
    for split in reversed(SPLITS):
        candidates = []
        with (folder / f"{split}.jsonl").open(encoding="utf-8") as source:
            for line in source:
                record = json.loads(line)
                seq = record["seq"]
                if not min_len <= len(seq) <= max_len or not set(seq) <= ALPHABET:
                    continue
                chain = Chain.from_record(record)
                if chain.ca.shape == (len(seq), 3) and chain.valid.mean() >= 0.90:
                    candidates.append(chain)
        selected = []
        candidates.sort(key=lambda c: priority(seed, split, c.name))
        for chain in candidates:
            if chain.seq in seen_seq or chain.pdb in seen_pdb:
                continue
            if len(chain.pairs(EVAL_SEP)[2]) < chain.length:
                continue
            selected.append(chain.record())
            seen_seq.add(chain.seq)
            seen_pdb.add(chain.pdb)
            if len(selected) == sizes[split]:
                break
        if len(selected) != sizes[split]:
            raise ValueError(f"Only {len(selected)} eligible chains for {split}.")
        chosen[split] = selected
        print(f"{split}: {len(selected)} chains")
    return {
        "source": SOURCES["CATH"]["repo"],
        "revision": SOURCES["CATH"]["revision"],
        "seed": seed,
        "min_len": min_len,
        "max_len": max_len,
        "min_coverage": 0.9,
        "chains": chosen,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New .json.gz file")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-len", type=int, default=80)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--train", type=int, default=20)
    parser.add_argument("--val", type=int, default=20)
    parser.add_argument("--test", type=int, default=100)
    args = parser.parse_args()
    sizes = dict(zip(SPLITS, (args.train, args.val, args.test)))
    if min(sizes.values()) < 1 or not 32 <= args.min_len <= args.max_len <= 1022:
        parser.error("Use positive split sizes and 32 <= min_len <= max_len <= 1022.")
    folder = fetch("CATH", args.cache, args.offline)
    obj = sample_cath(folder, sizes, args.seed, args.min_len, args.max_len)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    data = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    with (
        args.out.open("wb") as file,
        gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0) as out,
    ):
        out.write(data)
    load_sample(args.out)
    print("Saved", args.out)


if __name__ == "__main__":
    main()
