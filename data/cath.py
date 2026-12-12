"""Split-preserving CATH chains and pair labels. No coordinate enters the encoder."""

import gzip
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_SAMPLE = Path(__file__).with_name("cath_140.json.gz")
SPLITS = ("train", "validation", "test")
ALPHABET = frozenset("ACDEFGHIKLMNPQRSTVWY")
TRAIN_SEP = 6
EVAL_SEP = 24
CUTOFF = 8.0


@dataclass
class Chain:
    name: str
    seq: str
    ca: np.ndarray
    topologies: tuple[str, ...] = ()

    @property
    def length(self):
        return len(self.seq)

    @property
    def valid(self):
        return np.isfinite(self.ca).all(axis=1)

    @property
    def pdb(self):
        return self.name.split(".")[0].lower()

    @classmethod
    def from_record(cls, record):
        return cls(
            record["name"],
            record["seq"],
            np.asarray(record["CA"], dtype=np.float64),
            tuple(record.get("CATH", ())),
        )

    def record(self):
        return {
            "name": self.name,
            "seq": self.seq,
            "CATH": list(self.topologies),
            "CA": [xyz.tolist() if ok else [None] * 3 for xyz, ok in zip(self.ca, self.valid)],
        }

    def pairs(self, min_sep):
        """Valid, unique pairs in the ORIGINAL sequence coordinate system."""
        i, j = np.triu_indices(self.length, k=min_sep)
        known = self.valid
        take = known[i] & known[j]
        i, j = i[take], j[take]
        delta = self.ca[i] - self.ca[j]
        y = np.sum(delta**2, axis=1) < CUTOFF**2
        return i, j, y


def load_sample(path=DEFAULT_SAMPLE):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        payload = json.load(f)
    result = {}
    seen_pdb, seen_seq = set(), set()
    for split in SPLITS:
        result[split] = [Chain.from_record(r) for r in payload["chains"][split]]
        if not result[split]:
            raise ValueError(f"Empty {split} split.")
        for p in result[split]:
            if p.seq in seen_seq or p.pdb in seen_pdb:
                raise ValueError(f"Repeated sequence or PDB entry: {p.name}")
            seen_pdb.add(p.pdb)
            seen_seq.add(p.seq)
            if (
                not set(p.seq) <= ALPHABET
                or p.ca.shape != (p.length, 3)
                or not 1 <= p.length <= 1022
                or len(p.pairs(EVAL_SEP)[2]) < p.length
            ):
                raise ValueError(
                    f"Invalid sequence, coordinates or too few eligible pairs: {p.name}"
                )
    return result
