"""Fetch only the files needed for inference, using immutable Hub revisions."""

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import requests

SOURCES = json.loads(Path(__file__).with_name("sources.json").read_text())
MODELS = tuple(name for name in SOURCES if name != "CATH")
DEFAULT_CACHE = Path(os.environ.get("ESM2_CACHE", ".cache/esm2")).expanduser()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url, path, expected):
    # A failed transfer must never replace a good cache entry.
    for attempt in range(3):
        temp = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
                temp = Path(out.name)
                with requests.get(url, stream=True, timeout=(20, 180)) as response:
                    response.raise_for_status()
                    for block in response.iter_content(2 << 20):
                        out.write(block)
            if sha256(temp) != expected:
                raise IOError(f"SHA256 mismatch for {path.name}")
            os.replace(temp, path)
            return
        except (requests.RequestException, OSError) as exc:
            if attempt == 2:
                raise RuntimeError(
                    f"Could not download {url}. Check network and free space."
                ) from exc
            time.sleep(2**attempt)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)


def fetch(key, cache=DEFAULT_CACHE, offline=False):
    """Return a local folder, checking file hashes even on an offline node."""
    source = SOURCES[key]
    folder = Path(cache) / source["repo"].split("/")[-1]
    folder.mkdir(exist_ok=True, parents=True)
    for name, spec in source["files"].items():
        path = folder / Path(name).name
        if (
            path.is_file()
            and path.stat().st_size == spec["bytes"]
            and sha256(path) == spec["sha256"]
        ):
            continue
        if offline:
            raise FileNotFoundError(f"Missing or corrupt file {path}. Run prepare online first.")
        url = f"https://huggingface.co/{source['repo']}/resolve/{source['revision']}/{name}"
        size = spec["bytes"]
        label = f"{size:,} bytes" if size < 1000 else f"{size / 1e6:.1f} MB"
        print(f"Downloading {key} / {name} ({label})", flush=True)
        _download(url, path, spec["sha256"])
    return folder
