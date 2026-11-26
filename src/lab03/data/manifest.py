"""Dataset provenance; stream updates never open held-out test labels."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess

import pandas as pd

from lab03 import contracts

MANIFESTS_DIR = contracts.ROOT / "manifests"
UPSTREAM_COMMIT = "223137a"


def file_metadata(path: Path, rows: int) -> dict:
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"sha256": digest, "rows": rows}


def _lab_commit() -> str:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=contracts.ROOT,
                                check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return commit or "unknown"


def _label_counts(frame: pd.DataFrame) -> dict[str, int]:
    return {str(label): int(count) for label, count in sorted(frame.label.value_counts().items())}


def _dimensions(n_train: int, batch_size: int) -> dict:
    n_init = math.floor(0.2 * n_train)
    n_batches, dropped = divmod(n_train - n_init, batch_size)
    return {"init": n_init, "batch_size": batch_size, "n_batches": n_batches,
            "dropped": dropped, "seeds": []}


def for_build(raw_dir: Path, frames: dict[str, pd.DataFrame]) -> dict:
    """Start fresh ViReCAX provenance; dimensions are configured, seeds are not generated yet."""
    files = {f"raw/{split}.csv": file_metadata(raw_dir / f"{split}.csv", len(frame))
             for split, frame in frames.items()}
    if (raw_dir / "labels.json").exists():
        files["raw/labels.json"] = file_metadata(raw_dir / "labels.json", 3)
    return {"dataset": "virecax", "upstream_commit": UPSTREAM_COMMIT,
            "lab_commit": _lab_commit(), "files": files,
            "label_counts": {split: _label_counts(frame) for split, frame in frames.items()},
            "stream": _dimensions(len(frames["train"]), 128)}


def for_emscad_build(
    raw_path: Path,
    raw_rows: int,
    dedup_dropped: int,
    frames: dict[str, pd.DataFrame],
    *,
    source_url: str,
    license_name: str,
    dedup_details: dict[str, int] | None = None,
) -> dict:
    """Start fresh EMSCAD provenance with source, license, and dedup counts."""
    files = {f"raw/{raw_path.name}": file_metadata(raw_path, raw_rows)}
    result = {
        "dataset": "emscad",
        "upstream_commit": None,
        "lab_commit": _lab_commit(),
        "source_url": source_url,
        "license": license_name,
        "dedup_dropped": int(dedup_dropped),
        "files": files,
        "label_counts": {split: _label_counts(frame) for split, frame in frames.items()},
        "stream": _dimensions(len(frames["train"]), 128),
    }
    if dedup_details is not None:
        result["dedup_details"] = dedup_details
    return result


def for_stream(train: pd.DataFrame, streams: list[contracts.Stream], batch_size: int,
               *, dataset: str = "virecax") -> dict:
    """Preserve build metadata; accumulate seeds only for the same stream dimensions."""
    path = MANIFESTS_DIR / f"{dataset}.json"
    train_key = f"data/{dataset}/train.parquet"
    train_metadata = file_metadata(contracts.data_path(dataset, "train"), len(train))
    dimensions = _dimensions(len(train), batch_size)
    if path.exists():
        result = json.loads(path.read_text(encoding="utf-8"))
        if result["files"].get(train_key) != train_metadata:
            raise ValueError(f"Training data changed; rebuild {dataset} provenance before streaming")
        previous = result["stream"]
        if all(previous[key] == dimensions[key] for key in dimensions if key != "seeds"):
            dimensions["seeds"] = previous["seeds"]
        else:
            result["files"] = {key: value for key, value in result["files"].items()
                               if not key.startswith("streams/")}
    else:
        # A train-only export can generate streams without opening other splits.
        result = {"dataset": dataset,
                  "upstream_commit": UPSTREAM_COMMIT if dataset == "virecax" else None,
                  "files": {train_key: train_metadata}, "label_counts": {}}
    dimensions["seeds"] = sorted(set(dimensions["seeds"]) | {stream.seed for stream in streams})
    result.update(lab_commit=_lab_commit(), stream=dimensions)
    result["label_counts"]["train"] = _label_counts(train)
    return result


def write(manifest: dict) -> None:
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    dataset = manifest["dataset"]
    (MANIFESTS_DIR / f"{dataset}.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
