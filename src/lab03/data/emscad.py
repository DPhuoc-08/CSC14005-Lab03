"""Prepare EMSCAD as a secondary benchmark dataset (issue #4, L-I2 · Đạt).

Source: https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
Original dataset: University of the Aegean (Vidros et al., 2017).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from lab03 import contracts
from lab03.data import manifest
from lab03.data.virecax import preprocess_value

SOURCE_URL = "https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction"
LICENSE_NAME = "CC0: Public Domain"
SPLIT_SEED = 0
DEFAULT_TRAIN_SIZE = 8437
LABEL_NAMES = ("REAL", "FAKE")

FIELDS = (
    "title",
    "location",
    "department",
    "salary_range",
    "company_profile",
    "description",
    "requirements",
    "benefits",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function",
    "telecommuting",
    "has_company_logo",
    "has_questions",
)
CAPTIONS = tuple(field.replace("_", " ").lower() for field in FIELDS)


def _resolve_raw_path(raw_path: Path) -> Path:
    path = Path(raw_path)
    if path.is_dir():
        path = path / "fake_job_postings.csv"
    if not path.is_file():
        raise FileNotFoundError(f"EMSCAD CSV not found: {path}")
    return path


def _read_raw(path: Path) -> pd.DataFrame:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle), [])
    if not header or len(set(header)) != len(header):
        raise ValueError("emscad: missing or duplicated CSV headers")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if not isinstance(frame.index, pd.RangeIndex):
        raise ValueError("emscad: CSV rows contain more fields than the header")
    if frame.empty:
        raise ValueError("emscad: input CSV must not be empty")

    required = ("job_id", "fraudulent", *FIELDS)
    missing = [col for col in required if col not in frame.columns]
    if missing:
        raise ValueError(f"emscad: missing required column(s): {', '.join(missing)}")
    return frame


def _format_and_deduplicate(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    raw_ids = frame["job_id"].tolist()
    if any(not isinstance(v, str) or not v.strip() or v != v.strip() for v in raw_ids):
        raise ValueError("emscad: job_id values must be nonempty strings without surrounding whitespace")
    if len(set(raw_ids)) != len(raw_ids):
        raise ValueError("emscad: duplicated job_id values")
    ids = [f"emscad:{v}" for v in raw_ids]

    labels: list[int] = []
    for raw_label in frame["fraudulent"]:
        cleaned = raw_label.strip()
        if cleaned not in {"0", "1"}:
            raise ValueError(f"emscad: invalid fraudulent label {raw_label!r} (expected '0' or '1')")
        labels.append(int(cleaned))

    # Reuse ViReCAX preprocess_value; pre-masked tokens (#URL_...#, #EMAIL_...#, #PHONE_...#)
    # are kept intact (no extra regex removal beyond standard lowercasing/normalization).
    values = [frame[col].map(preprocess_value).tolist() for col in FIELDS]
    texts = [
        "[CLS] " + " ".join(f"{caption}: {value} [SEP]" for caption, value in zip(CAPTIONS, row))
        for row in zip(*values)
    ]
    work = pd.DataFrame({"id": ids, "text": texts, "label": labels})

    grouped = work.groupby("text", sort=False)["label"].agg(["size", "nunique"])
    dup_mask = grouped["size"] > 1
    conflict_mask = dup_mask & (grouped["nunique"] > 1)
    same_label_mask = dup_mask & (grouped["nunique"] == 1)

    conflict_texts = set(grouped.index[conflict_mask])
    deduped = (
        work[~work["text"].isin(conflict_texts)]
        .drop_duplicates(subset=["text"], keep="first")
        .reset_index(drop=True)
    )
    details = {
        "raw_rows": int(len(work)),
        "exact_dup_groups": int(dup_mask.sum()),
        "conflicting_groups": int(conflict_mask.sum()),
        "same_label_dropped": int((grouped.loc[same_label_mask, "size"] - 1).sum()),
        "conflicting_dropped": int(grouped.loc[conflict_mask, "size"].sum()),
        "kept_rows": int(len(deduped)),
    }
    return deduped, details


def build(raw_path: Path, *, train_size: int | None = DEFAULT_TRAIN_SIZE) -> None:
    """Read fake_job_postings.csv, deduplicate, split 70/10/20, subsample train, and export."""
    resolved = _resolve_raw_path(raw_path)
    raw_frame = _read_raw(resolved)
    deduped, dedup_details = _format_and_deduplicate(raw_frame)

    counts = deduped["label"].value_counts()
    if len(counts) < 2 or int(counts.min()) < 3:
        raise ValueError("emscad: deduplicated dataset needs at least 3 rows per class to split 70/10/20")

    train_full, rest = train_test_split(
        deduped, train_size=0.70, stratify=deduped["label"], random_state=SPLIT_SEED
    )
    dev, test = train_test_split(
        rest, test_size=2 / 3, stratify=rest["label"], random_state=SPLIT_SEED
    )
    if train_size is not None:
        if train_size < 1 or len(train_full) < train_size:
            raise ValueError(
                f"emscad: train_size={train_size} exceeds available 70% train split ({len(train_full)})"
            )
        if len(train_full) > train_size:
            train, _ = train_test_split(
                train_full, train_size=train_size, stratify=train_full["label"], random_state=SPLIT_SEED
            )
        else:
            train = train_full
    else:
        train = train_full

    frames = {
        "train": train.reset_index(drop=True),
        "dev": dev.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }
    dedup_details["train_full_rows"] = int(len(train_full))

    provenance = manifest.for_emscad_build(
        resolved,
        dedup_details["raw_rows"],
        dedup_details["raw_rows"] - dedup_details["kept_rows"],
        frames,
        source_url=SOURCE_URL,
        license_name=LICENSE_NAME,
        dedup_details=dedup_details,
    )

    test_labels = frames["test"][["id", "label"]].copy()
    frames["test"] = frames["test"][list(contracts.TEST_COLUMNS)]
    splits = contracts.Splits("emscad", **frames, label_names=list(LABEL_NAMES))
    splits.validate()

    output = contracts.DATA_DIR / "emscad"
    output.mkdir(parents=True, exist_ok=True)
    for split, frame in frames.items():
        frame.to_parquet(output / f"{split}.parquet", index=False)
    test_labels.to_parquet(output / contracts.TEST_LABELS_FILE, index=False)
    (output / "labels.json").write_text(json.dumps(list(LABEL_NAMES)) + "\n", encoding="utf-8")

    for name, rows in [(f"{split}.parquet", len(frame)) for split, frame in frames.items()] + [
        (contracts.TEST_LABELS_FILE, len(test_labels)), ("labels.json", len(LABEL_NAMES))
    ]:
        provenance["files"][f"data/emscad/{name}"] = manifest.file_metadata(output / name, rows)
    manifest.write(provenance)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare EMSCAD dataset splits")
    parser.add_argument(
        "--raw-path",
        required=True,
        type=Path,
        help="Path to fake_job_postings.csv or directory containing it",
    )
    parser.add_argument(
        "--train-size",
        type=int,
        default=DEFAULT_TRAIN_SIZE,
        help=f"Stratified training subsample size (default: {DEFAULT_TRAIN_SIZE})",
    )
    args = parser.parse_args(argv)
    try:
        build(args.raw_path, train_size=args.train_size)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print("Prepared EMSCAD splits; test labels were exported separately.")


if __name__ == "__main__":
    main()
