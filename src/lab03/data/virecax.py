"""Prepare authorized original ViReCAX splits for task-1 (issue #3).

Field captions/order: upstream master, baseline/utils.py::create_X.
Raw English headers: upstream data-sample/train_sample_10.csv (header only).
See README.md for provenance, supported input layout and deliberate differences.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import unicodedata
from html.parser import HTMLParser
from pathlib import Path
from typing import Mapping, Sequence

import emoji
import pandas as pd

from lab03 import contracts
from lab03.data import manifest

# Select by column name, never by the caller's dataframe column order.
FIELDS = (
    ("tiêu đề", "title"), ("ngành nghề", "job_type"),
    ("mô tả", "body"), ("kinh nghiệm", "experience"),
    ("học vấn", "education"), ("bằng cấp", "certification"),
    ("quyền lợi", "benefit"), ("tên công ty", "company_name"),
    ("địa chỉ", "location"), ("số điện thoại", "phone"),
    ("người liên hệ", "contact_name"), ("số lượng tuyển", "vacancy"),
    ("hình thức hợp đồng", "contact_type"), ("hình thức trả lương", "salary_type"),
    ("lương tối thiểu", "min_salary"), ("lương tối đa", "max_salary"),
    ("giới tính", "gender"), ("năm sinh", "birth_year"),
    ("tuổi", "age"), ("tuổi thấp nhất", "min_age"), ("tuổi cao nhất", "max_age"),
)
OPTIONAL_FIELDS = {"năm sinh", "tuổi"}  # Absent from the public raw sample header.
LABEL_NAMES = ("CLEAN", "WARNING", "SEEDING")  # Local output indices, not assumed upstream codes.


class _HTMLText(HTMLParser):
    """Remove markup; separate blocks while preserving punctuation around inline tags."""

    _blocks = {"br", "p", "div", "li", "ul", "ol", "hr", "tr", "td", "h1", "h2", "h3"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.hidden: str | None = None

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.hidden = tag
        if tag in self._blocks:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag == self.hidden:
            self.hidden = None
        if tag in self._blocks:
            self.parts.append(" ")

    def handle_data(self, data):
        if self.hidden is None:
            self.parts.append(data)


def preprocess_value(value: object) -> str:
    """Apply NFC, decode entities, strip HTML/emoji, lowercase and collapse whitespace."""
    if value is None or pd.isna(value):
        return ""
    parser = _HTMLText()
    # Decode before parsing so entity-encoded tags are removed as well.
    parser.feed(html.unescape(unicodedata.normalize("NFC", str(value))))
    parser.close()
    text = emoji.replace_emoji(html.unescape("".join(parser.parts)), replace=" ")
    return " ".join(text.lower().split())


def join_fields(values: Sequence[str]) -> str:
    """K5: the single field template, shared by data preparation and the app (#68).

    `values` are already preprocessed and follow FIELDS order; empty fields keep their caption.
    """
    if len(values) != len(FIELDS):
        raise ValueError(f"Expected {len(FIELDS)} field values, got {len(values)}")
    return "[CLS] " + " ".join(f"{caption}: {value} [SEP]"
                               for (caption, _), value in zip(FIELDS, values))


def build_text(fields: Mapping[str, object]) -> str:
    """Join one posting given as {raw name or caption: value}; missing fields are empty.

    Same preprocessing and template as the exported splits, so a posting typed into the app
    reaches the model in the training format.
    """
    names = {name: caption for caption, raw in FIELDS for name in (caption, raw)}
    unknown = sorted(set(fields) - set(names))
    if unknown:
        raise ValueError(f"Unknown ViReCAX fields: {unknown}")
    by_caption: dict[str, object] = {}
    for name, value in fields.items():
        caption = names[name]
        if caption in by_caption:
            raise ValueError(f"Field given twice: {caption}")
        by_caption[caption] = value
    return join_fields([preprocess_value(by_caption.get(caption)) for caption, _ in FIELDS])


def _column(frame: pd.DataFrame, aliases: tuple[str, ...], *, required: bool = True) -> str | None:
    matches = [name for name in aliases if name in frame.columns]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous column aliases: {aliases}")
    if not matches and required:
        raise ValueError(f"Missing required column: {aliases[0]}")
    return matches[0] if matches else None


def _source_label_names(raw_dir: Path) -> list[str] | None:
    path = raw_dir / "labels.json"
    if not path.exists():
        return None
    names = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError("Source labels.json must be a list of class names in source code order")
    names = [n.strip().upper() for n in names]
    if len(names) != 3 or set(names) != set(LABEL_NAMES):
        raise ValueError("Source labels.json must contain CLEAN, WARNING and SEEDING exactly once")
    return names


def _read_split(raw_dir: Path, split: str, source_names: list[str] | None) -> pd.DataFrame:
    path = raw_dir / f"{split}.csv"
    # pandas mangles duplicate headers; reject them before parsing.
    with path.open(encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle), [])
    if not header or len(set(header)) != len(header):
        raise ValueError(f"{split}: missing or duplicated CSV headers")
    # Preserve leading zeroes and literal strings such as 'NA'; empty cells stay empty.
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    # An overlong first CSV record can silently become pandas' implicit index,
    # shifting every named field. Never accept that inferred schema.
    if not isinstance(frame.index, pd.RangeIndex):
        raise ValueError(f"{split}: CSV rows contain more fields than the header")
    if frame.empty:
        raise ValueError(f"{split}: split must not be empty")
    columns = [_column(frame, (caption, raw), required=caption not in OPTIONAL_FIELDS)
               for caption, raw in FIELDS]
    id_col = _column(frame, ("recruitment_id", "id"), required=False)
    ids = (frame[id_col].tolist() if id_col else
           [f"virecax:{split}:{i}" for i in range(len(frame))])
    if any(not isinstance(i, str) or not i.strip() or i != i.strip() for i in ids):
        raise ValueError(f"{split}: ids must be nonempty strings without surrounding whitespace")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{split}: duplicated ids")

    label_col = _column(frame, ("label",))
    labels = []
    for value in frame[label_col]:
        name = value.strip().upper()
        if name in {"0", "1", "2"}:
            if source_names is None:
                raise ValueError("Numeric labels require source labels.json; upstream code order is unverified")
            name = source_names[int(name)]
        if name not in LABEL_NAMES:
            raise ValueError(f"{split}: invalid class label (expected CLEAN, WARNING or SEEDING)")
        labels.append(LABEL_NAMES.index(name))

    values = [frame[col].map(preprocess_value).tolist() if col else [""] * len(frame)
              for col in columns]
    texts = [join_fields(row) for row in zip(*values)]
    return pd.DataFrame({"id": ids, "text": texts, "label": labels})


def build(raw_dir: Path) -> None:
    """Read train/dev/test.csv without resplitting; export under contracts.DATA_DIR."""
    raw_dir = Path(raw_dir)
    source_names = _source_label_names(raw_dir)
    frames = {split: _read_split(raw_dir, split, source_names) for split in contracts.SPLITS}
    all_ids = pd.concat([frame["id"] for frame in frames.values()], ignore_index=True)
    if all_ids.duplicated().any():
        raise ValueError("Original splits contain overlapping ids")
    provenance = manifest.for_build(raw_dir, frames)
    test_labels = frames["test"][["id", "label"]].copy()
    frames["test"] = frames["test"][list(contracts.TEST_COLUMNS)]
    splits = contracts.Splits("virecax", **frames, label_names=list(LABEL_NAMES))
    splits.validate()
    # Validate all three inputs before creating any output.
    output = contracts.DATA_DIR / "virecax"
    output.mkdir(parents=True, exist_ok=True)
    for split, frame in frames.items():
        frame.to_parquet(output / f"{split}.parquet", index=False)
    test_labels.to_parquet(output / contracts.TEST_LABELS_FILE, index=False)
    (output / "labels.json").write_text(json.dumps(list(LABEL_NAMES)) + "\n", encoding="utf-8")
    for name, rows in [(f"{split}.parquet", len(frame)) for split, frame in frames.items()] + [
        (contracts.TEST_LABELS_FILE, len(test_labels)), ("labels.json", len(LABEL_NAMES))
    ]:
        provenance["files"][f"data/virecax/{name}"] = manifest.file_metadata(output / name, rows)
    manifest.write(provenance)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare authorized ViReCAX original CSV splits")
    parser.add_argument("--raw-dir", required=True, type=Path,
                        help="Directory containing original train.csv, dev.csv and test.csv")
    args = parser.parse_args(argv)
    try:
        build(args.raw_dir)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print("Prepared ViReCAX splits; test labels were exported separately.")


if __name__ == "__main__":
    main()
