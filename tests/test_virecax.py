"""All rows and text in these tests are invented, never copied from ViReCAX."""
import hashlib
import json
import subprocess
import unicodedata

import numpy as np
import pandas as pd
import pytest

from lab03 import contracts
from lab03.data import manifest, stream, virecax
from lab03.data.virecax import build, preprocess_value


@pytest.mark.parametrize("raw,expected", [
    ("<p>CA TỐI</p>20h/1 tuần 🔥", "ca tối 20h/1 tuần"),
    ("<b>20h</b>/1 tuần &amp; 50% + 2.000.000đ (T2-T6)!", "20h/1 tuần & 50% + 2.000.000đ (t2-t6)!"),
    ("A<br>B<div>C</div>D", "a b c d"),
    ("&lt;b&gt;CHỮ&lt;/b&gt;&nbsp;VIỆT", "chữ việt"),
    ("ĐẦU 👩🏽‍💻 🇻🇳 1️⃣ ☎️ ❤️ CUỐI", "đầu cuối"),
    ("<script>alert('leak')</script><style>leak</style>VIỆC", "việc"),
    ("< 1 NĂM; > 18 TUỔI / A+B @ #", "< 1 năm; > 18 tuổi / a+b @ #"),
    ("  A\n\tB\u00a0C  ", "a b c"), (None, ""), (np.nan, ""), (pd.NA, ""),
    ("NA", "na"), (20, "20"),
    (unicodedata.normalize("NFD", "<p>TIẾNG VIỆT</p> 🔥"), "tiếng việt"),
])
def test_preprocessing(raw, expected):
    assert preprocess_value(raw) == expected


def test_original_splits_export_load_and_field_order(original_csvs, data_roots):
    raw, frames = original_csvs
    # Input order must not decide feature order; annotations must never enter text.
    for split, frame in frames.items():
        frame[frame.columns[::-1]].to_csv(raw / f"{split}.csv", index=False)
    build(raw)
    splits = contracts.Splits.load("virecax")
    assert splits.label_names == ["CLEAN", "WARNING", "SEEDING"] and splits.n_classes == 3
    for name in ("train", "dev", "test"):
        exported = getattr(splits, name)
        assert exported.id.tolist() == frames[name].recruitment_id.tolist()
        assert len(exported) == len(frames[name])
        assert list(exported.columns) == (["id", "text"] if name == "test" else ["id", "text", "label"])
        assert all("LEAK" not in text.upper() for text in exported.text)
        if name != "test":
            assert exported.label.tolist() == [i % 3 for i in range(len(exported))]
    assert splits.train.text.iloc[0] == (
        "[CLS] tiêu đề: synthetic train 0 [SEP] ngành nghề: value-1 [SEP] "
        "mô tả: ca tối 20h/1 tuần [SEP] kinh nghiệm: value-3 [SEP] "
        "học vấn: value-4 [SEP] bằng cấp: value-5 [SEP] quyền lợi: value-6 [SEP] "
        "tên công ty: value-7 [SEP] địa chỉ: value-8 [SEP] số điện thoại: 001234 [SEP] "
        "người liên hệ: value-10 [SEP] số lượng tuyển: value-11 [SEP] "
        "hình thức hợp đồng: value-12 [SEP] hình thức trả lương: value-13 [SEP] "
        "lương tối thiểu: value-14 [SEP] lương tối đa: value-15 [SEP] giới tính: value-16 [SEP] "
        "năm sinh:  [SEP] tuổi:  [SEP] tuổi thấp nhất: value-17 [SEP] tuổi cao nhất: value-18 [SEP]"
    )
    labels_path = data_roots[0] / "virecax/test_labels.parquet"
    labels = pd.read_parquet(labels_path)
    assert list(labels.columns) == ["id", "label"]
    assert labels.id.tolist() == splits.test.id.tolist()
    assert labels.label.tolist() == [i % 3 for i in range(len(splits.test))]
    # Splits.load must work with test labels inaccessible (test lock remains intact).
    labels_path.rename(labels_path.with_suffix(".locked"))
    pd.testing.assert_frame_equal(contracts.Splits.load("virecax").test, splits.test)


def test_build_text_matches_exported_text(original_csvs, data_roots):
    """K5: the app's join (#68) must give the exact text that build() exports for the same row."""
    raw, frames = original_csvs
    build(raw)
    exported = contracts.Splits.load("virecax").train
    fields = {raw_name for _, raw_name in virecax.FIELDS}
    for i, row in frames["train"].iterrows():
        posting = {k: v for k, v in row.items() if k in fields}  # annotation columns are not form fields
        assert virecax.build_text(posting) == exported.text.iloc[i]
    # Captions and raw names are interchangeable; missing fields are empty, as in the export.
    assert virecax.build_text({"tiêu đề": "A", "body": "B"}) == virecax.build_text({"title": "A", "mô tả": "B"})
    assert virecax.build_text({}) == virecax.join_fields([""] * len(virecax.FIELDS))


@pytest.mark.parametrize("fields,match", [
    ({"title_aspect": "x"}, "Unknown"), ({"title": "a", "tiêu đề": "b"}, "twice"),
])
def test_build_text_rejects_bad_fields(fields, match):
    with pytest.raises(ValueError, match=match):
        virecax.build_text(fields)
    with pytest.raises(ValueError, match="Expected 21"):
        virecax.join_fields(["x"])


def test_canonical_headers_missing_values_and_generated_ids(original_csvs, data_roots):
    raw, frames = original_csvs
    rename = {raw_name: caption for caption, raw_name in virecax.FIELDS}
    for name, frame in frames.items():
        frame = frame.drop(columns="recruitment_id").rename(columns=rename)
        frame["năm sinh"] = "1990"
        frame["tuổi"] = "30"
        frame.loc[0, "bằng cấp"] = ""
        frame.loc[0, "ngành nghề"] = "NA"
        frame.to_csv(raw / f"{name}.csv", index=False)
    build(raw)
    before = contracts.Splits.load("virecax")
    assert before.train.id.tolist() == [f"virecax:train:{i}" for i in range(30)]
    assert "bằng cấp:  [SEP]" in before.train.text.iloc[0]
    assert "ngành nghề: na [SEP]" in before.train.text.iloc[0]
    assert "năm sinh: 1990 [SEP] tuổi: 30 [SEP]" in before.train.text.iloc[0]
    build(raw)
    pd.testing.assert_frame_equal(before.train, contracts.Splits.load("virecax").train)


def test_source_id_alias_preserves_leading_zeroes_and_multiline_text(original_csvs, data_roots):
    raw, frames = original_csvs
    for split, frame in frames.items():
        frame = frame.rename(columns={"recruitment_id": "id"})
        frame.loc[0, "id"] = f"000-{split}"
        frame.loc[0, "body"] = 'CA TỐI\n20h/1 tuần, "THƯỞNG"'
        frame.to_csv(raw / f"{split}.csv", index=False)
    build(raw)
    splits = contracts.Splits.load("virecax")
    for split in ("train", "dev", "test"):
        frame = getattr(splits, split)
        assert frame.id.iloc[0] == f"000-{split}"
        assert 'mô tả: ca tối 20h/1 tuần, "thưởng" [SEP]' in frame.text.iloc[0]


def test_reject_implicit_csv_index(original_csvs, data_roots):
    import csv

    raw, _ = original_csvs
    path = raw / "test.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(rows[0])
        writer.writerows(row + ["UNEXPECTED_FIELD"] for row in rows[1:])
    with pytest.raises(ValueError, match="more fields than the header"):
        build(raw)
    assert not data_roots[0].exists()


def test_numeric_labels_require_explicit_source_mapping(original_csvs, data_roots):
    raw, frames = original_csvs
    # Deliberately different source indices: output indices must still be canonical.
    source_names = ["WARNING", "SEEDING", "CLEAN"]
    for name, frame in frames.items():
        frame["label"] = frame.label.map(lambda value: source_names.index(value.upper()))
        frame.to_csv(raw / f"{name}.csv", index=False)
    with pytest.raises(ValueError, match="Numeric labels require source labels.json"):
        build(raw)
    assert not data_roots[0].exists()
    (raw / "labels.json").write_text(json.dumps(source_names), encoding="utf-8")
    build(raw)
    assert contracts.Splits.load("virecax").train.label.tolist() == [i % 3 for i in range(30)]


@pytest.mark.parametrize("names", [{"0": "CLEAN"}, ["CLEAN", "WARNING"],
                                  ["CLEAN", "CLEAN", "SEEDING"], [None, 1, True]])
def test_invalid_source_mapping(original_csvs, data_roots, names):
    raw, _ = original_csvs
    (raw / "labels.json").write_text(json.dumps(names), encoding="utf-8")
    with pytest.raises(ValueError, match="Source labels.json"):
        build(raw)
    assert not data_roots[0].exists()


@pytest.mark.parametrize("case,match", [
    ("missing_field", "Missing required column"), ("missing_label", "Missing required column"),
    ("bad_label", "invalid class label"), ("empty_label", "invalid class label"),
    ("duplicate_id", "duplicated ids"), ("blank_id", "nonempty"),
    ("spaced_id", "whitespace"), ("overlap", "overlapping ids"),
    ("empty_split", "must not be empty"), ("alias_collision", "Ambiguous column"),
    ("duplicate_header", "duplicated CSV headers"),
])
def test_invalid_source_data_is_rejected_before_export(original_csvs, data_roots, case, match):
    raw, frames = original_csvs
    frame = frames["test"].copy()  # Invalid last split must not leave train/dev outputs.
    if case == "missing_field":
        frame = frame.drop(columns="body")
    elif case == "missing_label":
        frame = frame.drop(columns="label")
    elif case in {"bad_label", "empty_label"}:
        frame.loc[0, "label"] = "unknown" if case == "bad_label" else ""
    elif case == "duplicate_id":
        frame.loc[1, "recruitment_id"] = frame.loc[0, "recruitment_id"]
    elif case in {"blank_id", "spaced_id"}:
        frame.loc[0, "recruitment_id"] = "" if case == "blank_id" else " test-0"
    elif case == "overlap":
        frame.loc[0, "recruitment_id"] = frames["train"].loc[0, "recruitment_id"]
    elif case == "empty_split":
        frame = frame.iloc[:0]
    elif case == "alias_collision":
        frame["tiêu đề"] = frame.title
    frame.to_csv(raw / "test.csv", index=False)
    if case == "duplicate_header":
        path = raw / "test.csv"
        path.write_text(path.read_text(encoding="utf-8").replace("title,", "label,", 1), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        build(raw)
    assert not data_roots[0].exists()


def test_missing_file_and_cli_error(original_csvs, data_roots, capsys):
    raw, _ = original_csvs
    (raw / "dev.csv").unlink()
    with pytest.raises(SystemExit) as exc:
        virecax.main(["--raw-dir", str(raw)])
    assert exc.value.code == 2 and "dev.csv" in capsys.readouterr().err
    assert not data_roots[0].exists()


def test_cli_export_then_generate_streams(original_csvs, data_roots):
    raw, _ = original_csvs
    virecax.main(["--raw-dir", str(raw)])
    stream.main(["--dataset", "virecax", "--batch-size", "5", "--seeds", "0", "1", "2"])
    splits = contracts.Splits.load("virecax")
    for seed in (0, 1, 2):
        result = contracts.Stream.load(data_roots[1] / f"virecax_seed{seed}.json")
        assert len(result.init) == 6 and len(result.batches) == 4
        flat = result.init + sum(result.batches, [])
        assert all(len(batch) == 5 for batch in result.batches)
        assert set(flat).issubset(splits.train.id)
        assert len(set(splits.train.id) - set(flat)) == 4


def test_build_and_stream_manifest_provenance(original_csvs, data_roots):
    raw, frames = original_csvs
    build(raw)
    path = manifest.MANIFESTS_DIR / "virecax.json"
    built = json.loads(path.read_text())
    assert set(built) == {"dataset", "upstream_commit", "lab_commit", "files", "label_counts", "stream"}
    assert built["dataset"] == "virecax" and built["upstream_commit"] == "223137a"
    assert built["lab_commit"] == subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=contracts.ROOT, text=True).strip()
    assert built["stream"] == {"init": 6, "batch_size": 128, "n_batches": 0,
                               "dropped": 24, "seeds": []}
    for split, frame in frames.items():
        assert built["label_counts"][split] == {str(i): len(frame) // 3 for i in range(3)}
    for name, metadata in built["files"].items():
        file = raw / name.removeprefix("raw/") if name.startswith("raw/") else data_roots[0].parent / name
        assert metadata["sha256"] == hashlib.sha256(file.read_bytes()).hexdigest()
        expected_rows = (3 if name.endswith("labels.json") else
                         9 if name.endswith("test_labels.parquet") else
                         len(frames[file.stem]))
        assert metadata["rows"] == expected_rows

    # Stream generation must preserve test-label metadata without reopening the file.
    labels = data_roots[0] / "virecax/test_labels.parquet"
    labels.rename(labels.with_suffix(".locked"))
    stream.main(["--dataset", "virecax", "--batch-size", "5", "--seeds", "0", "1"])
    stream.main(["--dataset", "virecax", "--batch-size", "5", "--seeds", "2"])
    updated = json.loads(path.read_text())
    assert updated["stream"] == {"init": 6, "batch_size": 5, "n_batches": 4,
                                 "dropped": 4, "seeds": [0, 1, 2]}
    assert updated["label_counts"] == built["label_counts"]
    assert all(updated["files"][name] == metadata for name, metadata in built["files"].items())
    for seed in range(3):
        file = data_roots[1] / f"virecax_seed{seed}.json"
        assert updated["files"][f"streams/{file.name}"] == {
            "sha256": hashlib.sha256(file.read_bytes()).hexdigest(), "rows": 26}
    # Changing batch size starts a new generated-seed set; stale files are not claimed.
    stream.main(["--dataset", "virecax", "--seeds", "0"])
    default = json.loads(path.read_text())
    assert default["stream"] == built["stream"] | {"seeds": [0]}
    assert {key for key in default["files"] if key.startswith("streams/")} == {
        "streams/virecax_seed0.json"}


@pytest.mark.parametrize("error", [
    subprocess.CalledProcessError(128, ["git", "rev-parse", "HEAD"]),
    FileNotFoundError("git"),
])
def test_build_and_stream_without_git_record_unknown_lab_commit(
    original_csvs, data_roots, monkeypatch, error
):
    raw, _ = original_csvs

    def fail_git(*args, **kwargs):
        raise error

    monkeypatch.setattr(subprocess, "run", fail_git)
    build(raw)
    path = manifest.MANIFESTS_DIR / "virecax.json"
    assert json.loads(path.read_text(encoding="utf-8"))["lab_commit"] == "unknown"
    stream.main(["--dataset", "virecax", "--batch-size", "5", "--seeds", "0"])
    updated = json.loads(path.read_text(encoding="utf-8"))
    assert updated["lab_commit"] == "unknown"
    assert updated["stream"]["seeds"] == [0]
