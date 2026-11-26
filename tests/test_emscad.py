"""Synthetic tests for EMSCAD preprocessing, deduplication, splitting, subsampling, and manifest."""
import hashlib
import json
import subprocess

import pandas as pd
import pytest

from lab03 import contracts
from lab03.data import emscad, manifest, stream


def _make_emscad_rows(n_real: int = 80, n_fake: int = 20) -> pd.DataFrame:
    rows = []
    for idx in range(n_real + n_fake):
        label = "1" if idx >= n_real else "0"
        rows.append(
            {
                "job_id": str(idx + 1),
                "title": f"Role {idx} <p>Senior</p> 🔥",
                "location": "US, NY, New York",
                "department": "Engineering",
                "salary_range": "50000-70000",
                "company_profile": "Contact #EMAIL_abc123# or #URL_xyz789#",
                "description": "Line 1\nLine 2 &amp; call #PHONE_555000#",
                "requirements": "Python\t3.12",
                "benefits": "Health insurance",
                "employment_type": "Full-time",
                "required_experience": "Mid-Senior level",
                "required_education": "Bachelor's Degree",
                "industry": "Information Technology",
                "function": "Engineering",
                "telecommuting": "" if idx == 0 else str(idx % 2),
                "has_company_logo": "1",
                "has_questions": "0",
                "fraudulent": label,
            }
        )
    return pd.DataFrame(rows)


def test_emscad_fields_placeholders_dedup_and_subsample(tmp_path, data_roots):
    raw_df = _make_emscad_rows(n_real=80, n_fake=20)
    # Same-label duplicate group (3 rows with label=0 -> keep first, drop 2)
    dup_rows = raw_df.iloc[[1, 1]].copy()
    dup_rows["job_id"] = ["201", "202"]
    # Conflicting-label duplicate group (rows with identical features, label 0 and 1 -> drop entire group of 2)
    conflict_a = raw_df.iloc[[2]].copy()
    conflict_a["job_id"] = "301"
    conflict_a["fraudulent"] = "0"
    conflict_b = raw_df.iloc[[2]].copy()
    conflict_b["job_id"] = "302"
    conflict_b["fraudulent"] = "1"
    # Note: raw_df row index 2 itself has the same features and label 0 -> group size is 3 (2 vs 1)!
    full_df = pd.concat([raw_df, dup_rows, conflict_a, conflict_b], ignore_index=True)

    csv_path = tmp_path / "fake_job_postings.csv"
    full_df.to_csv(csv_path, index=False)

    emscad.build(csv_path, train_size=None)
    splits = contracts.Splits.load("emscad")
    assert splits.label_names == ["REAL", "FAKE"] and splits.n_classes == 2
    assert len(splits.train) == 69
    assert len(splits.dev) == 10
    assert len(splits.test) == 20
    assert list(splits.train.columns) == ["id", "text", "label"]
    assert list(splits.test.columns) == ["id", "text"]

    # Conflicting duplicate group (job_id 3, 301, 302) must be completely removed.
    all_ids = set(splits.train["id"]) | set(splits.dev["id"]) | set(splits.test["id"])
    assert {"emscad:3", "emscad:301", "emscad:302"}.isdisjoint(all_ids)
    # Same-label duplicate group (job_id 2, 201, 202) keeps first (emscad:2) and drops 201, 202.
    assert "emscad:2" in all_ids
    assert {"emscad:201", "emscad:202"}.isdisjoint(all_ids)

    # Check 16-field caption formatting, empty binary field handling, multiline collapse, and placeholders.
    row0 = pd.concat([splits.train, splits.dev, splits.test])
    sample_text = row0.loc[row0["id"] == "emscad:1", "text"].iloc[0]
    assert sample_text.startswith("[CLS] title: role 0 senior [SEP] location: us, ny, new york [SEP] ")
    assert "salary range: 50000-70000 [SEP]" in sample_text
    assert "company profile: contact #email_abc123# or #url_xyz789# [SEP]" in sample_text
    assert "description: line 1 line 2 & call #phone_555000# [SEP]" in sample_text
    assert "telecommuting:  [SEP] has company logo: 1 [SEP] has questions: 0 [SEP]" in sample_text

    # Test stratified train subsampling preserves FAKE proportion within 1 pp.
    emscad.build(csv_path, train_size=50)
    sub_splits = contracts.Splits.load("emscad")
    assert len(sub_splits.train) == 50
    dedup_fake_pct = (19 / 99) * 100
    train_fake_pct = (sub_splits.train["label"] == 1).mean() * 100
    assert abs(train_fake_pct - dedup_fake_pct) <= 1.0

    # Test labels are saved separately and locked cleanly.
    labels_path = data_roots[0] / "emscad/test_labels.parquet"
    test_labels = pd.read_parquet(labels_path)
    assert list(test_labels.columns) == ["id", "label"]
    assert test_labels["id"].tolist() == sub_splits.test["id"].tolist()

    # Verify manifest schema and dedup counts: 104 raw -> dropped 2 (same-label) + 3 (conflicting) = 5.
    m = json.loads((manifest.MANIFESTS_DIR / "emscad.json").read_text(encoding="utf-8"))
    assert m["dataset"] == "emscad"
    assert m["source_url"] == emscad.SOURCE_URL
    assert m["license"] == emscad.LICENSE_NAME
    assert m["dedup_dropped"] == 5
    assert m["dedup_details"]["exact_dup_groups"] == 2
    assert m["dedup_details"]["conflicting_groups"] == 1
    assert m["dedup_details"]["kept_rows"] == 99
    assert m["lab_commit"] == subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=contracts.ROOT, text=True
    ).strip()


def test_emscad_stream_and_manifest_preservation(tmp_path, data_roots):
    raw_df = _make_emscad_rows(n_real=80, n_fake=20)
    csv_path = tmp_path / "fake_job_postings.csv"
    raw_df.to_csv(csv_path, index=False)

    emscad.main(["--raw-path", str(tmp_path), "--train-size", "50"])
    stream.main(["--dataset", "emscad", "--batch-size", "10", "--seeds", "0", "1", "2"])

    for seed in (0, 1, 2):
        s = contracts.Stream.load(data_roots[1] / f"emscad_seed{seed}.json")
        assert len(s.init) == 10
        assert len(s.batches) == 4
        assert all(len(b) == 10 for b in s.batches)

    m = json.loads((manifest.MANIFESTS_DIR / "emscad.json").read_text(encoding="utf-8"))
    assert m["source_url"] == emscad.SOURCE_URL
    assert m["license"] == emscad.LICENSE_NAME
    assert m["dedup_dropped"] == 0
    assert m["stream"] == {"init": 10, "batch_size": 10, "n_batches": 4, "dropped": 0, "seeds": [0, 1, 2]}
    for seed in (0, 1, 2):
        p = data_roots[1] / f"emscad_seed{seed}.json"
        assert m["files"][f"streams/{p.name}"]["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()


def test_emscad_validation_rejects_bad_inputs(tmp_path, data_roots):
    df = _make_emscad_rows(n_real=20, n_fake=10)
    bad_train = tmp_path / "bad.csv"
    df.to_csv(bad_train, index=False)
    with pytest.raises(ValueError, match="exceeds available 70% train split"):
        emscad.build(bad_train, train_size=8437)
    assert not data_roots[0].exists()

    df_bad_label = df.copy()
    df_bad_label.loc[0, "fraudulent"] = "2"
    df_bad_label.to_csv(bad_train, index=False)
    with pytest.raises(ValueError, match="invalid fraudulent label"):
        emscad.build(bad_train, train_size=10)
    assert not data_roots[0].exists()

    df_dup_id = df.copy()
    df_dup_id.loc[1, "job_id"] = df_dup_id.loc[0, "job_id"]
    df_dup_id.to_csv(bad_train, index=False)
    with pytest.raises(ValueError, match="duplicated job_id"):
        emscad.build(bad_train, train_size=10)
    assert not data_roots[0].exists()

    with pytest.raises(SystemExit) as exc:
        emscad.main(["--raw-path", str(tmp_path / "missing.csv")])
    assert exc.value.code == 2


@pytest.mark.parametrize("error", [
    subprocess.CalledProcessError(128, ["git", "rev-parse", "HEAD"]),
    FileNotFoundError("git"),
])
def test_emscad_build_and_stream_without_git_record_unknown_lab_commit(
    tmp_path, data_roots, monkeypatch, error
):
    raw_df = _make_emscad_rows(n_real=80, n_fake=20)
    csv_path = tmp_path / "fake_job_postings.csv"
    raw_df.to_csv(csv_path, index=False)

    def fail_git(*args, **kwargs):
        raise error

    monkeypatch.setattr(subprocess, "run", fail_git)
    emscad.build(csv_path, train_size=50)
    path = manifest.MANIFESTS_DIR / "emscad.json"
    assert json.loads(path.read_text(encoding="utf-8"))["lab_commit"] == "unknown"
    stream.main(["--dataset", "emscad", "--batch-size", "10", "--seeds", "0"])
    updated = json.loads(path.read_text(encoding="utf-8"))
    assert updated["lab_commit"] == "unknown"
    assert updated["stream"]["seeds"] == [0]
