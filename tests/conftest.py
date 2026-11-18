"""Dữ liệu giả dùng chung cho test: không cần dữ liệu thật để phát triển."""
import numpy as np
import pandas as pd
import pytest

from lab03.contracts import Splits


@pytest.fixture
def toy_splits() -> Splits:
    rng = np.random.default_rng(0)
    words = ["luong", "cao", "tuyen", "gap", "cong", "ty", "ro", "rang", "phi", "dat", "coc"]

    def frame(n, prefix, with_label=True):
        texts = [" ".join(rng.choice(words, size=12)) for _ in range(n)]
        df = pd.DataFrame({"id": [f"{prefix}{i}" for i in range(n)], "text": texts})
        if with_label:
            df["label"] = rng.integers(0, 3, size=n)
        return df

    return Splits("virecax", frame(100, "tr"), frame(30, "dv"), frame(30, "te", with_label=False),
                  ["CLEAN", "WARNING", "SEEDING"])


@pytest.fixture
def stream_training():
    """An imbalanced, fully synthetic three-class training set."""
    return [f"synthetic-{i:03d}" for i in range(100)], [0] * 60 + [1] * 30 + [2] * 10


@pytest.fixture
def data_roots(tmp_path, monkeypatch):
    """Keep all synthetic exports outside the real data/ and streams/ locations."""
    from lab03 import contracts
    from lab03.data import manifest

    monkeypatch.setattr(contracts, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(contracts, "STREAMS_DIR", tmp_path / "streams")
    monkeypatch.setattr(manifest, "MANIFESTS_DIR", tmp_path / "manifests")
    return contracts.DATA_DIR, contracts.STREAMS_DIR


@pytest.fixture
def original_csvs(tmp_path):
    """Invented rows with the public sample's header; no upstream posting text."""
    raw = tmp_path / "raw"
    raw.mkdir()
    columns = (
        "title job_type body experience education certification benefit company_name "
        "location phone contact_name vacancy contact_type salary_type min_salary "
        "max_salary gender min_age max_age"
    ).split()
    frames = {}
    for split, size in (("train", 30), ("dev", 6), ("test", 9)):
        rows = []
        for i in range(size):
            row = {column: f"VALUE-{j}" for j, column in enumerate(columns)}
            row.update(recruitment_id=f"{split}-{i:03d}", label=["clean", "warning", "seeding"][i % 3],
                       title=f"SYNTHETIC {split} {i}", body="<p>CA TỐI</p>20h/1 tuần 👩🏽‍💻",
                       phone="001234", title_aspect="LEAK_ASPECT", explanation="LEAK_EXPLANATION",
                       pre_tasks="LEAK_PRE_TASKS")
            rows.append(row)
        frames[split] = pd.DataFrame(rows)
        frames[split].to_csv(raw / f"{split}.csv", index=False)
    return raw, frames
