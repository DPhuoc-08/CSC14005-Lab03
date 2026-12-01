"""Test cho chiến lược offline/S1/S2/S3 và run.py (L-M2, #7) trên dữ liệu giả."""
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from lab03 import contracts
from lab03.contracts import RunLogger, Stream
from lab03.learners.dummy import DummyLearner
from lab03.strategies import run_strategy
from lab03.strategies.common import train_initial

N_INIT, BATCH, N_BATCHES = 20, 8, 8          # luồng giả: 20 + 8 lô × 8 tin (S3 gộp ở k = 4, 8)
CFG = {"dataset": "virecax", "learner": "dummy", "init_epochs": 3, "init_patience": 2, "batch_epochs": 1,
       "s3_merge_every": 4}


def toy_stream(splits) -> Stream:
    ids = splits.train["id"].tolist()
    batches = [ids[N_INIT + i * BATCH: N_INIT + (i + 1) * BATCH] for i in range(N_BATCHES)]
    return Stream("virecax", 0, ids[:N_INIT], batches)


class SpyLearner(DummyLearner):
    """DummyLearner ghi lại cỡ mỗi lần fit và số lần restore."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.fit_sizes, self.restores = [], 0

    def fit(self, texts, labels, epochs=1):
        self.fit_sizes.append((len(texts), epochs))
        super().fit(texts, labels, epochs)

    def restore(self, state):
        self.restores += 1
        super().restore(state)


class ConstantLearner:
    """Learner luôn dự đoán như nhau: mọi phiên bản có cùng F1 dev (để kiểm luật hòa của S2/S3)."""

    def __init__(self, n_classes=3):
        self.n_classes = n_classes

    def fit(self, texts, labels, epochs=1):
        pass

    def predict_proba(self, texts):
        p = np.zeros((len(texts), self.n_classes))
        p[:, 0] = 1.0
        return p

    def snapshot(self):
        return {}

    def restore(self, state):
        pass


def _run(name, learner, splits, tmp_path, cfg=None):
    cfg = {**CFG, "strategy": name, **(cfg or {})}
    logger = RunLogger(cfg, 0, root=tmp_path)
    run_strategy(name, learner, toy_stream(splits), splits, cfg, logger)
    return pd.read_csv(logger.dir / "versions.csv"), logger.dir


@pytest.mark.parametrize("name", ["s1", "s2", "s3"])
def test_versions_and_probs_files(name, toy_splits, tmp_path):
    versions, run_dir = _run(name, DummyLearner(3, seed=0), toy_splits, tmp_path)
    assert list(versions["version"]) == list(range(N_BATCHES + 1))
    assert versions["accepted"].iloc[0] == 1  # v0 luôn được nhận
    for split, n in (("dev", len(toy_splits.dev)), ("test", len(toy_splits.test))):
        files = sorted((run_dir / "probs").glob(f"{split}_v*.npy"))
        assert len(files) == N_BATCHES + 1
        assert np.load(files[0]).shape == (n, 3)
    assert list(versions["n_seen"]) == [N_INIT + k * BATCH for k in range(N_BATCHES + 1)]


def test_s1_accepts_every_version(toy_splits, tmp_path):
    versions, _ = _run("s1", DummyLearner(3, seed=0), toy_splits, tmp_path)
    assert versions["accepted"].all()


@pytest.mark.parametrize("name", ["s2", "s3"])
def test_dev_selection_only_accepts_strict_improvements(name, toy_splits, tmp_path):
    versions, _ = _run(name, SpyLearner(3, seed=0), toy_splits, tmp_path, {"batch_epochs": 5})
    best = versions["f1_dev"].iloc[0]
    for _, row in versions.iloc[1:].iterrows():
        if row["accepted"]:
            assert row["f1_dev"] > best
            best = row["f1_dev"]
        else:
            assert row["f1_dev"] <= best


@pytest.mark.parametrize("name", ["s2", "s3"])
def test_ties_keep_the_old_version(name, toy_splits, tmp_path):
    """K6: F1 dev bằng bản tốt nhất thì không nhận."""
    versions, _ = _run(name, ConstantLearner(), toy_splits, tmp_path)
    assert versions["accepted"].tolist() == [1] + [0] * N_BATCHES


def test_rejected_update_restores_best_state(toy_splits, tmp_path):
    learner = SpyLearner(3, seed=0)
    versions, _ = _run("s2", learner, toy_splits, tmp_path, {"batch_epochs": 5})
    n_rejected = int((versions["accepted"].iloc[1:] == 0).sum())
    init_restores = 1  # train_initial khôi phục bản loss dev thấp nhất
    assert learner.restores == init_restores + n_rejected


def test_s3_trains_on_merged_batches_at_multiples_of_m(toy_splits, tmp_path):
    learner = SpyLearner(3, seed=0)
    _run("s3", learner, toy_splits, tmp_path, {"batch_epochs": 5})
    online = learner.fit_sizes[-N_BATCHES:]
    for k, (size, epochs) in enumerate(online, start=1):
        assert size == (4 * BATCH if k % 4 == 0 else BATCH), k
        assert epochs == 5


def test_s1_and_s2_train_on_one_batch(toy_splits, tmp_path):
    for name in ("s1", "s2"):
        learner = SpyLearner(3, seed=0)
        _run(name, learner, toy_splits, tmp_path / name)
        assert [s for s, _ in learner.fit_sizes[-N_BATCHES:]] == [BATCH] * N_BATCHES


def test_offline_writes_one_version_on_whole_stream(toy_splits, tmp_path):
    learner = SpyLearner(3, seed=0)
    versions, run_dir = _run("offline", learner, toy_splits, tmp_path)
    assert len(versions) == 1 and versions["n_seen"].iloc[0] == N_INIT + N_BATCHES * BATCH
    assert {s for s, _ in learner.fit_sizes} == {N_INIT + N_BATCHES * BATCH}
    assert len(list((run_dir / "probs").glob("*.npy"))) == 2


def test_train_initial_early_stopping_and_restore(toy_splits):
    learner = SpyLearner(3, seed=0)
    tr, dv = toy_splits.train, toy_splits.dev
    info = train_initial(learner, tr["text"].tolist(), tr["label"].tolist(), dv["text"].tolist(),
                         dv["label"].tolist(), max_epochs=20, patience=2)
    assert info["epochs_run"] <= 20 and 1 <= info["best_epoch"] <= info["epochs_run"]
    if info["epochs_run"] < 20:  # dừng sớm đúng sau `patience` epoch không giảm
        assert info["epochs_run"] - info["best_epoch"] == 2
    assert learner.restores == 1


def test_same_seed_same_versions(toy_splits, tmp_path):
    a, _ = _run("s2", DummyLearner(3, seed=1), toy_splits, tmp_path / "a")
    b, _ = _run("s2", DummyLearner(3, seed=1), toy_splits, tmp_path / "b")
    pd.testing.assert_frame_equal(a.drop(columns="train_sec"), b.drop(columns="train_sec"))


# ---------------------------------------------------------------- run.py đầu-cuối, không mở nhãn test
@pytest.fixture
def lab_root(toy_splits, tmp_path, monkeypatch):
    root = tmp_path / "repo"
    data = root / "data" / "virecax"
    data.mkdir(parents=True)
    toy_splits.train.to_parquet(data / "train.parquet")
    toy_splits.dev.to_parquet(data / "dev.parquet")
    toy_splits.test.to_parquet(data / "test.parquet")
    pd.DataFrame({"id": toy_splits.test["id"], "label": 0}).to_parquet(data / contracts.TEST_LABELS_FILE)
    (data / "labels.json").write_text(json.dumps(toy_splits.label_names), encoding="utf-8")
    (root / "manifests").mkdir()
    (root / "manifests" / "virecax.json").write_text('{"dataset": "virecax"}', encoding="utf-8")
    monkeypatch.setattr(contracts, "ROOT", root)
    monkeypatch.setattr(contracts, "DATA_DIR", root / "data")
    monkeypatch.setattr(contracts, "STREAMS_DIR", root / "streams")
    monkeypatch.setattr(contracts, "RUNS_DIR", root / "runs")
    toy_stream(toy_splits).save()
    cfg = root / "s2_e1_dummy.yaml"
    cfg.write_text(yaml.safe_dump({**CFG, "strategy": "s2"}), encoding="utf-8")
    return root, cfg


def test_run_end_to_end_never_opens_test_labels(lab_root, monkeypatch):
    from lab03 import run as run_mod

    root, cfg = lab_root
    real = pd.read_parquet

    def guarded(path, *a, **k):
        if contracts.TEST_LABELS_FILE in str(path):
            raise AssertionError("a strategy opened test_labels.parquet")
        return real(path, *a, **k)

    monkeypatch.setattr(pd, "read_parquet", guarded)
    out = run_mod.run(cfg, seed=0)
    saved = yaml.safe_load((out / "config.yaml").read_text(encoding="utf-8"))
    assert saved["seed"] == 0 and len(saved["manifest_sha256"]) == 64
    meta = yaml.safe_load((out / "meta.yaml").read_text(encoding="utf-8"))
    assert {"commit", "python", "libraries", "machine"} <= set(meta)
    assert {"system", "machine", "processor", "cpu_model", "cpu_count"} <= set(meta["machine"])  # C1 (#69)
    assert "commit" not in saved  # môi trường không làm đổi run_id
    assert len(pd.read_csv(out / "versions.csv")) == N_BATCHES + 1
    with pytest.raises(FileExistsError):
        run_mod.run(cfg, seed=0)
    run_mod.run(cfg, seed=0, overwrite=True)


def test_run_rejects_dotted_name(lab_root):
    from lab03 import run as run_mod

    root, cfg = lab_root
    bad = root / "bad.yaml"
    bad.write_text(yaml.safe_dump({**CFG, "strategy": "s1", "name": "ema_e5_a0.7"}), encoding="utf-8")
    with pytest.raises(ValueError):
        run_mod.run(bad, seed=0)


# ---------------------------------------------------------------- tên CPU cho C1 (#69)
CPUINFO = """processor\t: 0
vendor_id\t: GenuineIntel
model name\t: Intel(R) Xeon(R) CPU @ 2.20GHz
flags\t\t: fpu vme

processor\t: 1
model name\t: Intel(R) Xeon(R) CPU @ 2.20GHz
"""


def test_cpu_model_reads_linux_cpuinfo(tmp_path, monkeypatch):
    from lab03 import run as run_mod
    monkeypatch.setattr(run_mod.platform, "system", lambda: "Linux")
    path = tmp_path / "cpuinfo"
    path.write_text(CPUINFO, encoding="utf-8")
    assert run_mod.cpu_model(path) == "Intel(R) Xeon(R) CPU @ 2.20GHz"
    path.write_text("processor\t: 0\nmodel name\t:   \n", encoding="utf-8")  # có khóa nhưng rỗng
    assert run_mod.cpu_model(path) is None
    assert run_mod.cpu_model(tmp_path / "missing") is None  # không đọc được thì None, không ném lỗi


def test_cpu_model_other_systems(monkeypatch):
    from lab03 import run as run_mod
    monkeypatch.setattr(run_mod.platform, "system", lambda: "Windows")
    monkeypatch.setattr(run_mod.platform, "processor", lambda: "Intel64 Family 6 Model 154")
    assert run_mod.cpu_model() == "Intel64 Family 6 Model 154"
    monkeypatch.setattr(run_mod.platform, "system", lambda: "Plan9")
    assert run_mod.cpu_model() is None
