"""Test checkpoint v0 của ứng dụng (issue #73). Chỉ dùng dữ liệu, cache và encoder giả.

Phần kiểm `meta.json` chạy được trên CI không có torch; phần lưu/nạp trọng số tự bỏ qua khi thiếu torch.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from lab03 import contracts
from lab03.app import checkpoint as ck
from lab03.learners.encoder import post_problem

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "virecax" / "app_v0.yaml"
MANIFEST = {"backbone": "distilbert-base-multilingual-cased", "hf_revision": "abc123", "npy_sha256": "0" * 64}


@pytest.fixture
def manifest(tmp_path):
    path = tmp_path / "cache_manifest.json"
    path.write_text(json.dumps(MANIFEST), encoding="utf-8")
    return path


@pytest.fixture
def fake_dir(tmp_path):
    """Checkpoint hợp lệ về schema, trọng số chỉ là vài byte (không cần torch để kiểm)."""
    path = tmp_path / "v0"
    path.mkdir()
    (path / ck.WEIGHTS_FILE).write_bytes(b"weights")
    meta = {**ck.expected_fields(MANIFEST), "seed": 0, "lr": 0.001, "minibatch": 32, "batch_epochs": 5,
            "f1_dev": 0.5, "train_sec": 1.0, "weights_sha256": hashlib.sha256(b"weights").hexdigest(),
            "cache_npy_sha256": "1" * 64, "cache_ids_sha256": "2" * 64}
    (path / ck.META_FILE).write_text(json.dumps(meta), encoding="utf-8")
    return path


def edit_meta(path, **changes):
    meta = json.loads((path / ck.META_FILE).read_text(encoding="utf-8"))
    meta.update(changes)
    (path / ck.META_FILE).write_text(json.dumps({k: v for k, v in meta.items() if v is not None}), encoding="utf-8")


def test_read_meta_accepts_valid_checkpoint(fake_dir, manifest):
    assert ck.read_meta(fake_dir, manifest)["f1_dev"] == 0.5


def test_missing_directory(tmp_path, manifest):
    with pytest.raises(ck.CheckpointError, match="directory not found"):
        ck.read_meta(tmp_path / "nowhere", manifest)


@pytest.mark.parametrize("name", [ck.META_FILE, ck.WEIGHTS_FILE])
def test_missing_file(fake_dir, manifest, name):
    (fake_dir / name).unlink()
    with pytest.raises(ck.CheckpointError, match=f"has no {name}"):
        ck.read_meta(fake_dir, manifest)


@pytest.mark.parametrize("content", ["{", "[1]"])
def test_broken_meta(fake_dir, manifest, content):
    (fake_dir / ck.META_FILE).write_text(content, encoding="utf-8")
    with pytest.raises(ck.CheckpointError, match="JSON"):
        ck.read_meta(fake_dir, manifest)


@pytest.mark.parametrize("key,value", [
    ("schema_version", 2), ("dataset", "emscad"), ("labels", ["WARNING", "CLEAN", "SEEDING"]), ("head", "lstm"),
    ("dim", 384), ("pooling", "pooler"), ("max_length", 256), ("backbone", "other"), ("hf_revision", "zzz"),
])
def test_wrong_configuration(fake_dir, manifest, key, value):
    edit_meta(fake_dir, **{key: value})
    with pytest.raises(ck.CheckpointError, match=f"`{key}`"):
        ck.read_meta(fake_dir, manifest)


@pytest.mark.parametrize("key,value", [("seed", "0"), ("f1_dev", None), ("minibatch", True)])
def test_missing_or_badly_typed_value(fake_dir, manifest, key, value):
    edit_meta(fake_dir, **{key: value})
    with pytest.raises(ck.CheckpointError, match=f"`{key}`"):
        ck.read_meta(fake_dir, manifest)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), -0.1, 1.5])
def test_f1_dev_must_be_finite_and_in_range(fake_dir, manifest, value):
    edit_meta(fake_dir, f1_dev=value)
    with pytest.raises(ck.CheckpointError, match="`f1_dev`"):
        ck.read_meta(fake_dir, manifest)


@pytest.mark.parametrize("key", ["cache_npy_sha256", "cache_ids_sha256"])
def test_cache_digests_are_required(fake_dir, manifest, key):
    edit_meta(fake_dir, **{key: None})
    with pytest.raises(ck.CheckpointError, match=f"`{key}`"):
        ck.read_meta(fake_dir, manifest)


def test_changed_weights(fake_dir, manifest):
    (fake_dir / ck.WEIGHTS_FILE).write_bytes(b"other")
    with pytest.raises(ck.CheckpointError, match="weights_sha256"):
        ck.read_meta(fake_dir, manifest)


def test_synthetic_post_follows_the_template():
    assert post_problem(ck.synthetic_post()) is None


def test_create_rejects_other_learner(tmp_path):
    config = tmp_path / "dummy.yaml"
    config.write_text(yaml.safe_dump({"dataset": "virecax", "learner": "dummy"}), encoding="utf-8")
    with pytest.raises(ck.CheckpointError, match="distilbert-cnn"):
        ck.create_v0(config, 0, tmp_path / "out")


def test_cli_reports_missing_checkpoint(tmp_path):
    with pytest.raises(SystemExit, match="Error: Checkpoint directory not found"):
        ck.main(["--check", str(tmp_path / "nowhere")])


def test_cli_reports_missing_data(tmp_path, monkeypatch, manifest):
    monkeypatch.setattr(contracts, "DATA_DIR", tmp_path / "data")
    with pytest.raises(SystemExit, match="Error: .*train.parquet"):
        ck.main(["--config", str(CONFIG), "--seed", "0", "--out", str(tmp_path / "out")])


def test_checkpoint_without_thread_count_stays_valid(fake_dir, manifest):
    """Checkpoint tạo trước khi có `torch_num_threads` (gồm bản chuẩn `lab03-ckpt-v0`) vẫn đọc được."""
    assert "torch_num_threads" not in ck.read_meta(fake_dir, manifest)


def test_create_records_torch_thread_count(tmp_path, monkeypatch, toy_splits):
    """Chạy được không cần torch: việc học, lưu và nạp lại được thay bằng bản giả."""
    probs = np.full((len(toy_splits.dev), 3), 1 / 3)

    class Learner:
        lr, minibatch = 0.001, 32

        def predict_proba(self, texts):
            return probs

        def snapshot(self):
            return {}

    cache = tmp_path / "cache.npy"
    np.save(cache, np.zeros((1, ck.DIM), dtype=np.float32))
    ck._ids_file(cache).write_text("[]", encoding="utf-8")
    stream = contracts.Stream("virecax", 0, toy_splits.train["id"].tolist()[:60], [])
    info = {"epochs_run": 1, "best_epoch": 1, "best_dev_loss": 1.0}
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(get_num_threads=lambda: 7))
    monkeypatch.setattr(ck, "default_cache", lambda: cache)
    monkeypatch.setattr(ck, "_cache_manifest", lambda path: {**MANIFEST, "npy_sha256": ck.embed.sha256_file(cache)})
    monkeypatch.setattr(ck.run, "set_seed", lambda seed: None)
    monkeypatch.setattr(ck.run, "run_meta", lambda: {"commit": "c", "dirty": False, "python": "3", "libraries": {}})
    monkeypatch.setattr(ck.run, "make_learner", lambda *args: Learner())
    monkeypatch.setattr(ck.run, "manifest_sha256", lambda dataset: "3" * 64)
    monkeypatch.setattr(ck.contracts.Splits, "load", lambda dataset: toy_splits)
    monkeypatch.setattr(ck.contracts.Stream, "load", lambda path: stream)
    monkeypatch.setattr(ck, "train_initial", lambda *args: info)
    monkeypatch.setattr(ck, "save_checkpoint", lambda path, state, meta, overwrite=False: meta)
    monkeypatch.setattr(ck, "load_checkpoint", lambda path, cache=None: (Learner(), {}))

    assert ck.create_v0(CONFIG, 0, tmp_path / "out")["torch_num_threads"] == 7


# ---------------------------------------------------------------- cần torch
def fake_encoder(texts):
    seeds = [int(hashlib.sha1(t.encode("utf-8")).hexdigest()[:8], 16) for t in texts]
    return np.stack([np.random.default_rng(s).standard_normal(ck.DIM) for s in seeds]).astype(np.float32)


@pytest.fixture
def project(tmp_path, monkeypatch, toy_splits):
    """Gốc repo giả: dữ liệu, luồng, manifest và cache (train + dev, cố ý không có test)."""
    pytest.importorskip("torch", reason="torch is not installed (CPU CI skips the learner tests)")
    monkeypatch.setattr(contracts, "ROOT", tmp_path)
    monkeypatch.setattr(contracts, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(contracts, "STREAMS_DIR", tmp_path / "streams")
    data = tmp_path / "data" / "virecax"
    data.mkdir(parents=True)
    for split in ("train", "dev", "test"):
        df = getattr(toy_splits, split).copy()
        df["text"] = split + " " + df["id"] + " " + df["text"]  # văn bản không trùng giữa các tập
        setattr(toy_splits, split, df)
        df.to_parquet(data / f"{split}.parquet")
    (data / "labels.json").write_text(json.dumps(toy_splits.label_names), encoding="utf-8")
    ids = toy_splits.train["id"].tolist()
    contracts.Stream("virecax", 0, ids[:60], [ids[60:80], ids[80:]]).save()

    texts = toy_splits.train["text"].tolist() + toy_splits.dev["text"].tolist()
    cache = ck.default_cache()
    cache.parent.mkdir()
    np.save(cache, fake_encoder(texts))
    entries = [{"id": str(i), "sha1": hashlib.sha1(t.encode("utf-8")).hexdigest(), "n_tokens": 12}
               for i, t in enumerate(texts)]
    cache.with_name(cache.stem + ".ids.json").write_text(json.dumps(entries), encoding="utf-8")
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    (manifests / "virecax.json").write_text("{}", encoding="utf-8")
    ck.default_manifest().write_text(
        json.dumps({**MANIFEST, "npy_sha256": hashlib.sha256(cache.read_bytes()).hexdigest()}), encoding="utf-8")
    return toy_splits


def test_v0_equals_runner_initialisation_and_reloads(project, tmp_path):
    from lab03 import run
    from lab03.strategies.common import init_version

    out = tmp_path / "checkpoints" / "v0"
    meta = ck.create_v0(CONFIG, 0, out)

    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    run.set_seed(0)
    reference = run.make_learner(cfg, 3, 0)
    logger = contracts.RunLogger({**cfg, "strategy": "s2"}, 0, root=tmp_path / "runs")
    project.test = project.test.iloc[:0]  # test không có trong cache giả, và v0 không cần nó
    stream = contracts.Stream.load(contracts.stream_path("virecax", 0))
    f1, _ = init_version(reference, stream, project, cfg, logger)

    learner, loaded = ck.load_checkpoint(out, encoder=fake_encoder)
    assert loaded == meta == ck.read_meta(out)
    assert meta["f1_dev"] == pytest.approx(f1)
    assert meta["batch_epochs"] == 5 and meta["n_init"] == 60
    assert meta["torch_num_threads"] == ck.torch_num_threads() >= 1
    post = ck.synthetic_post()  # ngoài cache
    reference.encoder = fake_encoder  # runner không có encoder; gắn sau khi học để so trên cùng tin
    np.testing.assert_array_equal(learner.predict_proba([post]), reference.predict_proba([post]))
    probs = ck.check(out, encoder=fake_encoder)
    assert probs.shape == (3,) and probs.sum() == pytest.approx(1.0)


def test_create_does_not_overwrite_silently(project, tmp_path):
    out = tmp_path / "v0"
    ck.create_v0(CONFIG, 0, out)
    with pytest.raises(ck.CheckpointError, match="already exists"):
        ck.create_v0(CONFIG, 0, out)
    ck.create_v0(CONFIG, 0, out, overwrite=True)


def test_create_rejects_cache_that_differs_from_manifest(project, tmp_path, monkeypatch):
    cache = ck.default_cache()
    np.save(cache, np.load(cache) + 1.0)  # cùng shape và ids, manifest giữ nguyên

    def no_training(*args, **kwargs):
        raise AssertionError("training started")

    monkeypatch.setattr(ck, "train_initial", no_training)
    out = tmp_path / "v0"
    with pytest.raises(ck.CheckpointError, match="npy_sha256"):
        ck.create_v0(CONFIG, 0, out)
    assert not out.exists()


def test_checkpoint_without_thread_count_still_loads(project, tmp_path):
    out = tmp_path / "v0"
    ck.create_v0(CONFIG, 0, out)
    edit_meta(out, torch_num_threads=None)  # như meta.json của checkpoint cũ
    _, meta = ck.load_checkpoint(out, encoder=fake_encoder)
    assert "torch_num_threads" not in meta


def test_load_errors(project, tmp_path):
    out = tmp_path / "v0"
    ck.create_v0(CONFIG, 0, out)

    with pytest.raises(ck.CheckpointError, match="cache file not found"):
        ck.load_checkpoint(out, cache=tmp_path / "none.npy")

    small = tmp_path / "small.npy"
    np.save(small, np.zeros((2, 8), dtype=np.float32))
    shutil.copy(ck.default_cache().with_name(ck.default_cache().stem + ".ids.json"), tmp_path / "small.ids.json")
    with pytest.raises(ck.CheckpointError, match="expected"):
        ck.load_checkpoint(out, cache=small)

    # đúng SHA-256 nhưng không phải trọng số của đầu CNN
    ck.save_checkpoint(out, {"x": 1}, ck.read_meta(out), overwrite=True)
    with pytest.raises(ck.CheckpointError, match="Cannot load"):
        ck.load_checkpoint(out, encoder=fake_encoder)


@pytest.mark.parametrize("change", ["vectors", "ids"])
def test_load_rejects_a_different_cache(project, tmp_path, change):
    out = tmp_path / "v0"
    ck.create_v0(CONFIG, 0, out)
    cache = ck.default_cache()
    if change == "vectors":  # cùng shape, giá trị khác
        np.save(cache, np.load(cache) + 1.0)
    else:  # đổi ánh xạ văn bản -> hàng
        ids = cache.with_name(cache.stem + ".ids.json")
        entries = json.loads(ids.read_text(encoding="utf-8"))
        entries[0]["sha1"], entries[1]["sha1"] = entries[1]["sha1"], entries[0]["sha1"]
        ids.write_text(json.dumps(entries), encoding="utf-8")
    key = "cache_npy_sha256" if change == "vectors" else "cache_ids_sha256"
    with pytest.raises(ck.CheckpointError, match=key):
        ck.load_checkpoint(out, encoder=fake_encoder)

