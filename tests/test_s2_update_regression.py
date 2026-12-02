"""Test hồi quy bước 5 của #67: tách `update_batch` khỏi `_online` không đổi hành vi của runner.

(1) Luôn chạy (CPU, dữ liệu giả): `_online` mới so với bản cũ chép NGUYÊN VĂN trong file này, cho S1/S2/S3:
    `versions.csv` trừ `train_sec` và mọi mảng `probs/` phải giống hệt.
(2) Chạy khi có `data/virecax/` (máy của nhóm, không có trên CI): chạy `configs/virecax/s2_e5_dummy.yaml --seed 0`
    và so với `runs/virecax-s2-s0-deec2eb6` đã commit trên `main`.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lab03 import contracts, run
from lab03.contracts import RunLogger
from lab03.learners.dummy import DummyLearner
from lab03.strategies import s1_s3
from lab03.strategies.common import cfg_value, dev_macro_f1, init_version, record_version, rows
from test_strategies import CFG, toy_stream

BASELINE = contracts.RUNS_DIR / "virecax-s2-s0-deec2eb6"


def _old_online(learner, stream, splits, cfg, logger, select_on_dev, merge_every):
    """`s1_s3._online` trước khi tách hàm (main, commit 8a56ada), chép nguyên văn."""
    best_f1, best_state = init_version(learner, stream, splits, cfg, logger)
    epochs = int(cfg_value(cfg, "batch_epochs"))
    n_seen = len(stream.init)
    for k in range(1, len(stream.batches) + 1):
        n_seen += len(stream.batches[k - 1])
        texts, labels = rows(splits.train, s1_s3.batch_ids(stream, k, merge_every))
        t0 = time.perf_counter()
        learner.fit(texts, labels, epochs=epochs)
        train_sec = time.perf_counter() - t0
        dev_probs = learner.predict_proba(splits.dev["text"].astype(str).tolist())
        f1 = dev_macro_f1(dev_probs, splits.dev["label"].to_numpy(dtype=int))
        accepted = (not select_on_dev) or f1 > best_f1
        record_version(logger, learner, splits, k, n_seen, accepted, train_sec, dev_probs=dev_probs)
        if accepted:
            best_f1, best_state = f1, learner.snapshot()
        else:
            learner.restore(best_state)


def assert_same_run(a: Path, b: Path) -> None:
    va, vb = pd.read_csv(a / "versions.csv"), pd.read_csv(b / "versions.csv")
    pd.testing.assert_frame_equal(va.drop(columns="train_sec"), vb.drop(columns="train_sec"))
    names = sorted(p.name for p in (a / "probs").glob("*.npy"))
    assert names == sorted(p.name for p in (b / "probs").glob("*.npy")) and names
    for name in names:
        assert np.array_equal(np.load(a / "probs" / name), np.load(b / "probs" / name)), name


@pytest.mark.parametrize("select_on_dev,merge_every", [(False, None), (True, None), (True, 4)], ids=["s1", "s2", "s3"])
def test_update_batch_refactor_matches_old_runner(toy_splits, tmp_path, select_on_dev, merge_every):
    outs = []
    for name, online in (("old", _old_online), ("new", s1_s3._online)):
        logger = RunLogger({**CFG, "strategy": name}, 0, root=tmp_path)
        online(DummyLearner(3, seed=0), toy_stream(toy_splits), toy_splits, CFG, logger, select_on_dev, merge_every)
        outs.append(logger.dir)
    assert_same_run(*outs)
    if select_on_dev and merge_every is None:  # mẫu giả phải có cả bản bị từ chối, nếu không test yếu
        assert 0 in pd.read_csv(outs[1] / "versions.csv")["accepted"].tolist()


@pytest.mark.skipif(not (contracts.DATA_DIR / "virecax").is_dir() or not BASELINE.is_dir(),
                    reason="needs data/virecax and the committed baseline run (not available on CI)")
def test_s2_e5_dummy_seed0_matches_run_on_main(tmp_path, monkeypatch):
    monkeypatch.setattr(contracts, "RUNS_DIR", tmp_path)
    new = run.run(contracts.ROOT / "configs" / "virecax" / "s2_e5_dummy.yaml", 0)
    assert new.name == BASELINE.name
    assert_same_run(new, BASELINE)
