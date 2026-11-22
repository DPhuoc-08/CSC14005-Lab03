"""Test cho chiến lược Replay buffer trên S2 (L-X1, #14) trên CPU."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lab03.contracts import RunLogger, Stream
from lab03.learners.dummy import DummyLearner
from lab03.strategies import run_strategy
from lab03.strategies.replay import ReservoirBuffer

N_INIT, BATCH, N_BATCHES = 20, 8, 8
CFG = {"dataset": "virecax", "learner": "dummy", "init_epochs": 3, "init_patience": 2, "batch_epochs": 3}


def toy_stream(splits, seed: int = 0) -> Stream:
    ids = splits.train["id"].tolist()
    return Stream(
        "virecax",
        seed,
        ids[:N_INIT],
        [ids[N_INIT + i * BATCH : N_INIT + (i + 1) * BATCH] for i in range(N_BATCHES)],
    )


def _run(name: str, splits, root, seed: int = 0, **extra):
    cfg = {**CFG, "strategy": name, **extra}
    learner = DummyLearner(3, seed=seed)
    logger = RunLogger(cfg, seed, root=root)
    run_strategy(name, learner, toy_stream(splits, seed=seed), splits, cfg, logger)
    versions = pd.read_csv(logger.dir / "versions.csv")
    probs = {
        s: [np.load(logger.dir / "probs" / f"{s}_v{k}.npy") for k in range(N_BATCHES + 1)]
        for s in ("dev", "test")
    }
    return learner, versions, probs


def test_buffer_never_exceeds_capacity():
    buf = ReservoirBuffer(capacity=15, seed=0)
    for b in range(20):
        buf.add([f"id_{b}_{i}" for i in range(8)])
        assert len(buf) <= 15
    assert len(buf) == 15
    assert buf.n_seen == 160


def test_reservoir_uniform_distribution():
    """Kiểm thống kê thô trên 10 000 phần tử: xác suất được giữ đồng đều theo vị trí trong luồng."""
    n_items, capacity, n_bins = 10_000, 1_000, 10
    bin_counts = np.zeros(n_bins, dtype=int)
    n_trials = 5
    for seed in range(n_trials):
        buf = ReservoirBuffer(capacity=capacity, seed=seed)
        buf.add([str(i) for i in range(n_items)])
        assert len(buf) == capacity
        vals = np.array([int(x) for x in buf.items])
        counts, _ = np.histogram(vals, bins=n_bins, range=(0, n_items))
        bin_counts += counts

    expected = n_trials * capacity / n_bins  # 500 per bin
    chi2 = float(np.sum((bin_counts - expected) ** 2 / expected))
    # df = 9; 99.9% critical value is 27.88
    assert chi2 < 27.88, f"Reservoir distribution skewed: counts={bin_counts.tolist()}, chi2={chi2:.2f}"


def test_same_seed_same_buffer_and_samples():
    ids = [f"p{i}" for i in range(500)]
    b1, b2, b3 = ReservoirBuffer(64, seed=7), ReservoirBuffer(64, seed=7), ReservoirBuffer(64, seed=8)
    for b in (b1, b2, b3):
        b.add(ids)
    assert b1.items == b2.items
    assert b1.sample(32) == b2.sample(32)
    assert b1.items != b3.items


def test_replay_zero_equals_s2(toy_splits, tmp_path):
    _, v_s2, p_s2 = _run("s2", toy_splits, tmp_path / "s2", seed=0)
    _, v_rep, p_rep = _run("replay", toy_splits, tmp_path / "rep", seed=0, replay_size=0, replay_sample=128)
    np.testing.assert_allclose(v_rep["f1_dev"], v_s2["f1_dev"])
    np.testing.assert_array_equal(v_rep["accepted"], v_s2["accepted"])
    for split in ("dev", "test"):
        for a, b in zip(p_rep[split], p_s2[split]):
            np.testing.assert_allclose(a, b, atol=1e-12)


class _SpyLearner:
    """Learner giả lập để kiểm thứ tự rút mẫu trước khi nạp và giữ buffer khi S2 từ chối."""

    n_classes = 3

    def __init__(self) -> None:
        self.step = 0
        self.fit_calls: list[list[str]] = []
        self.restore_count = 0

    def fit(self, texts, labels, epochs: int = 1) -> None:
        self.fit_calls.append(list(texts))
        self.step += 1

    def predict_proba(self, texts) -> np.ndarray:
        n = len(texts)
        probs = np.full((n, self.n_classes), 0.1, dtype=np.float32)
        probs[:, 0] = 0.8
        return probs

    def snapshot(self):
        return {"step": self.step}

    def restore(self, state) -> None:
        self.restore_count += 1
        self.step = state["step"]


def test_replay_draws_before_adding_and_persists_on_reject(toy_splits, tmp_path):
    """Mẫu replay ở lô k chỉ đến từ init + lô < k, và lô k vẫn vào buffer dù S2 từ chối."""
    stream = toy_stream(toy_splits, seed=0)
    text_to_id = dict(zip(toy_splits.train["text"].astype(str), toy_splits.train["id"]))

    spy = _SpyLearner()
    cfg = {**CFG, "strategy": "replay", "init_epochs": 1, "init_patience": 1, "batch_epochs": 1,
           "replay_size": 100, "replay_sample": 8}
    logger = RunLogger(cfg, seed=0, root=tmp_path)
    run_strategy("replay", spy, stream, toy_splits, cfg, logger)

    versions = pd.read_csv(logger.dir / "versions.csv")
    # Vì spy luôn trả cùng xác suất → mọi lô 1..N_BATCHES đều hòa (không vượt v0) → đều bị S2 từ chối
    assert versions["accepted"].iloc[0] == 1
    assert (versions["accepted"].iloc[1:] == 0).all()
    assert spy.restore_count == 1 + N_BATCHES  # 1 lần ở train_initial + N_BATCHES lần S2 từ chối

    # fit_calls[0] là train_initial; fit_calls[1:] là lô 1..N_BATCHES
    seen_before = set(stream.init)
    for k, batch in enumerate(stream.batches, start=1):
        trained_ids = [text_to_id[t] for t in spy.fit_calls[k]]
        batch_part = trained_ids[: len(batch)]
        replay_part = trained_ids[len(batch) :]
        assert batch_part == batch
        assert len(replay_part) == 8
        assert len(set(replay_part)) == len(replay_part)  # rút không hoàn lại
        assert set(replay_part).issubset(seen_before)     # chỉ rút từ dữ liệu đã thấy TRƯỚC lô k
        assert not set(replay_part).intersection(batch)   # không rút chính lô k
        seen_before.update(batch)

    # Kiểm chứng dữ liệu các lô bị từ chối vẫn được đưa vào buffer (xuất hiện ở các lô sau)
    later_replays = set()
    for k, batch in enumerate(stream.batches, start=1):
        trained_ids = [text_to_id[t] for t in spy.fit_calls[k]]
        later_replays.update(trained_ids[len(batch) :])
    stream_batch_ids = {i for b in stream.batches[:-1] for i in b}
    assert later_replays.intersection(stream_batch_ids)


def test_replay_end_to_end_and_rejects_bad_params(toy_splits, tmp_path):
    _, versions, probs = _run("replay", toy_splits, tmp_path / "ok", seed=0, replay_size=16, replay_sample=8)
    assert len(versions) == N_BATCHES + 1
    assert len(probs["dev"]) == N_BATCHES + 1 and len(probs["test"]) == N_BATCHES + 1
    assert versions["accepted"].iloc[0] == 1

    with pytest.raises(ValueError):
        _run("replay", toy_splits, tmp_path / "bad1", replay_size=-1)
    with pytest.raises(ValueError):
        _run("replay", toy_splits, tmp_path / "bad2", replay_sample=-5)
