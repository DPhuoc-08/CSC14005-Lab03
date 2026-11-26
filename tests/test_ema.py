"""Test cho chiến lược EMA (L-X2, #15) trên mô hình giả."""
import numpy as np
import pandas as pd
import pytest

from lab03.contracts import RunLogger, Stream
from lab03.learners.dummy import DummyLearner
from lab03.strategies import run_strategy
from lab03.strategies.ema import average_states

N_INIT, BATCH, N_BATCHES = 20, 8, 8
CFG = {"dataset": "virecax", "learner": "dummy", "init_epochs": 3, "init_patience": 2, "batch_epochs": 5}


def toy_stream(splits) -> Stream:
    ids = splits.train["id"].tolist()
    return Stream("virecax", 0, ids[:N_INIT],
                  [ids[N_INIT + i * BATCH: N_INIT + (i + 1) * BATCH] for i in range(N_BATCHES)])


def _run(name, splits, root, seed=0, **extra):
    cfg = {**CFG, "strategy": name, **extra}
    learner = DummyLearner(3, seed=seed)
    logger = RunLogger(cfg, seed, root=root)
    run_strategy(name, learner, toy_stream(splits), splits, cfg, logger)
    versions = pd.read_csv(logger.dir / "versions.csv")
    probs = {s: [np.load(logger.dir / "probs" / f"{s}_v{k}.npy") for k in range(N_BATCHES + 1)]
             for s in ("dev", "test")}
    return learner, versions, probs


def test_alpha_zero_equals_s1(toy_splits, tmp_path):
    _, v_s1, p_s1 = _run("s1", toy_splits, tmp_path / "s1")
    _, v_ema, p_ema = _run("ema", toy_splits, tmp_path / "ema", ema_decay=0.0)
    np.testing.assert_allclose(v_ema["f1_dev"], v_s1["f1_dev"])
    for split in ("dev", "test"):
        for a, b in zip(p_ema[split], p_s1[split]):
            np.testing.assert_allclose(a, b, atol=1e-12)


def test_alpha_one_keeps_v0(toy_splits, tmp_path):
    _, versions, probs = _run("ema", toy_splits, tmp_path, ema_decay=1.0)
    for split in ("dev", "test"):
        for p in probs[split][1:]:
            np.testing.assert_allclose(p, probs[split][0], atol=1e-12)
    assert versions["f1_dev"].nunique() == 1


def test_learning_weights_follow_s1(toy_splits, tmp_path):
    """θ (trọng số học) không đổi so với S1 cùng seed: EMA chỉ đổi mô hình phục vụ."""
    s1_learner, _, _ = _run("s1", toy_splits, tmp_path / "s1")
    ema_learner, _, _ = _run("ema", toy_splits, tmp_path / "ema", ema_decay=0.7)
    dev = toy_splits.dev["text"].tolist()
    np.testing.assert_allclose(ema_learner.predict_proba(dev), s1_learner.predict_proba(dev), atol=1e-12)


def test_every_version_accepted_and_served_model_differs(toy_splits, tmp_path):
    _, versions, probs = _run("ema", toy_splits, tmp_path / "ema", ema_decay=0.7)
    _, _, p_s1 = _run("s1", toy_splits, tmp_path / "s1")
    assert versions["accepted"].all() and len(versions) == N_BATCHES + 1
    np.testing.assert_allclose(probs["dev"][0], p_s1["dev"][0])          # v0 = θ_0
    assert not np.allclose(probs["dev"][-1], p_s1["dev"][-1])            # θ̄_k ≠ θ_k sau vài lần cập nhật


def test_average_states_numpy_dict_and_sklearn(toy_splits):
    a = {"w": np.array([0.0, 2.0]), "n": 3, "flag": True}
    b = {"w": np.array([4.0, 6.0]), "n": 7, "flag": False}
    out = average_states(a, b, 0.25)
    np.testing.assert_allclose(out["w"], [3.0, 5.0])                     # 0.25·a + 0.75·b
    assert out["n"] == 7 and out["flag"] is False                        # không phải số thực: lấy bản mới
    np.testing.assert_array_equal(a["w"], [0.0, 2.0])                    # không sửa đầu vào

    l1, l2 = DummyLearner(3, seed=0), DummyLearner(3, seed=1)
    tr = toy_splits.train
    for lr in (l1, l2):
        lr.fit(tr["text"].tolist(), tr["label"].tolist())
    s1, s2 = l1.snapshot(), l2.snapshot()
    mixed = average_states(s1, s2, 0.5)["clf"]
    np.testing.assert_allclose(mixed.coef_, 0.5 * s1["clf"].coef_ + 0.5 * s2["clf"].coef_)
    np.testing.assert_allclose(mixed.intercept_, 0.5 * s1["clf"].intercept_ + 0.5 * s2["clf"].intercept_)


def test_average_states_torch():
    torch = pytest.importorskip("torch", reason="torch not installed (GPU requirements only)")
    a = {"w": torch.zeros(2), "steps": torch.tensor(3)}
    b = {"w": torch.ones(2) * 4, "steps": torch.tensor(9)}
    out = average_states(a, b, 0.5)
    assert torch.allclose(out["w"], torch.full((2,), 2.0)) and int(out["steps"]) == 9


def test_rejects_bad_decay(toy_splits, tmp_path):
    with pytest.raises(ValueError):
        _run("ema", toy_splits, tmp_path, ema_decay=1.5)
