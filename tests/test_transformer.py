"""Test TransformerLearner trên cache giả 50 x 768 (issue #8). Không cần dữ liệu hay cache thật."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="torch is not installed (CPU CI skips the learner tests)")

from lab03.contracts import Learner  # noqa: E402
from lab03.learners.transformer import TransformerLearner, ids_path, text_sha1  # noqa: E402

N, DIM, C = 50, 768, 3


@pytest.fixture
def toy():
    """(cache_path, texts, labels): vector của mỗi lớp lệch về một hướng riêng nên học được."""
    rng = np.random.default_rng(0)
    labels = rng.integers(0, C, size=N)
    centers = rng.normal(size=(C, DIM)).astype(np.float32)
    vectors = centers[labels] + 0.1 * rng.normal(size=(N, DIM)).astype(np.float32)
    texts = [f"toy text number {i}" for i in range(N)]
    return vectors, texts, labels


@pytest.fixture
def cache(tmp_path, toy):
    vectors, texts, _ = toy
    path = tmp_path / "toy_distilbert.npy"
    np.save(path, vectors)
    entries = [{"id": f"id{i}", "sha1": text_sha1(t), "n_tokens": 10} for i, t in enumerate(texts)]
    ids_path(path).write_text(json.dumps(entries), encoding="utf-8")
    return path


def nll(learner, texts, labels):
    return float(-np.log(learner.predict_proba(texts)[np.arange(len(labels)), labels]).mean())


def test_implements_learner_protocol(cache):
    learner = TransformerLearner(cache, C)
    assert isinstance(learner, Learner)
    assert learner.n_classes == C


def test_predict_proba_shape_and_sums_to_one(cache, toy):
    probs = TransformerLearner(cache, C).predict_proba(toy[1])
    assert probs.shape == (N, C)
    assert np.all(probs >= 0)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)


def test_predict_proba_empty(cache):
    assert TransformerLearner(cache, C).predict_proba([]).shape == (0, C)


def test_fit_reduces_loss(cache, toy):
    _, texts, labels = toy
    learner = TransformerLearner(cache, C, seed=0)
    before = nll(learner, texts, labels)
    learner.fit(texts, labels, epochs=15)
    assert nll(learner, texts, labels) < before


def test_restore_returns_to_snapshot_predictions(cache, toy):
    _, texts, labels = toy
    learner = TransformerLearner(cache, C)
    learner.fit(texts, labels, epochs=2)
    state, before = learner.snapshot(), learner.predict_proba(texts)
    learner.fit(texts, labels, epochs=3)
    assert not np.allclose(learner.predict_proba(texts), before)
    learner.restore(state)
    np.testing.assert_allclose(learner.predict_proba(texts), before)


def test_snapshot_is_an_independent_copy(cache, toy):
    _, texts, labels = toy
    learner = TransformerLearner(cache, C)
    state = learner.snapshot()
    frozen = {k: v.clone() for k, v in state.items()}
    learner.fit(texts, labels, epochs=2)
    assert all(torch.equal(state[k], frozen[k]) for k in state)
    assert all(v.device.type == "cpu" for v in state.values())


def test_same_seed_same_result_different_seed_differs(cache, toy):
    _, texts, labels = toy

    def run(seed):
        learner = TransformerLearner(cache, C, seed=seed)
        learner.fit(texts, labels, epochs=2)
        learner.fit(texts, labels, epochs=1)
        return learner.predict_proba(texts)

    np.testing.assert_allclose(run(0), run(0))
    assert not np.allclose(run(0), run(1))


def test_does_not_touch_global_torch_rng(cache, toy):
    _, texts, labels = toy
    torch.manual_seed(123)
    expected = torch.rand(1).item()
    torch.manual_seed(123)
    learner = TransformerLearner(cache, C)
    learner.fit(texts, labels, epochs=1)
    assert torch.rand(1).item() == expected


def test_reset_optimizer_creates_fresh_adam(cache, toy):
    _, texts, labels = toy
    learner = TransformerLearner(cache, C)
    learner.fit(texts, labels, epochs=1)
    old = learner.optimizer
    assert len(old.state) > 0
    learner.reset_optimizer()
    assert learner.optimizer is not old
    assert len(learner.optimizer.state) == 0
    assert learner.optimizer.param_groups[0]["lr"] == 1e-3


def test_missing_text_raises_without_leaking_text(cache):
    learner = TransformerLearner(cache, C)
    with pytest.raises(KeyError) as err:
        learner.predict_proba(["a secret text that is not cached"])
    assert "secret" not in str(err.value)


def test_cache_with_mismatched_ids_is_rejected(tmp_path, cache):
    entries = json.loads(ids_path(cache).read_text(encoding="utf-8"))[:-1]
    ids_path(cache).write_text(json.dumps(entries), encoding="utf-8")
    with pytest.raises(ValueError):
        TransformerLearner(cache, C)


def test_heads(cache):
    with pytest.raises(NotImplementedError):
        TransformerLearner(cache, C, head="lstm")
    with pytest.raises(ValueError):
        TransformerLearner(cache, C, head="nope")


def test_cnn_head_matches_original_layers(cache):
    """Kích thước từng tầng theo bảng Tham số của #8."""
    head = TransformerLearner(cache, C).head
    shapes = [tuple(p.shape) for p in head.parameters()]
    assert shapes == [(64, 1, 64), (64,), (32, 64, 32), (32,), (512, 32), (512,),
                      (256, 512), (256,), (C, 256), (C,)]


# ---------------------------------------------------------------- tin ngoài cache (#65)
def _synthetic_post():
    from lab03.data import virecax

    values = {"tiêu đề": "nhan vien kho", "mô tả": "lam hai ca"}
    return "[CLS] " + " ".join(f"{c}: {values.get(c, '')} [SEP]" for c, _ in virecax.FIELDS)


def _fake_encoder(texts):
    return np.ones((len(texts), DIM), dtype=np.float32)


def test_encoder_does_not_change_the_cached_path(cache, toy):
    _, texts, labels = toy

    def never(_):
        raise AssertionError("encoder must not be called for cached texts")

    def run(**kwargs):
        learner = TransformerLearner(cache, C, seed=0, **kwargs)
        learner.fit(texts, labels, epochs=2)
        return learner.predict_proba(texts)

    np.testing.assert_array_equal(run(), run(encoder=never))


def test_uncached_post_gets_three_probabilities_and_can_be_learned(cache, toy):
    _, texts, labels = toy
    learner = TransformerLearner(cache, C, encoder=_fake_encoder)
    new = _synthetic_post()
    probs = learner.predict_proba([texts[0], new])
    assert probs.shape == (2, C)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    before = learner.snapshot()
    learner.fit([new, texts[1]], [1, int(labels[1])], epochs=1)
    assert any(not torch.equal(before[k], v) for k, v in learner.snapshot().items())
