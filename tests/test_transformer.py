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


# ---------------------------------------------------------------- đầu LSTM (#30, L-E5)
def test_lstm_implements_learner_protocol(cache, toy):
    learner = TransformerLearner(cache, C, head="lstm")
    assert isinstance(learner, Learner)
    probs = learner.predict_proba(toy[1])
    assert probs.shape == (N, C)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)


def test_lstm_head_matches_original_layers(cache):
    """Kích thước từng tầng theo bảng Tham số của #30: LSTM 768->128, LSTM 128->128, 128->512->256->C."""
    head = TransformerLearner(cache, C, head="lstm").head
    shapes = [tuple(p.shape) for p in head.parameters()]
    assert shapes == [(512, DIM), (512, 128), (512,), (512,),      # LSTM 1: w_ih, w_hh, b_ih, b_hh (4 cổng x 128)
                      (512, 128), (512, 128), (512,), (512,),      # LSTM 2
                      (512, 128), (512,), (256, 512), (256,), (C, 256), (C,)]


def test_lstm_d14_minibatch_is_one_sequence(cache, toy):
    """D14: đổi tin 0 của một minibatch thì xác suất của tin 1 đổi, vì LSTM nhận (B, 768) như một chuỗi dài B."""
    vectors, texts, _ = toy
    learner = TransformerLearner(cache, C, head="lstm", seed=0)
    learner.head.eval()
    x = torch.from_numpy(vectors[:32].copy())
    x2 = x.clone()
    x2[0] = torch.from_numpy(vectors[40])  # thay tin 0 bằng tin khác
    with torch.no_grad():
        a, b = learner.head(x), learner.head(x2)
    assert not torch.allclose(a[0], b[0])
    assert not torch.allclose(a[1], b[1]), "D14 not reproduced: post 1 did not react to post 0"
    # Đối chứng: đầu CNN độc lập từng tin, tin 1 không đổi.
    cnn = TransformerLearner(cache, C, head="cnn", seed=0).head.eval()
    with torch.no_grad():
        assert torch.allclose(cnn(x)[1], cnn(x2)[1])


def test_lstm_is_causal_within_minibatch(cache, toy):
    """LSTM một chiều: tin 0 không phụ thuộc tin đứng sau nó, nên đổi tin 5 chỉ đổi tin 5 trở đi."""
    vectors, _, _ = toy
    head = TransformerLearner(cache, C, head="lstm", seed=0).head.eval()
    x = torch.from_numpy(vectors[:32].copy())
    x2 = x.clone()
    x2[5] = torch.from_numpy(vectors[40])
    with torch.no_grad():
        a, b = head(x), head(x2)
    assert torch.allclose(a[:5], b[:5])
    assert not torch.allclose(a[5], b[5])


def test_lstm_predict_uses_dataset_order_minibatch_32(cache, toy):
    """predict_proba chia theo thứ tự dữ liệu, minibatch 32, không xáo (như `evaluate` với shuffle=False)."""
    vectors, texts, _ = toy
    learner = TransformerLearner(cache, C, head="lstm", seed=0)
    got = learner.predict_proba(texts)
    learner.head.eval()
    x = torch.from_numpy(vectors)
    with torch.no_grad():
        expected = torch.cat([learner.head(x[s:s + 32]) for s in range(0, N, 32)]).double().exp().numpy()
    np.testing.assert_allclose(got, expected, atol=1e-7)
    # đổi thứ tự đầu vào thì xác suất của cùng một tin đổi (không còn độc lập từng tin)
    rev = learner.predict_proba(texts[::-1])[::-1]
    assert not np.allclose(rev, got)


def test_lstm_fit_reduces_loss_and_snapshot_restore(cache, toy):
    _, texts, labels = toy
    learner = TransformerLearner(cache, C, head="lstm", seed=0)
    before = nll(learner, texts, labels)
    learner.fit(texts, labels, epochs=10)
    assert nll(learner, texts, labels) < before
    state, probs = learner.snapshot(), learner.predict_proba(texts)
    learner.fit(texts, labels, epochs=2)
    learner.restore(state)
    np.testing.assert_allclose(learner.predict_proba(texts), probs)


def test_lstm_same_seed_same_result(cache, toy):
    _, texts, labels = toy

    def run(seed):
        learner = TransformerLearner(cache, C, head="lstm", seed=seed)
        learner.fit(texts, labels, epochs=2)
        return learner.predict_proba(texts)

    np.testing.assert_allclose(run(0), run(0))
    assert not np.allclose(run(0), run(1))
