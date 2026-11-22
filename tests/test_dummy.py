"""Test cho DummyLearner (L-I4, #6) trên dữ liệu giả của conftest."""
import numpy as np
import pytest

from lab03.contracts import Learner
from lab03.learners.dummy import DummyLearner


def _fit_init(splits, seed=0, epochs=1):
    learner = DummyLearner(splits.n_classes, seed=seed)
    init = splits.train.iloc[:60]
    learner.fit(init["text"].tolist(), init["label"].tolist(), epochs=epochs)
    return learner


def test_is_a_learner():
    assert isinstance(DummyLearner(3), Learner)


def test_probabilities_sum_to_one(toy_splits):
    learner = _fit_init(toy_splits)
    probs = learner.predict_proba(toy_splits.dev["text"].tolist())
    assert probs.shape == (len(toy_splits.dev), 3)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)


def test_restore_returns_old_predictions(toy_splits):
    learner = _fit_init(toy_splits)
    dev = toy_splits.dev["text"].tolist()
    before = learner.predict_proba(dev)
    state = learner.snapshot()
    more = toy_splits.train.iloc[60:]
    learner.fit(more["text"].tolist(), more["label"].tolist(), epochs=5)
    assert not np.allclose(learner.predict_proba(dev), before)  # học thêm thì dự đoán đổi
    learner.restore(state)
    np.testing.assert_array_equal(learner.predict_proba(dev), before)


def test_snapshot_is_independent_of_later_training(toy_splits):
    learner = _fit_init(toy_splits)
    state = learner.snapshot()
    coef = state["clf"].coef_.copy()
    more = toy_splits.train.iloc[60:]
    learner.fit(more["text"].tolist(), more["label"].tolist())
    np.testing.assert_array_equal(state["clf"].coef_, coef)


def test_same_seed_same_predictions(toy_splits):
    dev = toy_splits.dev["text"].tolist()
    a = _fit_init(toy_splits, seed=1, epochs=3).predict_proba(dev)
    b = _fit_init(toy_splits, seed=1, epochs=3).predict_proba(dev)
    np.testing.assert_array_equal(a, b)


def test_vocabulary_is_fixed_after_first_fit(toy_splits):
    learner = _fit_init(toy_splits)
    vocab = dict(learner._vectorizer.vocabulary_)
    learner.fit(["tu moi hoan toan khong co"] * 4, [0, 1, 2, 0])
    assert learner._vectorizer.vocabulary_ == vocab


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        DummyLearner(3).predict_proba(["a b"])


def test_all_classes_present_even_if_first_batch_misses_one(toy_splits):
    learner = DummyLearner(3, seed=0)
    two = toy_splits.train[toy_splits.train["label"] != 2].iloc[:40]
    learner.fit(two["text"].tolist(), two["label"].tolist())
    assert learner.predict_proba(toy_splits.dev["text"].tolist()).shape[1] == 3
