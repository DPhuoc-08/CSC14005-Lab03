"""Test C2 (#69): recall theo rủi ro và theo thứ tự đến, paired bootstrap. Dữ liệu giả, không đọc file."""
import numpy as np
import pytest

from lab03.eval import triage


def test_recall_by_hand():
    abnormal = np.array([0, 0, 1, 0, 1, 0, 0, 0, 0, 1], dtype=bool)  # 3 tin bất thường
    score = np.array([.1, .2, .9, .3, .8, .1, .2, .1, .1, .7])
    assert triage.recall_at_k(abnormal, score, 0.30) == pytest.approx(1.0)      # top 3 là cả ba tin
    assert triage.recall_at_k(abnormal, score, 0.10) == pytest.approx(1 / 3)
    assert triage.arrival_recall_at_k(abnormal, 0.30) == pytest.approx(1 / 3)   # 3 tin đầu có đúng một
    assert triage.arrival_recall_at_k(abnormal, 1.0) == pytest.approx(1.0)


def test_ties_keep_arrival_order_and_ceil():
    abnormal = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=bool)
    score = np.zeros(10)  # hòa hết: đọc theo thứ tự đến
    assert triage.recall_at_k(abnormal, score, 0.10) == pytest.approx(1.0)
    assert triage.recall_at_k(abnormal, score[::-1].copy(), 0.05) == pytest.approx(1.0)  # ceil(0.5) = 1 tin
    with pytest.raises(ValueError):
        triage.recall_at_k(abnormal, score, 0.0)


def test_risk_score_and_abnormal_classes():
    probs = np.array([[.2, .3, .5], [.9, .05, .05]])
    assert triage.risk_score(probs, "virecax") == pytest.approx([.8, .1])
    assert triage.risk_score(probs[:, :2], "emscad") == pytest.approx([.3, .05])
    assert list(triage.abnormal_mask(np.array([0, 1, 2]), "virecax")) == [False, True, True]
    assert list(triage.abnormal_mask(np.array([0, 1]), "emscad")) == [False, True]


def _synthetic(seed=0, n=400, signal=2.0):
    rng = np.random.default_rng(seed)
    ab = rng.random(n) < 0.25
    return ab, [rng.normal(size=n) + signal * ab for _ in range(3)]


def test_compare_good_ranker_beats_arrival():
    ab, scores = _synthetic()
    res = triage.triage_compare(ab, scores, n_boot=300)
    assert res["B"] == 300 and res["n_abnormal"] == int(ab.sum())
    for k in triage.DEFAULT_KS:
        assert res[k]["diff"]["ci_low"] > 0, k
        assert res[k]["risk"]["mean"] > res[k]["arrival"]["mean"]
        assert res[k]["diff"]["mean"] == pytest.approx(res[k]["risk"]["mean"] - res[k]["arrival"]["mean"])
        assert res[k]["diff"]["ci_low"] <= res[k]["diff"]["mean"] <= res[k]["diff"]["ci_high"]


def test_compare_random_ranker_ci_contains_zero_and_is_reproducible():
    ab, scores = _synthetic(signal=0.0)
    a = triage.triage_compare(ab, scores, n_boot=300, seed=3)
    b = triage.triage_compare(ab, scores, n_boot=300, seed=3)
    assert a == b
    assert all(a[k]["diff"]["ci_low"] <= 0 <= a[k]["diff"]["ci_high"] for k in triage.DEFAULT_KS)


def test_compare_matches_point_estimate_of_single_functions():
    ab, scores = _synthetic(seed=2)
    res = triage.triage_compare(ab, scores, ks=(0.2,), n_boot=20)
    expect = np.mean([triage.recall_at_k(ab, s, 0.2) for s in scores])
    assert res[0.2]["risk"]["mean"] == pytest.approx(expect)
    assert res[0.2]["arrival"]["mean"] == pytest.approx(triage.arrival_recall_at_k(ab, 0.2))


def test_compare_input_errors():
    ab, scores = _synthetic(n=50)
    with pytest.raises(ValueError, match="differ in length"):
        triage.triage_compare(ab, [scores[0][:10]], n_boot=5)
    with pytest.raises(ValueError, match="no abnormal"):
        triage.triage_compare(np.zeros(50, dtype=bool), scores, n_boot=5)
    with pytest.raises(ValueError, match="at least one seed"):
        triage.triage_compare(ab, [], n_boot=5)
