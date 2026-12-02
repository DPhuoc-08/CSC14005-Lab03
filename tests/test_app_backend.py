"""Test riêng của backend thật (#67) bằng DummyLearner và dữ liệu giả: lưu bền, restart, rollback, lỗi.

Các hành vi của hợp đồng #66 đã được kiểm trong tests/test_app_service.py (factory `backend`)."""
import json

import numpy as np
import pytest

from lab03.app import service as svc
from lab03.app.backend import BackendError, ModerationBackend
from lab03.app.service import Post
from lab03.learners.dummy import DummyLearner

TEXTS = [f"synthetic post number {i} luong cao" if i % 2 else f"synthetic post number {i} dat coc" for i in range(24)]
LABELS = [i % 3 for i in range(24)]


def fresh_learner():
    learner = DummyLearner(3, seed=0)
    learner.fit(TEXTS, LABELS, epochs=1)
    return learner


def build(root, threshold=2, metric=None, learner=None, identity="id0"):
    kwargs = {} if metric is None else {"metric": metric}
    return ModerationBackend(learner or fresh_learner(), TEXTS, LABELS, 0.5, root, epochs=1, threshold=threshold,
                             identity=identity, **kwargs)


def constant(values):
    it = iter(values)
    return lambda probs, y: next(it)


def label_n(s, n, prefix="p", label="WARNING"):
    posts = [Post(f"{prefix}{i}", f"synthetic post number {i} tuyen gap") for i in range(n)]
    s.score(posts)
    for p in posts:
        s.label(p.post_id, label)
    return posts


def test_accepted_update_survives_restart(tmp_path):
    s = build(tmp_path, metric=constant([0.9]))
    label_n(s, 2)
    s.score([Post("q", "synthetic post number 9 tuyen gap")])
    assert s.maybe_update().status == "accepted"
    before = (s.versions(), s.queue())
    again = build(tmp_path)  # learner mới (v0), trạng thái nạp từ app_state
    assert again.versions() == before[0] and again.queue() == before[1]
    assert [v.version for v in again.versions() if v.served] == [1]
    assert again.queue()[0].model_version == 1


def test_pending_labels_survive_restart_and_trigger_update(tmp_path):
    s = build(tmp_path, threshold=3, metric=constant([0.9]))
    label_n(s, 2)
    again = build(tmp_path, threshold=3, metric=constant([0.9]))
    assert again.maybe_update().status == "skipped"
    again.score([Post("x", "one more post")])
    assert again.label("x", "CLEAN").pending == 3
    assert again.maybe_update().status == "accepted"


def test_rejected_candidate_does_not_change_served_scores(tmp_path):
    s = build(tmp_path, metric=constant([0.2]))
    s.score([Post("q", "synthetic post number 5 luong cao")])
    before = s.queue()
    label_n(s, 2, prefix="t", label="SEEDING")
    r = s.maybe_update()
    assert (r.status, r.served_version, r.candidate_version) == ("rejected", 0, 1)
    assert s.queue() == before  # cùng trọng số v0, cùng điểm
    assert [(v.version, v.accepted, v.served) for v in s.versions()] == [(0, True, True), (1, False, False)]
    assert not (tmp_path / "weights" / "v1.pkl").exists()  # bản bị từ chối không lưu trọng số


def test_rollback_restores_weights_and_survives_restart(tmp_path):
    s = build(tmp_path, metric=constant([0.7, 0.8]))
    s.score([Post("q", "synthetic post number 5 luong cao")])
    v0_score = s.queue()[0].probs
    label_n(s, 2, prefix="a", label="SEEDING")
    s.maybe_update()
    label_n(s, 2, prefix="b", label="SEEDING")
    s.maybe_update()
    assert s.queue()[0].model_version == 2 and s.queue()[0].probs != v0_score
    s.rollback(0)
    assert s.queue()[0].probs == v0_score
    assert build(tmp_path).queue()[0].probs == v0_score  # restart giữ đúng bản đã khôi phục
    assert [v.version for v in build(tmp_path).versions() if v.served] == [0]


def test_tie_with_served_f1_is_rejected(tmp_path):
    s = build(tmp_path, metric=constant([0.5]))  # v0_f1 = 0.5
    label_n(s, 2)
    assert s.maybe_update().status == "rejected"


def test_training_failure_keeps_labels_and_weights_and_is_retryable(tmp_path):
    learner = fresh_learner()
    s = build(tmp_path, learner=learner, metric=constant([0.9]))
    posts = label_n(s, 2)
    probs_before = learner.predict_proba(["synthetic post number 3 luong cao"])
    original_fit = learner.fit
    learner.fit = lambda *a, **k: (original_fit(*a, **k), (_ for _ in ()).throw(MemoryError("boom")))
    with pytest.raises(svc.ServiceUnavailableError):
        s.maybe_update()
    assert [v.version for v in s.versions()] == [0]
    assert np.array_equal(learner.predict_proba(["synthetic post number 3 luong cao"]), probs_before)
    assert s.label(posts[0].post_id, "WARNING").pending == 2  # nhãn không mất
    learner.fit = original_fit
    assert s.maybe_update().status == "accepted"


def test_save_failure_reverts_state(tmp_path, monkeypatch):
    s = build(tmp_path, metric=constant([0.9, 0.9]))  # một giá trị cho lần lỗi, một cho lần gọi lại
    label_n(s, 2)
    monkeypatch.setattr(s, "_save_state", lambda: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(svc.ServiceUnavailableError):
        s.maybe_update()
    monkeypatch.undo()
    assert [v.version for v in s.versions()] == [0]
    assert s.maybe_update().status == "accepted"


def test_relabel_does_not_duplicate_samples(tmp_path):
    s = build(tmp_path, threshold=2)
    posts = label_n(s, 2)
    s.label(posts[0].post_id, "CLEAN")  # nhãn sửa lại: thay, không thêm mẫu
    assert s.label(posts[0].post_id, "CLEAN").pending == 2
    assert s.maybe_update().n_labels_used == 2


def test_state_of_other_checkpoint_is_refused(tmp_path):
    build(tmp_path, identity="a")
    with pytest.raises(BackendError):
        build(tmp_path, identity="b")


def test_corrupt_weights_are_detected(tmp_path):
    build(tmp_path)
    (tmp_path / "weights" / "v0.pkl").write_bytes(b"tampered")
    with pytest.raises(BackendError):
        build(tmp_path)


def test_corrupt_state_file_is_reported(tmp_path):
    build(tmp_path)
    (tmp_path / "state.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(BackendError):
        build(tmp_path)


def test_real_metric_runs_on_dev_without_script(tmp_path):
    s = build(tmp_path)  # metric thật: Macro F1 trên dev
    label_n(s, 2)
    r = s.maybe_update()
    assert r.status in ("accepted", "rejected") and 0.0 <= r.f1_dev_candidate <= 1.0
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert state["pending"] == [] and len(state["versions"]) == 2


def test_concurrent_label_and_update_stay_consistent(tmp_path):
    import threading

    s = build(tmp_path, threshold=4, metric=constant([0.9] * 10))
    posts = [Post(f"c{i}", f"synthetic post number {i} tuyen gap") for i in range(12)]
    s.score(posts)
    errors = []

    def labeller(chunk):
        try:
            for p in chunk:
                s.label(p.post_id, "WARNING")
                s.maybe_update()
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=labeller, args=(posts[i::2],)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not any(t.is_alive() for t in threads) and not errors
    used = sum(v.n_labels_used for v in s.versions())
    pending = s.label(posts[0].post_id, "WARNING").pending
    # mỗi nhãn được dùng đúng một lần hoặc đang chờ. Số nhãn mỗi lần cập nhật là TẤT CẢ `pending` lúc gọi (>= 4,
    # có thể 5 hay 6 khi luồng kia vừa gán thêm), nên không đòi bội của 4.
    assert used + pending == 12
    assert all(v.n_labels_used >= 4 for v in s.versions()[1:])
    assert sum(v.served for v in s.versions()) == 1


def test_tensor_weights_round_trip_with_weights_only(tmp_path):
    torch = pytest.importorskip("torch")
    from lab03.app import backend

    state = {"w": torch.arange(6, dtype=torch.float32).reshape(2, 3), "b": torch.zeros(3)}
    data = backend._dump(state)
    assert data[:1] == b"T"
    back = backend._load(data)
    assert all(torch.equal(state[k], back[k]) for k in state)
