"""Contract test của `AppService` (issue #66). Chạy với bản giả và backend thật (#67, `FACTORIES`).

Backend thật chạy với `DummyLearner` và F1 dev dựng sẵn theo `CANDIDATE_F1` (hàm `metric` của backend được thay),
nên các số trong test chung giống bản giả; phần học thật của backend được kiểm riêng ở tests/test_app_backend.py."""
import itertools

import numpy as np
import pytest

from lab03.app import fake
from lab03.app import service as svc
from lab03.app.backend import ModerationBackend
from lab03.app.fake import CANDIDATE_F1, SAMPLE_POSTS, V0_F1_DEV, FakeAppService
from lab03.app.service import AppService, Post
from lab03.learners.dummy import DummyLearner


class ScriptedBackend(ModerationBackend):
    """Backend thật cộng `fail_next` của bản giả để chạy cùng contract test lỗi dịch vụ."""

    def __init__(self, *args, **kwargs):
        self._fail = set()
        super().__init__(*args, **kwargs)

    def fail_next(self, operation):
        self._fail.add(operation)

    def _hook(self, operation):
        if operation in self._fail:
            self._fail.discard(operation)
            raise svc.ServiceUnavailableError(f"{operation}: simulated service failure")


def real_backend(threshold, root):
    texts = [f"synthetic post number {i}" for i in range(24)]
    learner = DummyLearner(3, seed=0)
    learner.fit(texts, [i % 3 for i in range(24)], epochs=1)
    calls = itertools.count()
    metric = lambda probs, y: fake.CANDIDATE_F1[next(calls) % len(fake.CANDIDATE_F1)]  # noqa: E731
    return ScriptedBackend(learner, texts, [i % 3 for i in range(24)], V0_F1_DEV, root, epochs=1,
                           threshold=threshold, metric=metric)


FACTORIES = [pytest.param(lambda threshold, root: FakeAppService(threshold), id="fake"),
             pytest.param(real_backend, id="backend")]


@pytest.fixture(params=FACTORIES)
def make(request, tmp_path):
    counter = itertools.count()
    return lambda threshold=svc.DEFAULT_THRESHOLD: request.param(threshold, tmp_path / f"s{next(counter)}")


def _fill(s, n, prefix="p"):
    posts = [Post(f"{prefix}{i:04d}", f"synthetic post number {i}") for i in range(n)]
    s.score(posts)
    return [p.post_id for p in posts]


def _label_all(s, ids, label="WARNING"):
    for i in ids:
        s.label(i, label)


# ---------------------------------------------------------------- kiểu và mặc định
def test_protocol_labels_and_default_threshold(make):
    s = make()
    assert isinstance(s, AppService)
    assert svc.LABELS == ("CLEAN", "WARNING", "SEEDING") and s.threshold == 128 == svc.DEFAULT_THRESHOLD
    assert getattr(s, "is_fake", False) is isinstance(s, FakeAppService)  # chỉ bản giả mới có cờ này


def test_score_types_order_and_risk(make):
    s = make()
    out = s.score(list(SAMPLE_POSTS))
    assert [o.post_id for o in out] == [p.post_id for p in SAMPLE_POSTS]
    for o in out:
        assert len(o.probs) == 3 and sum(o.probs) == pytest.approx(1.0, abs=1e-9)
        assert all(0.0 <= p <= 1.0 for p in o.probs)
        assert o.risk == pytest.approx(o.probs[1] + o.probs[2], abs=1e-5)
        assert o.predicted in svc.LABELS and o.predicted == svc.LABELS[o.probs.index(max(o.probs))]
        assert o.model_version == 0 and isinstance(o.to_dict(), dict)


def test_scoring_is_deterministic(make):
    a, b = make(), make()
    assert a.score(list(SAMPLE_POSTS)) == b.score(list(SAMPLE_POSTS))


# ---------------------------------------------------------------- hàng đợi
def test_queue_sorted_by_risk_and_limit(make):
    s = make()
    s.score(list(SAMPLE_POSTS))
    q = s.queue()
    assert len(q) == len(SAMPLE_POSTS)
    assert [x.risk for x in q] == sorted((x.risk for x in q), reverse=True)
    assert s.queue(limit=2) == q[:2] and s.queue(limit=0) == []


def test_rescoring_same_post_does_not_duplicate(make):
    s = make()
    s.score(list(SAMPLE_POSTS))
    s.score(list(SAMPLE_POSTS[:2]))
    assert len(s.queue()) == len(SAMPLE_POSTS)


def test_same_id_with_different_text_is_rejected_without_side_effects(make):
    s = make()
    s.score([Post("a", "text one")])
    with pytest.raises(svc.DuplicatePostError) as e:
        s.score([Post("b", "new"), Post("a", "text two")])
    assert e.value.code == "duplicate_post"
    assert [x.post_id for x in s.queue()] == ["a"]  # "b" không được thêm một phần


# ---------------------------------------------------------------- nhãn
def test_label_removes_post_from_queue_and_counts_pending(make):
    s = make(threshold=3)
    ids = _fill(s, 4)
    r = s.label(ids[0], "SEEDING")
    assert (r.status, r.pending, r.threshold, r.ready_for_update) == ("added", 1, 3, False)
    assert ids[0] not in [x.post_id for x in s.queue()] and len(s.queue()) == 3
    _label_all(s, ids[1:3])
    assert s.label(ids[3], "CLEAN").ready_for_update is True


def test_duplicate_confirmation_same_label_is_unchanged_and_pool_does_not_grow(make):
    s = make(threshold=5)
    ids = _fill(s, 2)
    s.label(ids[0], "WARNING")
    again = s.label(ids[0], "WARNING")
    assert again.status == "unchanged" and again.pending == 1


def test_duplicate_confirmation_other_label_replaces_and_last_wins(make):
    s = make(threshold=5)
    ids = _fill(s, 2)
    s.label(ids[0], "WARNING")
    r = s.label(ids[0], "CLEAN")
    assert r.status == "replaced" and r.label == "CLEAN" and r.pending == 1


def test_label_errors_leave_state_unchanged(make):
    s = make(threshold=5)
    ids = _fill(s, 2)
    with pytest.raises(svc.InvalidLabelError) as e1:
        s.label(ids[0], "FAKE")
    with pytest.raises(svc.UnknownPostError) as e2:
        s.label("missing", "CLEAN")
    assert (e1.value.code, e2.value.code) == ("invalid_label", "unknown_post")
    assert len(s.queue()) == 2 and s.label(ids[0], "CLEAN").pending == 1


# ---------------------------------------------------------------- cập nhật
def test_update_127_then_128_labels(make):
    """Ca của #25: 127 nhãn chưa cập nhật, nhãn thứ 128 mới đủ ngưỡng."""
    s = make()
    ids = _fill(s, 128)
    _label_all(s, ids[:127])
    skipped = s.maybe_update()
    assert (skipped.status, skipped.served_version, skipped.candidate_version, skipped.n_labels_used) == ("skipped", 0, None, 0)
    assert len(s.versions()) == 1
    receipt = s.label(ids[127], "SEEDING")
    assert receipt.pending == 128 and receipt.ready_for_update
    done = s.maybe_update()
    assert done.status == "accepted" and done.n_labels_used == 128 and done.candidate_version == 1 and done.served_version == 1
    assert done.f1_dev_candidate == CANDIDATE_F1[0] and done.f1_dev_served_before == V0_F1_DEV and done.reason
    same = s.label(ids[0], "WARNING")  # nhãn cũ đã dùng cho lần cập nhật, xác nhận lại cùng nhãn: không chờ thêm
    assert (same.status, same.pending) == ("unchanged", 0)
    other = s.label(ids[0], "CLEAN")  # đổi nhãn của tin đã dùng: tin chờ cho lần cập nhật sau
    assert (other.status, other.pending) == ("replaced", 1)


def test_update_consumes_pending_and_rescoring_uses_new_version(make):
    s = make(threshold=2)
    ids = _fill(s, 3)
    _label_all(s, ids[:2])
    assert s.maybe_update().status == "accepted"
    assert s.maybe_update().status == "skipped"  # pending đã dùng hết
    assert [x.model_version for x in s.queue()] == [1]


def test_rejected_candidate_keeps_served_version_and_is_listed(make):
    s = make(threshold=1)
    ids = _fill(s, 4)
    statuses = []
    for i in ids[:3]:
        s.label(i, "WARNING")
        statuses.append(s.maybe_update())
    assert [r.status for r in statuses] == ["accepted", "accepted", "rejected"]
    rejected = statuses[2]
    assert rejected.served_version == 2 and rejected.candidate_version == 3
    assert rejected.f1_dev_candidate <= rejected.f1_dev_served_before
    vs = s.versions()
    assert [(v.version, v.accepted, v.served) for v in vs] == [(0, True, False), (1, True, False), (2, True, True), (3, False, False)]
    assert all(v.n_labels_used == 1 for v in vs[1:]) and vs[0].n_labels_used == 0


def test_equal_dev_f1_is_rejected(make, monkeypatch):
    """Nhận chỉ khi F1 dev tăng nghiêm ngặt (như S2, plan mục 1): bằng nhau thì từ chối. Chỉ áp dụng cho bản giả,
    vì F1 của ứng viên là dựng sẵn; backend thật kiểm điều này bằng fixture của nó."""
    from lab03.app import fake
    monkeypatch.setattr(fake, "CANDIDATE_F1", (V0_F1_DEV,))
    s = make(threshold=1)
    ids = _fill(s, 1)
    s.label(ids[0], "WARNING")
    r = s.maybe_update()
    assert (r.status, r.served_version, r.f1_dev_candidate, r.f1_dev_served_before) == ("rejected", 0, V0_F1_DEV, V0_F1_DEV)
    assert [(v.version, v.accepted, v.served) for v in s.versions()] == [(0, True, True), (1, False, False)]


# ---------------------------------------------------------------- phiên bản
def _three_versions(make):
    s = make(threshold=1)
    ids = _fill(s, 4)
    for i in ids[:3]:
        s.label(i, "WARNING")
        s.maybe_update()
    return s


def test_versions_have_exactly_one_served(make):
    s = _three_versions(make)
    assert sum(v.served for v in s.versions()) == 1
    assert all(isinstance(v.to_dict(), dict) for v in s.versions())


def test_rollback_restores_older_accepted_version(make):
    s = _three_versions(make)
    info = s.rollback(1)
    assert (info.version, info.served, info.accepted, info.f1_dev) == (1, True, True, CANDIDATE_F1[0])
    assert [v.version for v in s.versions() if v.served] == [1] and len(s.versions()) == 4  # lịch sử còn nguyên
    assert s.rollback(1) == info  # khôi phục đúng phiên bản đang phục vụ: không đổi gì


def test_next_candidate_is_compared_with_restored_version(make):
    s = _three_versions(make)
    s.rollback(0)
    ids = _fill(s, 2, prefix="q")
    s.label(ids[0], "CLEAN")
    r = s.maybe_update()
    assert r.f1_dev_served_before == V0_F1_DEV and r.candidate_version == 4  # số phiên bản vẫn tăng


def test_rollback_errors(make):
    s = _three_versions(make)
    with pytest.raises(svc.UnknownVersionError) as e1:
        s.rollback(99)
    with pytest.raises(svc.VersionNotRestorableError) as e2:
        s.rollback(3)  # ứng viên bị từ chối
    assert (e1.value.code, e2.value.code) == ("unknown_version", "version_not_restorable")
    assert [v.version for v in s.versions() if v.served] == [2]


# ---------------------------------------------------------------- lỗi dịch vụ
@pytest.mark.parametrize("op", ["score", "queue", "label", "maybe_update", "versions", "rollback"])
def test_service_failure_is_retryable_and_changes_nothing(make, op):
    s = make(threshold=1)
    ids = _fill(s, 2)
    s.label(ids[0], "WARNING")
    before = (s.queue(), s.versions())
    calls = {"score": lambda: s.score([Post("zz", "new post")]), "queue": s.queue, "label": lambda: s.label(ids[1], "CLEAN"),
             "maybe_update": s.maybe_update, "versions": s.versions, "rollback": lambda: s.rollback(0)}
    s.fail_next(op)
    with pytest.raises(svc.ServiceUnavailableError) as e:
        calls[op]()
    assert e.value.code == "service_unavailable"
    assert (s.queue(), s.versions()) == before
    calls[op]()  # gọi lại thành công


def test_error_codes_are_unique_and_stable():
    assert len(set(svc.ERROR_CODES)) == len(svc.ERROR_CODES) == 6
    assert set(svc.ERROR_CODES) == {"unknown_post", "invalid_label", "duplicate_post", "unknown_version",
                                    "version_not_restorable", "service_unavailable"}
    assert all(issubclass(c, svc.ServiceError) for c in (svc.UnknownPostError, svc.ServiceUnavailableError))


def test_full_flow_example(make):
    """Luồng của UI: nhập tin → sửa nhãn → cập nhật → khôi phục phiên bản."""
    s = make(threshold=2)
    s.score(list(SAMPLE_POSTS))
    top = s.queue(limit=2)
    s.label(top[0].post_id, "SEEDING")
    s.label(top[1].post_id, "WARNING")
    s.label(top[1].post_id, "CLEAN")  # sửa nhãn
    update = s.maybe_update()
    assert update.status == "accepted" and update.n_labels_used == 2
    assert s.rollback(0).served and not any(v.served for v in s.versions() if v.version != 0)
