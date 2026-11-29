"""BẢN GIẢ của `AppService` (issue #66): tất định, không có mô hình thật, không đọc dữ liệu hay nhãn test.

Dành cho giao diện (#68) mô phỏng luồng nhập tin → sửa nhãn → cập nhật → khôi phục phiên bản và cho contract test.
Mọi số ở đây là dựng sẵn, KHÔNG phải kết quả thực nghiệm: `FakeAppService.is_fake` là True và không được
đưa vào bảng hay hình của báo cáo. Backend thật (#67) thay bằng cách thực hiện cùng `AppService`.

Điểm giả: xác suất từ SHA-256 của văn bản, F1 dev của các ứng viên lấy từ dãy `CANDIDATE_F1` (lần thứ 3 bị
từ chối), thời gian huấn luyện cố định theo số nhãn. Cùng chuỗi lời gọi cho cùng kết quả.
"""
from __future__ import annotations

import hashlib
import math
from typing import Sequence

from lab03.app.service import (DEFAULT_THRESHOLD, LABELS, DuplicatePostError, InvalidLabelError, LabelReceipt, Post,
                               ScoredPost, ServiceUnavailableError, UnknownPostError, UnknownVersionError,
                               UpdateResult, VersionInfo, VersionNotRestorableError)

V0_F1_DEV = 0.60
CANDIDATE_F1 = (0.64, 0.68, 0.62, 0.71, 0.70, 0.73)  # lần cập nhật thứ 3 (0,62 < 0,68) bị từ chối
OPERATIONS = ("score", "queue", "label", "maybe_update", "versions", "rollback")

SAMPLE_POSTS: tuple[Post, ...] = (  # tin tổng hợp, không lấy từ ViReCAX hay EMSCAD
    Post("demo-001", "Barista needed, 8 hours a day, salary listed, contact the shop manager."),
    Post("demo-002", "Earn 50 million a month from home, no experience, transfer a deposit first."),
    Post("demo-003", "Warehouse assistant, two shifts, insurance included, interview on site."),
    Post("demo-004", "Urgent: pay a registration fee to get your job offer today."),
    Post("demo-005", "Accountant for a small trading company, bachelor degree, 2 years of experience."),
    Post("demo-006", "Join our team and recruit three friends to unlock your salary bonus."),
)


def _probs(text: str, served_version: int) -> tuple[float, float, float]:
    digest = hashlib.sha256(f"{served_version}|{text}".encode("utf-8")).digest()
    logits = [digest[i] / 255.0 * 4.0 for i in range(3)]
    exp = [math.exp(x) for x in logits]
    total = sum(exp)
    p = [round(e / total, 6) for e in exp]
    p[0] = round(1.0 - p[1] - p[2], 6)  # cộng đúng bằng 1 sau khi làm tròn
    return p[0], p[1], p[2]


class FakeAppService:
    """Cài đặt trong bộ nhớ. Tham số `threshold` mặc định 128 như hợp đồng; test nhỏ có thể đặt thấp hơn."""

    is_fake = True

    def __init__(self, threshold: int = DEFAULT_THRESHOLD) -> None:
        if threshold < 1:
            raise ValueError("threshold must be >= 1")
        self.threshold = threshold
        self._texts: dict[str, str] = {}
        self._labels: dict[str, str] = {}      # post_id -> nhãn hiện tại
        self._pending: set[str] = set()        # post_id có nhãn chưa dùng cho lần cập nhật nào
        self._versions: list[VersionInfo] = [VersionInfo(0, True, True, V0_F1_DEV, 0.0, 0)]
        self._attempts = 0
        self._fail: set[str] = set()

    # ---- hỗ trợ UI/test
    def fail_next(self, operation: str) -> None:
        """Lần gọi kế tiếp của `operation` ném ServiceUnavailableError (trạng thái không đổi), rồi trở lại bình thường."""
        if operation not in OPERATIONS:
            raise ValueError(f"unknown operation {operation!r}")
        self._fail.add(operation)

    def _check_failure(self, operation: str) -> None:
        if operation in self._fail:
            self._fail.discard(operation)
            raise ServiceUnavailableError(f"{operation}: simulated service failure")

    # ---- hợp đồng
    def _served(self) -> VersionInfo:
        return next(v for v in self._versions if v.served)

    def _scored(self, post_id: str) -> ScoredPost:
        text, version = self._texts[post_id], self._served().version
        probs = _probs(text, version)
        best = max(range(3), key=lambda i: (probs[i], -i))
        return ScoredPost(post_id, text, probs, round(1.0 - probs[0], 6), LABELS[best], version)

    def score(self, posts: Sequence[Post]) -> list[ScoredPost]:
        self._check_failure("score")
        for p in posts:  # kiểm hết trước khi đổi trạng thái
            if self._texts.get(p.post_id, p.text) != p.text:
                raise DuplicatePostError(f"{p.post_id}: same id with different text")
        for p in posts:
            self._texts[p.post_id] = p.text
        return [self._scored(p.post_id) for p in posts]

    def queue(self, limit: int | None = None) -> list[ScoredPost]:
        self._check_failure("queue")
        items = [self._scored(i) for i in self._texts if i not in self._labels]
        items.sort(key=lambda s: (-s.risk, s.post_id))
        return items if limit is None else items[:max(limit, 0)]

    def label(self, post_id: str, label: str) -> LabelReceipt:
        self._check_failure("label")
        if label not in LABELS:
            raise InvalidLabelError(f"{label!r} is not one of {LABELS}")
        if post_id not in self._texts:
            raise UnknownPostError(post_id)
        previous = self._labels.get(post_id)
        if previous is None:
            status = "added"
        elif previous == label:
            status = "unchanged"
        else:
            status = "replaced"
        self._labels[post_id] = label
        if status != "unchanged":
            self._pending.add(post_id)
        return LabelReceipt(post_id, label, status, len(self._pending), self.threshold,
                            len(self._pending) >= self.threshold)

    def maybe_update(self) -> UpdateResult:
        self._check_failure("maybe_update")
        served = self._served()
        n = len(self._pending)
        if n < self.threshold:
            return UpdateResult("skipped", served.version, None, 0, None, None, None,
                                f"{n} of {self.threshold} labels; nothing to train")
        f1 = CANDIDATE_F1[self._attempts % len(CANDIDATE_F1)]
        self._attempts += 1
        train_sec = round(0.5 + 0.01 * n, 2)
        accepted = f1 > served.f1_dev
        version = self._versions[-1].version + 1
        self._pending.clear()
        if accepted:
            self._versions = [VersionInfo(v.version, v.accepted, False, v.f1_dev, v.train_sec, v.n_labels_used)
                              for v in self._versions]
        self._versions.append(VersionInfo(version, accepted, accepted, f1, train_sec, n))
        serving = version if accepted else served.version
        reason = ("dev check passed: candidate F1 %.2f > served F1 %.2f" if accepted
                  else "dev check failed: candidate F1 %.2f is not above served F1 %.2f") % (f1, served.f1_dev)
        return UpdateResult("accepted" if accepted else "rejected", serving, version, n, f1, served.f1_dev,
                            train_sec, reason)

    def versions(self) -> list[VersionInfo]:
        self._check_failure("versions")
        return list(self._versions)

    def rollback(self, version: int) -> VersionInfo:
        self._check_failure("rollback")
        target = next((v for v in self._versions if v.version == version), None)
        if target is None:
            raise UnknownVersionError(str(version))
        if not target.accepted:
            raise VersionNotRestorableError(f"version {version} was rejected by the dev check")
        self._versions = [VersionInfo(v.version, v.accepted, v.version == version, v.f1_dev, v.train_sec,
                                      v.n_labels_used) for v in self._versions]
        return next(v for v in self._versions if v.version == version)
