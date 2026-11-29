"""Hợp đồng `AppService` giữa backend (#67), giao diện (#68) và kiểm thử (#69). Issue #66.

Đây là NƠI DUY NHẤT định nghĩa kiểu dữ liệu, hành vi và mã lỗi. Backend thật và bản giả (`fake.py`)
cùng thực hiện `AppService`; giao diện chỉ gọi qua giao diện này, nên đổi bản giả sang backend thật
không đổi mã giao diện. Không sửa `contracts.py`.

Luồng: `score` đưa tin vào hàng đợi → `queue` đọc hàng đợi theo rủi ro → `label` xác nhận nhãn
→ `maybe_update` huấn luyện phiên bản ứng viên khi đủ nhãn → `versions` / `rollback` quản lý phiên bản.

Quy ước hành vi (contract test ở tests/test_app_service.py kiểm từng điều):

- Nhãn: `LABELS = ("CLEAN", "WARNING", "SEEDING")`; chỉ số 0, 1, 2 như `labels.json` của ViReCAX.
  Rủi ro = P(WARNING) + P(SEEDING) = 1 − P(CLEAN).
- `score(posts)`: trả `ScoredPost` đúng thứ tự đầu vào. Tin mới vào hàng đợi. Cùng `post_id` chấm lại
  thì cập nhật điểm, không nhân đôi trong hàng đợi. Tin đã có nhãn vẫn được chấm nhưng không vào lại
  hàng đợi. Cùng `post_id` mà khác `text` là lỗi `DuplicatePostError`.
- `queue(limit)`: tin chưa có nhãn, rủi ro giảm dần, hòa thì theo `post_id`.
- `label(post_id, label)`: tin rời hàng đợi. Xác nhận lại cùng tin: cùng nhãn → `unchanged`; khác nhãn
  → `replaced` (nhãn cuối thắng). Mỗi tin tối đa một nhãn, nên `pending` đếm số tin khác nhau.
  `pending` là số tin có nhãn mà chưa dùng cho lần cập nhật nào. Tin đã dùng cho một lần cập nhật:
  xác nhận lại cùng nhãn → `unchanged`, không vào lại `pending`; đổi nhãn → `replaced`, tin vào lại `pending`.
- `maybe_update()`: `pending < threshold` (mặc định 128) → `skipped`, không đổi phiên bản.
  Đủ nhãn → huấn luyện một ứng viên với đúng các nhãn đang chờ, rồi so với phiên bản đang phục vụ trên dev:
  chấp nhận chỉ khi F1 dev của ứng viên LỚN HƠN NGHIÊM NGẶT F1 dev đang phục vụ (`accepted`; bằng nhau thì
  `rejected`, như S2 trong `strategies/s1_s3.py`), ngược lại `rejected` (phiên bản
  đang phục vụ giữ nguyên). Cả hai trường hợp đều dùng hết `pending` (như một lô S2) và ghi một dòng vào
  `versions()`.
- `versions()`: mọi phiên bản theo thứ tự tăng dần, gồm v0, ứng viên bị từ chối (`accepted=False`) và
  ứng viên được nhận; đúng một phiên bản có `served=True`.
- `rollback(version)`: chỉ phiên bản `accepted`. Đặt phiên bản đó thành phiên bản phục vụ; lịch sử giữ nguyên
  và số phiên bản kế tiếp vẫn tăng. Phiên bản không tồn tại → `UnknownVersionError`; ứng viên bị từ chối →
  `VersionNotRestorableError`. Khôi phục đúng phiên bản đang phục vụ là hợp lệ và không đổi gì.
- Lỗi dịch vụ (mô hình lỗi, hết bộ nhớ, đang cập nhật): `ServiceUnavailableError`; trạng thái không đổi
  (không mất nhãn, không đổi phiên bản) để gọi lại được.
- Backend không đọc nhãn test, và `UpdateResult` chỉ báo F1 dev.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal, Protocol, Sequence, runtime_checkable

LABELS: tuple[str, str, str] = ("CLEAN", "WARNING", "SEEDING")
DEFAULT_THRESHOLD = 128

LabelStatus = Literal["added", "unchanged", "replaced"]
UpdateStatus = Literal["skipped", "accepted", "rejected"]


# ---------------------------------------------------------------- kiểu dữ liệu
@dataclass(frozen=True)
class Post:
    """Tin đầu vào. `text` theo lược đồ của app (cùng định dạng văn bản mà mô hình nhận)."""

    post_id: str
    text: str


@dataclass(frozen=True)
class ScoredPost:
    post_id: str
    text: str
    probs: tuple[float, float, float]  # theo thứ tự LABELS, cộng lại bằng 1
    risk: float                        # 1 − probs[0]
    predicted: str                     # thuộc LABELS; nhãn có xác suất lớn nhất, hòa thì chỉ số nhỏ hơn
    model_version: int                 # phiên bản phục vụ lúc chấm

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class LabelReceipt:
    post_id: str
    label: str
    status: LabelStatus
    pending: int            # số tin có nhãn đang chờ cập nhật sau lần gọi này
    threshold: int
    ready_for_update: bool  # pending >= threshold

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class VersionInfo:
    version: int
    accepted: bool
    served: bool
    f1_dev: float
    train_sec: float
    n_labels_used: int  # số nhãn dùng để huấn luyện; 0 cho v0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class UpdateResult:
    status: UpdateStatus
    served_version: int              # phiên bản phục vụ sau lần gọi
    candidate_version: int | None    # None khi `skipped`
    n_labels_used: int               # 0 khi `skipped`
    f1_dev_candidate: float | None
    f1_dev_served_before: float | None
    train_sec: float | None
    reason: str                      # giải thích ngắn, hiển thị được trên UI

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- lỗi
class ServiceError(Exception):
    """Gốc của mọi lỗi hợp đồng. `code` là chuỗi ổn định để UI chọn thông báo."""

    code = "service_error"

    def __init__(self, message: str = "") -> None:
        super().__init__(message or self.code)


class UnknownPostError(ServiceError):
    code = "unknown_post"          # label() cho tin chưa từng được score()


class InvalidLabelError(ServiceError):
    code = "invalid_label"         # nhãn không thuộc LABELS


class DuplicatePostError(ServiceError):
    code = "duplicate_post"        # cùng post_id nhưng khác text


class UnknownVersionError(ServiceError):
    code = "unknown_version"


class VersionNotRestorableError(ServiceError):
    code = "version_not_restorable"  # ứng viên đã bị từ chối


class ServiceUnavailableError(ServiceError):
    code = "service_unavailable"   # lỗi tạm thời; trạng thái không đổi, gọi lại được


ERROR_CODES = tuple(c.code for c in (UnknownPostError, InvalidLabelError, DuplicatePostError, UnknownVersionError,
                                      VersionNotRestorableError, ServiceUnavailableError))


# ---------------------------------------------------------------- giao diện
@runtime_checkable
class AppService(Protocol):
    """Giao diện duy nhất mà UI và kiểm thử đầu cuối dùng. Quy ước hành vi ở docstring của module."""

    threshold: int

    def score(self, posts: Sequence[Post]) -> list[ScoredPost]: ...

    def queue(self, limit: int | None = None) -> list[ScoredPost]: ...

    def label(self, post_id: str, label: str) -> LabelReceipt: ...

    def maybe_update(self) -> UpdateResult: ...

    def versions(self) -> list[VersionInfo]: ...

    def rollback(self, version: int) -> VersionInfo: ...
