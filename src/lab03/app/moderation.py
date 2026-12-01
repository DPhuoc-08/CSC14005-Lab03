"""Logic của giao diện kiểm duyệt (issue #68), tách khỏi Gradio để test được không cần trình duyệt.

`Moderation` chỉ gọi `AppService` (#66), nên bản giả (#66) và backend thật (#67) dùng chung đúng một luồng.
Mọi tin nhập qua form hoặc CSV đi qua `virecax.build_text()` (K5), tức cùng hàm ghép trường lúc huấn luyện.
Chuỗi hiện lên giao diện viết bằng tiếng Anh để ảnh chụp dùng thẳng trong báo cáo.
"""
from __future__ import annotations

import csv
import hashlib
import io
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Mapping, Sequence

from lab03.app.service import LABELS, AppService, Post, ScoredPost, ServiceError, UpdateResult
from lab03.data import virecax

REQUIRED_FIELDS = ("title", "body")
MAX_FIELD_CHARS = 10_000
NUMERIC_PAIRS = (("min_salary", "max_salary"), ("min_age", "max_age"))
RAW_NAMES = tuple(raw for _, raw in virecax.FIELDS)
CAPTIONS = {raw: caption for caption, raw in virecax.FIELDS}

ERROR_MESSAGES = {  # code ổn định của hợp đồng -> câu hướng dẫn cho người kiểm duyệt
    "unknown_post": "This posting has not been scored yet. Score it first, then label it.",
    "invalid_label": f"The label must be one of {', '.join(LABELS)}.",
    "duplicate_post": "A different posting already uses this post_id. Use a new post_id.",
    "unknown_version": "This version does not exist. Refresh the version list.",
    "version_not_restorable": "This candidate was rejected by the dev check and cannot be served.",
    "service_unavailable": "The service failed for a moment and nothing changed. Try the same action again.",
}

QUEUE_COLUMNS = ("post_id", "risk", "predicted", "P(CLEAN)", "P(WARNING)", "P(SEEDING)", "version", "posting")
VERSION_COLUMNS = ("version", "status", "served", "dev Macro F1", "train_sec", "labels used")
LOG_COLUMNS = ("time", "action", "kind", "detail")

# Tin TỔNG HỢP theo schema ViReCAX cho luồng minh họa; không lấy từ ViReCAX, EMSCAD hay tin thật.
DEMO_POSTINGS: tuple[dict[str, str], ...] = (
    {"title": "Nhân viên pha chế ca sáng", "job_type": "Nhà hàng - Khách sạn",
     "body": "Pha chế đồ uống, giữ quầy sạch sẽ, làm việc 8 tiếng mỗi ngày tại quán.",
     "experience": "Không yêu cầu", "benefit": "Lương tháng 13, bảo hiểm đầy đủ", "company_name": "Quán Cà Phê Mẫu",
     "location": "Quận 3, TP. Hồ Chí Minh", "vacancy": "2", "contact_type": "Toàn thời gian",
     "salary_type": "Theo tháng", "min_salary": "6000000", "max_salary": "7000000"},
    {"title": "Việc nhẹ lương cao tại nhà", "job_type": "Khác",
     "body": "Thu nhập 50 triệu mỗi tháng, không cần kinh nghiệm. Chuyển khoản phí giữ chỗ trước khi nhận việc.",
     "benefit": "Thưởng nóng mỗi ngày", "phone": "09XXXXXX01", "contact_name": "<XXX>",
     "salary_type": "Theo ngày", "min_salary": "50000000", "max_salary": "50000000"},
    {"title": "Nhân viên kho hai ca", "job_type": "Kho vận",
     "body": "Kiểm đếm hàng nhập xuất, sắp xếp kệ, phỏng vấn trực tiếp tại kho.",
     "experience": "Dưới 1 năm", "education": "Trung học phổ thông", "benefit": "Phụ cấp ca đêm, bảo hiểm",
     "company_name": "Công ty Kho Vận Mẫu", "location": "Bình Dương", "vacancy": "5",
     "contact_type": "Toàn thời gian", "salary_type": "Theo tháng", "min_salary": "7000000", "max_salary": "9000000"},
    {"title": "Tuyển gấp cộng tác viên nhận việc ngay", "job_type": "Bán hàng",
     "body": "Đóng phí đăng ký hồ sơ để được nhận việc trong hôm nay. Liên hệ qua tin nhắn riêng.",
     "phone": "09XXXXXX02", "contact_name": "<XXX>", "vacancy": "100", "salary_type": "Thỏa thuận"},
    {"title": "Kế toán tổng hợp", "job_type": "Kế toán - Kiểm toán",
     "body": "Lập báo cáo thuế, theo dõi công nợ cho công ty thương mại nhỏ.",
     "experience": "2 năm", "education": "Đại học", "certification": "Cử nhân kế toán",
     "benefit": "Nghỉ phép năm, bảo hiểm", "company_name": "Công ty Thương Mại Mẫu", "location": "Hà Nội",
     "vacancy": "1", "contact_type": "Toàn thời gian", "salary_type": "Theo tháng",
     "min_salary": "12000000", "max_salary": "15000000"},
    {"title": "Tham gia đội nhóm kinh doanh online", "job_type": "Bán hàng",
     "body": "Mời thêm ba người bạn tham gia để mở khóa lương cứng và thưởng hoa hồng nhiều tầng.",
     "benefit": "Hoa hồng không giới hạn", "contact_name": "<XXX>", "salary_type": "Hoa hồng"},
    {"title": "Giao hàng nội thành", "job_type": "Vận chuyển",
     "body": "Giao đơn trong nội thành bằng xe máy cá nhân, nhận đơn qua ứng dụng của công ty.",
     "experience": "Không yêu cầu", "benefit": "Phụ cấp xăng xe", "company_name": "Công ty Giao Nhận Mẫu",
     "location": "Đà Nẵng", "vacancy": "10", "contact_type": "Bán thời gian", "salary_type": "Theo sản phẩm",
     "min_age": "18", "max_age": "40"},
    {"title": "Trực page bán hàng tại nhà", "job_type": "Bán hàng",
     "body": "Trả lời tin nhắn khách hàng, ứng lương trước khi nạp tiền tạo tài khoản bán hàng.",
     "benefit": "Làm tại nhà", "phone": "09XXXXXX03", "salary_type": "Theo ngày",
     "min_salary": "300000", "max_salary": "500000"},
)


def error_message(error: Exception) -> str:
    """Thông báo cho người dùng; lỗi hợp đồng kèm code để đối chiếu log."""
    if isinstance(error, ServiceError):
        return f"Error `{error.code}`: {ERROR_MESSAGES.get(error.code, 'Unexpected service error.')} ({error})"
    return f"Error: {error}"


def validate_posting(fields: Mapping[str, object]) -> dict[str, str]:
    """Kiểm form; trả về trường đã bỏ khoảng trắng thừa. Ném ValueError với mọi lỗi gom một lần."""
    unknown = sorted(set(fields) - set(RAW_NAMES))
    if unknown:
        raise ValueError(f"Unknown fields: {', '.join(unknown)}")
    clean = {k: ("" if v is None else str(v)).strip() for k, v in fields.items()}
    # Kiểm trường bắt buộc SAU chuẩn hóa K5 (cùng preprocess_value mà build_text dùng): "<b></b>" là rỗng.
    problems = [f"{CAPTIONS[k]} ({k}) is required" if not clean.get(k) else
                f"{CAPTIONS[k]} ({k}) is empty after normalisation (HTML, emoji and spaces removed)"
                for k in REQUIRED_FIELDS if not virecax.preprocess_value(clean.get(k))]
    problems += [f"{CAPTIONS[k]} ({k}) is longer than {MAX_FIELD_CHARS} characters"
                 for k, v in clean.items() if len(v) > MAX_FIELD_CHARS]
    for low, high in NUMERIC_PAIRS:
        try:
            lo, hi = float(clean.get(low, "")), float(clean.get(high, ""))
        except ValueError:
            continue  # chữ như "thỏa thuận" vẫn hợp lệ; chỉ so khi cả hai là số
        if lo > hi:
            problems.append(f"{low} ({clean[low]}) is greater than {high} ({clean[high]})")
    if problems:
        raise ValueError("; ".join(problems))
    return {k: v for k, v in clean.items() if v}


def post_id_for(text: str) -> str:
    """ID theo nội dung: gửi lại đúng tin đó không tạo tin mới, khác tin thì khác ID."""
    return "post-" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]


def _preview(text: str, width: int = 120) -> str:
    return text if len(text) <= width else text[:width - 1] + "…"


@dataclass
class Moderation:
    """Trạng thái phía UI: chỉ là cache hiển thị và nhật ký; mọi dữ liệu thật nằm trong service."""

    service: AppService
    is_fake: bool = False
    log: list[tuple[str, str, str, str]] = field(default_factory=list)
    pending: int | None = None  # biết sau lần gán nhãn đầu; hợp đồng không có lệnh đọc riêng
    labelled: dict[str, str] = field(default_factory=dict)  # tin đã gán nhãn trong phiên này -> nhãn cuối
    _queue: list[ScoredPost] = field(default_factory=list)
    _known: dict[str, ScoredPost] = field(default_factory=dict)  # để xem lại và sửa nhãn tin đã rời hàng đợi

    @classmethod
    def for_service(cls, service: AppService) -> "Moderation":
        return cls(service, is_fake=bool(getattr(service, "is_fake", False)))

    # ---------------------------------------------------------------- trạng thái chung
    def _record(self, action: str, kind: str, detail: str) -> None:
        self.log.append((datetime.now().strftime("%H:%M:%S"), action, kind, detail))

    def banner(self) -> str:
        if self.is_fake:
            return ("**FAKE BACKEND.** Probabilities and dev F1 values are synthetic (hash-based) and are not "
                    "experimental results. Do not use them in the report.")
        return "**Real backend.** Scores come from the served DistilBERT-CNN version."

    def status(self) -> str:
        """Một dòng trạng thái hiện trên mọi tab; lỗi service không làm hỏng trang."""
        try:
            served = next(v for v in self.service.versions() if v.served)
        except ServiceError as error:
            return error_message(error)
        pending = "– (shown after the next label)" if self.pending is None else str(self.pending)
        return (f"Served version **v{served.version}** · dev Macro F1 **{served.f1_dev:.4f}** · "
                f"new labels in batch **{pending} / {self.service.threshold}**")

    # ---------------------------------------------------------------- chấm tin
    def score_posting(self, fields: Mapping[str, object]) -> tuple[str, dict[str, float]]:
        """Form → (mô tả kết quả, xác suất ba lớp). Lỗi trả về dạng chữ, xác suất rỗng."""
        try:
            text = virecax.build_text(validate_posting(fields))
            scored = self.service.score([Post(post_id_for(text), text)])[0]
        except (ValueError, ServiceError) as error:
            return error_message(error), {}
        self._record("score", "form", f"{scored.post_id} risk {scored.risk:.3f} by v{scored.model_version}")
        queued, _ = self._queue_state([scored.post_id])
        where = ("Open the queue to check its status." if queued is None else
                 "It is now in the queue." if queued else
                 "It already has a confirmed label, so it is not queued again.")
        return (f"Posting `{scored.post_id}` · predicted **{scored.predicted}** · risk score "
                f"P(WARNING) + P(SEEDING) = **{scored.risk:.3f}** · scored by **v{scored.model_version}**. "
                + where, dict(zip(LABELS, scored.probs)))

    def _queue_state(self, post_ids: Sequence[str]) -> tuple[int | None, int | None]:
        """(số tin đang trong hàng đợi, số tin đã có nhãn nên không vào lại); None nếu không đọc được hàng đợi.

        Hợp đồng #66: tin đã có nhãn vẫn được chấm nhưng không vào lại hàng đợi, nên phải hỏi service."""
        try:
            in_queue = {s.post_id for s in self.service.queue()}
        except ServiceError:
            return None, None
        queued = sum(pid in in_queue for pid in post_ids)
        return queued, len(post_ids) - queued

    def score_rows(self, rows: Sequence[Mapping[str, object]], source: str) -> str:
        """Chấm một lô tin (CSV hoặc tin minh họa). Kiểm hết trước, rồi gọi service một lần."""
        posts, problems = [], []
        for i, row in enumerate(rows, start=1):
            row = dict(row)
            given_id = str(row.pop("post_id", "") or "").strip()
            try:
                text = virecax.build_text(validate_posting(row))
            except ValueError as error:
                problems.append(f"row {i}: {error}")
                continue
            posts.append(Post(given_id or post_id_for(text), text))
        if problems:
            return "Nothing was scored. " + " | ".join(problems[:5]) + (" …" if len(problems) > 5 else "")
        if not posts:
            return "Error: no postings found."
        try:
            scored = self.service.score(posts)
        except ServiceError as error:
            return error_message(error)
        self._record("score", source, f"{len(scored)} postings by v{scored[0].model_version}")
        queued, labelled = self._queue_state([s.post_id for s in scored])
        status = ("Open the queue to check their status." if queued is None else
                  f"{queued} in the queue" + (f", {labelled} already labelled and not queued again." if labelled else "."))
        return f"Scored {len(scored)} postings from {source} with v{scored[0].model_version}. {status}"

    def score_csv(self, path: str | Path | None) -> str:
        if not path:
            return "Error: choose a CSV file first."
        try:
            content = Path(path).read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as error:
            return f"Error: cannot read the CSV file ({error})."
        try:
            records = [r for r in csv.reader(io.StringIO(content)) if r]  # bỏ dòng trống hoàn toàn
        except csv.Error as error:
            return f"Error: the CSV file is malformed ({error}). Nothing was scored."
        if not records:
            return "Error: the CSV file is empty."
        header, rows = [h.strip() for h in records[0]], records[1:]
        duplicated = sorted({h for h in header if header.count(h) > 1})
        if duplicated:
            return f"Error: duplicated CSV columns {', '.join(duplicated)}. Nothing was scored."
        unknown = sorted(set(header) - set(RAW_NAMES) - {"post_id"})
        if unknown:
            return ("Error: unknown CSV columns " + ", ".join(unknown) +
                    ". Use the ViReCAX raw field names (title, body, …) and an optional post_id.")
        ragged = [i for i, r in enumerate(rows, start=1) if len(r) != len(header)]
        if ragged:
            shown = ", ".join(map(str, ragged[:5])) + (" …" if len(ragged) > 5 else "")
            return (f"Error: data row(s) {shown} do not have {len(header)} cells like the header. "
                    "Nothing was scored.")
        return self.score_rows([dict(zip(header, r)) for r in rows], "CSV")

    def score_demo(self) -> str:
        return self.score_rows(DEMO_POSTINGS, "synthetic demo postings")

    # ---------------------------------------------------------------- hàng đợi và nhãn
    def queue_rows(self) -> tuple[list[list], str]:
        """Bảng hàng đợi theo rủi ro giảm dần, kèm lời nhắn (rỗng hoặc lỗi)."""
        try:
            self._queue = self.service.queue()
        except ServiceError as error:
            return [], error_message(error)
        self._known.update((s.post_id, s) for s in self._queue)
        rows = [[s.post_id, round(s.risk, 4), s.predicted, *(round(p, 4) for p in s.probs),
                 f"v{s.model_version}", _preview(s.text)] for s in self._queue]
        return rows, ("" if rows else "The queue is empty. Score postings on the Score tab.")

    def queue_ids(self) -> list[str]:
        return [s.post_id for s in self._queue]

    def choices(self) -> list[tuple[str, str]]:
        """Ô chọn tin: hàng đợi theo rủi ro, rồi các tin đã gán nhãn trong phiên (để sửa nhãn)."""
        done = [(f"{pid} (labelled {lab})", pid) for pid, lab in reversed(self.labelled.items())]
        return [(pid, pid) for pid in self.queue_ids()] + done

    def describe(self, post_id: str | None) -> tuple[str, str | None]:
        """Chi tiết một tin trong hàng đợi và nhãn gợi ý (= nhãn dự đoán) để xác nhận nhanh."""
        item = self._known.get(post_id) if post_id else None
        if item is None:
            return "Select a posting from the queue.", None
        probs = " · ".join(f"{name} {p:.3f}" for name, p in zip(LABELS, item.probs))
        current = self.labelled.get(item.post_id)
        state = f"confirmed label **{current}** (choose another label to correct it)" if current else "in the queue"
        return (f"**{item.post_id}** · {state} · risk {item.risk:.3f} · {probs} · scored by v{item.model_version}"
                f"\n\n{item.text}", current or item.predicted)

    def label(self, post_id: str | None, label: str | None) -> str:
        """Ghi nhãn; đủ lô thì chạy cập nhật S2 ngay (use case bước 5, #62)."""
        if not post_id:
            return "Error: select a posting first."
        try:
            receipt = self.service.label(post_id, label or "")
        except ServiceError as error:
            return error_message(error)
        self.pending = receipt.pending
        self.labelled.pop(post_id, None)
        self.labelled[post_id] = receipt.label  # đưa xuống cuối = mới nhất
        self._record("label", receipt.status, f"{post_id} = {receipt.label}")
        counted = {"added": "counted as a new label", "replaced": "replaced the previous label",
                   "unchanged": "same label as before, not counted again"}[receipt.status]
        message = (f"Saved **{receipt.label}** for `{post_id}` ({counted}). "
                   f"Batch progress {receipt.pending} / {receipt.threshold}.")
        if receipt.ready_for_update:
            message += "\n\n" + self.update()
        return message

    def update(self) -> str:
        try:
            result = self.service.maybe_update()
        except ServiceError as error:
            return error_message(error) + " Labels are kept; use Run S2 update on the Versions tab to retry."
        if result.status != "skipped":
            self.pending = 0
            self._record("S2 update", "automatic", _update_detail(result))
        served = ("stays" if result.status != "accepted" else "is now") + f" v{result.served_version}"
        return f"S2 update **{result.status}**: {result.reason}. Served version {served}."

    # ---------------------------------------------------------------- phiên bản
    def version_rows(self) -> tuple[list[list], list[int], str]:
        """Bảng phiên bản, danh sách phiên bản khôi phục được, lời nhắn lỗi."""
        try:
            versions = self.service.versions()
        except ServiceError as error:
            return [], [], error_message(error)
        rows = [[f"v{v.version}", "accepted" if v.accepted else "rejected", "yes" if v.served else "",
                 round(v.f1_dev, 4), round(v.train_sec, 2), v.n_labels_used] for v in versions]
        return rows, [v.version for v in versions if v.accepted and not v.served], ""

    def rollback(self, version: int | str | None) -> str:
        if version in (None, ""):
            return "Error: choose a version to restore."
        try:
            before = next(v.version for v in self.service.versions() if v.served)
            restored = self.service.rollback(int(str(version).lstrip("v")))
        except (ValueError, ServiceError) as error:
            return error_message(error)
        self._record("rollback", "manual", f"v{before} -> v{restored.version}")
        return (f"Rolled back from v{before} to **v{restored.version}** (manual action, logged separately from "
                "S2 decisions). New postings are scored by this version; the version column of the queue "
                "shows which version scored each posting.")

    def log_rows(self) -> list[list[str]]:
        return [list(entry) for entry in reversed(self.log)]


def _update_detail(result: UpdateResult) -> str:
    return (f"candidate v{result.candidate_version} on {result.n_labels_used} labels: dev F1 "
            f"{result.f1_dev_candidate:.4f} vs served {result.f1_dev_served_before:.4f} -> {result.status}")
