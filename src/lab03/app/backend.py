"""Backend thật của `AppService` (issue #67, L-O2-dev · Khang).

    from lab03.app.backend import create_service
    service = create_service(Path("checkpoints/virecax-distilbert-cnn-s0"))   # AppService; UI gọi đúng hàm này

Hợp đồng hành vi nằm ở `app/service.py` (#66). File này chỉ làm ba việc:
1. chấm tin bằng learner đang phục vụ (đầu CNN trên vector cache hoặc vector mã hóa mới, #65/#73);
2. cập nhật theo đúng một lô S2: đủ `threshold` nhãn → `strategies.s1_s3.update_batch` (cùng hàm với runner),
   chỉ nhận khi F1 dev LỚN HƠN NGHIÊM NGẶT bản đang phục vụ, ngược lại khôi phục bản đang phục vụ;
3. lưu bền mọi thứ trong `app_state/<mã trọng số v0>/` để khởi động lại không mất gì.

Lưu trữ: `state.json` (tin, xác suất, nhãn, hàng chờ, bảng phiên bản; ghi tạm rồi `os.replace`) và
`weights/v<k>.pkl` cho mỗi phiên bản ĐƯỢC NHẬN (có SHA-256 trong `state.json`). Trọng số được ghi trước,
`state.json` sau cùng, nên một lần ghi dở không làm hỏng trạng thái cũ. Thư mục nằm ngoài Git.
Nhãn test không bao giờ được đọc: dev lấy từ `Splits.load(...).dev`, test không dùng.

Lỗi trong `score`/`label`/`maybe_update`/`rollback` (mô hình lỗi, đĩa đầy...) khôi phục đúng trạng thái trước
lời gọi (kể cả trọng số trong learner) rồi ném `ServiceUnavailableError`, nên gọi lại được.
Optimizer của learner không được lưu: sau khi khởi động lại, Adam bắt đầu mới (như `load_checkpoint`).
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import threading
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from lab03 import contracts
from lab03.app.service import (DEFAULT_THRESHOLD, LABELS, DuplicatePostError, InvalidLabelError, LabelReceipt, Post,
                               ScoredPost, ServiceUnavailableError, UnknownPostError, UnknownVersionError,
                               UpdateResult, VersionInfo, VersionNotRestorableError)
from lab03.strategies.common import dev_macro_f1
from lab03.strategies.s1_s3 import update_batch

STATE_SCHEMA = 1
STATE_FILE = "state.json"
WEIGHTS_DIR = "weights"
DEFAULT_STATE_DIR = contracts.ROOT / "app_state"
DATASET = "virecax"


class BackendError(RuntimeError):
    """Không khởi động được backend (state hỏng, sai checkpoint...). UI hiện thông báo và thoát."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_tensor_state(state: Any) -> bool:
    """True khi `state` là dict chỉ chứa tensor torch (đầu CNN của TransformerLearner)."""
    try:
        import torch
    except ImportError:
        return False
    return isinstance(state, dict) and bool(state) and all(isinstance(v, torch.Tensor) for v in state.values())


def _dump(state: Any) -> bytes:
    """Ưu tiên `torch.save` (nạp lại bằng `weights_only=True`, không chạy mã). Chỉ DummyLearner (CPU, test) dùng pickle."""
    if _is_tensor_state(state):
        import io

        import torch
        buffer = io.BytesIO()
        torch.save(state, buffer)
        return b"T" + buffer.getvalue()
    return b"P" + pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL)


def _load(data: bytes) -> Any:
    if data[:1] == b"T":
        import io

        import torch
        return torch.load(io.BytesIO(data[1:]), map_location="cpu", weights_only=True)
    if data[:1] == b"P":
        return pickle.loads(data[1:])  # chỉ file do backend ghi trong app_state/, đã đối chiếu SHA-256 trước khi nạp
    raise BackendError("Unknown weights format")


class ModerationBackend:
    """`AppService` thật. Mọi phụ thuộc nặng (learner, dev) được truyền vào nên test chạy được bằng DummyLearner."""

    def __init__(self, learner, dev_texts: Sequence[str], dev_labels: Sequence[int], v0_f1: float,
                 state_dir: str | Path, *, epochs: int = 1, threshold: int = DEFAULT_THRESHOLD,
                 metric: Callable[[np.ndarray, np.ndarray], float] = dev_macro_f1, identity: str = "") -> None:
        if threshold < 1:
            raise ValueError("threshold must be >= 1")
        if len(dev_texts) != len(dev_labels) or len(dev_texts) == 0:
            raise ValueError("dev texts and labels must be non-empty and equally long")
        self.threshold = threshold
        self._lock = threading.RLock()  # Gradio chạy mỗi nút một luồng: mọi thao tác nối tiếp nhau
        self._learner = learner
        self._dev_texts = [str(t) for t in dev_texts]
        self._dev_y = np.asarray(dev_labels, dtype=int)
        self._epochs = int(epochs)
        self._metric = metric
        self._identity = identity
        self._dir = Path(state_dir)
        self._posts: dict[str, dict[str, Any]] = {}   # id -> {"text", "probs", "model_version"}
        self._labels: dict[str, str] = {}
        self._pending: set[str] = set()
        self._versions: list[dict[str, Any]] = []     # VersionInfo + "sha256" của trọng số (chỉ bản được nhận)
        self._dir.mkdir(parents=True, exist_ok=True)
        if (self._dir / STATE_FILE).is_file():
            self._load_state()
        else:
            self._versions = [{"version": 0, "accepted": True, "served": True, "f1_dev": float(v0_f1),
                               "train_sec": 0.0, "n_labels_used": 0, "sha256": ""}]
            self._versions[0]["sha256"] = self._write_weights(0, learner.snapshot())
            self._save_state()

    # ---------------------------------------------------------------- hook cho test (mô phỏng lỗi dịch vụ)
    def _hook(self, operation: str) -> None:
        """Gọi ở đầu mỗi thao tác. Mặc định không làm gì; test ghi đè để mô phỏng `ServiceUnavailableError`."""

    # ---------------------------------------------------------------- lưu / nạp
    def _weights_path(self, version: int) -> Path:
        return self._dir / WEIGHTS_DIR / f"v{version}.pkl"

    def _write_weights(self, version: int, state: Any) -> str:
        data = _dump(state)
        path = self._weights_path(version)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)
        return _sha256(data)

    def _read_weights(self, entry: dict[str, Any]) -> Any:
        path = self._weights_path(entry["version"])
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise BackendError(f"Weights of version {entry['version']} not readable: {path}") from exc
        if _sha256(data) != entry["sha256"]:
            raise BackendError(f"{path} does not match its recorded SHA-256; delete {self._dir} to start over")
        return _load(data)

    def _save_state(self) -> None:
        doc = {"schema": STATE_SCHEMA, "identity": self._identity, "threshold": self.threshold,
               "posts": self._posts, "labels": self._labels, "pending": sorted(self._pending),
               "versions": self._versions}
        tmp = self._dir / (STATE_FILE + ".tmp")
        tmp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self._dir / STATE_FILE)

    def _load_state(self) -> None:
        try:
            doc = json.loads((self._dir / STATE_FILE).read_text(encoding="utf-8"))
            if doc["schema"] != STATE_SCHEMA:
                raise BackendError(f"{self._dir / STATE_FILE}: unsupported schema {doc['schema']}")
            if doc["identity"] != self._identity:
                raise BackendError(f"{self._dir} belongs to a different checkpoint")
            self._posts, self._labels = doc["posts"], doc["labels"]
            self._pending, self._versions = set(doc["pending"]), doc["versions"]
            served = self._served()
        except (OSError, ValueError, KeyError, StopIteration, TypeError) as exc:
            raise BackendError(f"Cannot read {self._dir / STATE_FILE}: {exc!r}") from exc
        self._learner.restore(self._read_weights(served))

    def _backup(self, weights: bool) -> tuple:
        return ({k: dict(v) for k, v in self._posts.items()}, dict(self._labels), set(self._pending),
                [dict(v) for v in self._versions], self._learner.snapshot() if weights else None)

    def _revert(self, backup: tuple) -> None:
        self._posts, self._labels, self._pending, self._versions, weights = backup
        if weights is not None:
            self._learner.restore(weights)

    def _guard(self, operation: str, body: Callable[[], Any], weights: bool = False) -> Any:
        """Chạy `body` như một giao dịch: lỗi bất kỳ → trả trạng thái cũ, ném `ServiceUnavailableError`.

        `weights=True` cho thao tác đổi trọng số của learner (cập nhật, rollback): cũng khôi phục trọng số.
        """
        with self._lock:
            self._hook(operation)
            backup = self._backup(weights)
            try:
                return body()
            except ServiceUnavailableError:
                self._revert(backup)
                raise
            except (BackendError, DuplicatePostError, InvalidLabelError, UnknownPostError, UnknownVersionError,
                    VersionNotRestorableError):
                self._revert(backup)
                raise
            except Exception as exc:  # mô hình lỗi, hết bộ nhớ, đĩa đầy...
                self._revert(backup)
                raise ServiceUnavailableError(f"{operation}: {type(exc).__name__}: {exc}") from exc

    # ---------------------------------------------------------------- tiện ích
    def _served(self) -> dict[str, Any]:
        return next(v for v in self._versions if v["served"])

    def _score_ids(self, ids: Sequence[str]) -> None:
        """Chấm lại các tin `ids` bằng phiên bản đang phục vụ và ghi vào `_posts` (chưa lưu đĩa)."""
        if not ids:
            return
        probs = self._learner.predict_proba([self._posts[i]["text"] for i in ids])
        version = self._served()["version"]
        for i, row in zip(ids, np.asarray(probs, dtype=float)):
            self._posts[i]["probs"] = [float(x) for x in row]
            self._posts[i]["model_version"] = version

    def _scored(self, post_id: str) -> ScoredPost:
        p = self._posts[post_id]
        probs = tuple(p["probs"])
        return ScoredPost(post_id, p["text"], probs, 1.0 - probs[0], LABELS[int(np.argmax(probs))], p["model_version"])

    # ---------------------------------------------------------------- hợp đồng
    def score(self, posts: Sequence[Post]) -> list[ScoredPost]:
        def body() -> list[ScoredPost]:
            seen: dict[str, str] = {}
            for p in posts:  # kiểm hết trước khi đổi trạng thái
                known = self._posts[p.post_id]["text"] if p.post_id in self._posts else seen.get(p.post_id, p.text)
                if known != p.text:
                    raise DuplicatePostError(f"{p.post_id}: same id with different text")
                seen[p.post_id] = p.text
            for pid, text in seen.items():
                self._posts.setdefault(pid, {"text": text, "probs": [1.0, 0.0, 0.0], "model_version": -1})
            self._score_ids(list(seen))
            self._save_state()
            return [self._scored(p.post_id) for p in posts]

        return self._guard("score", body)

    def queue(self, limit: int | None = None) -> list[ScoredPost]:
        def body() -> list[ScoredPost]:
            version = self._served()["version"]
            stale = [i for i, p in self._posts.items() if i not in self._labels and p["model_version"] != version]
            if stale:  # phiên bản phục vụ đã đổi (cập nhật hoặc rollback): chấm lại cho đúng điểm hiện hành
                self._score_ids(stale)
                self._save_state()
            items = [self._scored(i) for i in self._posts if i not in self._labels]
            items.sort(key=lambda s: (-s.risk, s.post_id))
            return items if limit is None else items[:max(limit, 0)]

        return self._guard("queue", body)

    def label(self, post_id: str, label: str) -> LabelReceipt:
        def body() -> LabelReceipt:
            if label not in LABELS:
                raise InvalidLabelError(f"{label!r} is not one of {LABELS}")
            if post_id not in self._posts:
                raise UnknownPostError(post_id)
            previous = self._labels.get(post_id)
            status = "added" if previous is None else ("unchanged" if previous == label else "replaced")
            if status != "unchanged":
                self._labels[post_id] = label  # nhãn cuối thắng; mỗi tin chỉ một nhãn nên không tạo mẫu trùng
                self._pending.add(post_id)
                self._save_state()
            return LabelReceipt(post_id, label, status, len(self._pending), self.threshold,
                                len(self._pending) >= self.threshold)

        return self._guard("label", body)

    def maybe_update(self) -> UpdateResult:
        def body() -> UpdateResult:
            served = self._served()
            n = len(self._pending)
            if n < self.threshold:
                return UpdateResult("skipped", served["version"], None, 0, None, None, None,
                                    f"{n} of {self.threshold} labels; nothing to train")
            ids = sorted(self._pending)  # thứ tự cố định theo post_id
            texts = [self._posts[i]["text"] for i in ids]
            labels = [LABELS.index(self._labels[i]) for i in ids]
            step = update_batch(self._learner, texts, labels, self._epochs, self._dev_texts, self._dev_y,
                                served["f1_dev"], self._learner.snapshot(), True, metric=self._metric)
            version = self._versions[-1]["version"] + 1
            entry = {"version": version, "accepted": step.accepted, "served": step.accepted, "f1_dev": step.f1,
                     "train_sec": step.train_sec, "n_labels_used": n, "sha256": ""}
            if step.accepted:
                entry["sha256"] = self._write_weights(version, step.best_state)
                for v in self._versions:
                    v["served"] = False
            self._versions.append(entry)
            self._pending.clear()
            self._save_state()
            before = served["f1_dev"]
            reason = ("dev check passed: candidate F1 %.4f > served F1 %.4f" if step.accepted
                      else "dev check failed: candidate F1 %.4f is not above served F1 %.4f") % (step.f1, before)
            return UpdateResult("accepted" if step.accepted else "rejected",
                                version if step.accepted else served["version"], version, n, step.f1, before,
                                step.train_sec, reason)

        return self._guard("maybe_update", body, weights=True)

    def versions(self) -> list[VersionInfo]:
        with self._lock:
            self._hook("versions")
            return [VersionInfo(v["version"], v["accepted"], v["served"], v["f1_dev"], v["train_sec"],
                                v["n_labels_used"]) for v in self._versions]

    def rollback(self, version: int) -> VersionInfo:
        def body() -> VersionInfo:
            target = next((v for v in self._versions if v["version"] == version), None)
            if target is None:
                raise UnknownVersionError(str(version))
            if not target["accepted"]:
                raise VersionNotRestorableError(f"version {version} was rejected by the dev check")
            if not target["served"]:
                self._learner.restore(self._read_weights(target))
                for v in self._versions:
                    v["served"] = v["version"] == version
                self._save_state()
            return VersionInfo(target["version"], True, True, target["f1_dev"], target["train_sec"],
                               target["n_labels_used"])

        return self._guard("rollback", body, weights=True)


# ---------------------------------------------------------------- khởi động từ checkpoint v0
def create_service(checkpoint: str | Path, state_dir: str | Path | None = None,
                   threshold: int = DEFAULT_THRESHOLD) -> ModerationBackend:
    """Nạp checkpoint v0 (#73), dev của ViReCAX và trạng thái cũ (nếu có) rồi trả `AppService`.

    Lần đầu: bắt đầu từ v0 của checkpoint. Lần sau (cùng checkpoint): nạp phiên bản đang phục vụ từ
    `app_state/`. Lỗi cấu hình ném `RuntimeError` (CheckpointError hoặc BackendError); launcher hiển thị.
    """
    from lab03.app.checkpoint import load_checkpoint

    learner, meta = load_checkpoint(checkpoint)
    dataset = meta.get("dataset", DATASET)  # checkpoint #73 luôn ghi `dataset`; thiếu thì dùng ViReCAX
    splits = contracts.Splits.load(dataset)  # chỉ dùng `splits.dev`; test và test_labels không được đọc
    if splits.label_names != list(LABELS):
        raise BackendError(f"Dataset labels are {splits.label_names}, expected {list(LABELS)}")
    identity = meta["weights_sha256"]
    root = Path(state_dir) if state_dir is not None else DEFAULT_STATE_DIR
    return ModerationBackend(learner, splits.dev["text"].astype(str).tolist(), splits.dev["label"].tolist(),
                             meta["f1_dev"], root / identity[:16], epochs=int(meta["batch_epochs"]),
                             threshold=threshold, identity=identity)
