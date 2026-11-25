"""S1, S2, S3 của paper (issue #7, L-M2), viết lại vòng luồng của code gốc bằng Python thuần.

Mọi chiến lược: v0 = huấn luyện khởi tạo trên `stream.init`; với lô k = 1..K, học tiếp E epoch từ mô hình
hiện tại rồi ghi **bản ứng viên** k (F1 dev, xác suất dev/test, cờ `accepted`).
- S1 (`online_training_1.py:45-48`): luôn nhận bản mới.
- S2 (`online_training_2.py:45-50`, `model_2n.py:515-542`): nhận nếu F1 dev **>** F1 dev tốt nhất từ trước
  (tính cả v0); hòa thì giữ cũ (K6). Không nhận thì `restore()` bản tốt nhất; optimizer giữ nguyên.
- S3 (`online_training_3.py:51, 69-89`, `config.yaml:46`): ở k ∈ {M, 2M, …} học trên M lô gần nhất gộp lại
  (M × 128 tin) **thay cho** lô k; các lô khác học như S1. Sau mỗi lần cập nhật đều chọn theo dev như S2.
  Code gốc bỏ tin đầu tiên của luồng (D12); ở đây không tái hiện điểm đó (K7).
"""
from __future__ import annotations

import time
from typing import Any

from lab03.contracts import Learner, RunLogger, Splits, Stream
from lab03.strategies import register
from lab03.strategies.common import cfg_value, dev_macro_f1, init_version, record_version, rows


def batch_ids(stream: Stream, k: int, merge_every: int | None) -> list[str]:
    """Id của tập học ở lô k (1-based). Với S3 (`merge_every` = M) và k chia hết cho M: gộp lô k−M+1..k."""
    if merge_every and k % merge_every == 0:
        return [i for batch in stream.batches[k - merge_every:k] for i in batch]
    return list(stream.batches[k - 1])


def _online(learner: Learner, stream: Stream, splits: Splits, cfg: dict[str, Any], logger: RunLogger,
            select_on_dev: bool, merge_every: int | None) -> None:
    best_f1, best_state = init_version(learner, stream, splits, cfg, logger)
    epochs = int(cfg_value(cfg, "batch_epochs"))
    n_seen = len(stream.init)
    for k in range(1, len(stream.batches) + 1):
        n_seen += len(stream.batches[k - 1])
        texts, labels = rows(splits.train, batch_ids(stream, k, merge_every))
        t0 = time.perf_counter()
        learner.fit(texts, labels, epochs=epochs)
        train_sec = time.perf_counter() - t0
        dev_probs = learner.predict_proba(splits.dev["text"].astype(str).tolist())
        f1 = dev_macro_f1(dev_probs, splits.dev["label"].to_numpy(dtype=int))
        accepted = (not select_on_dev) or f1 > best_f1
        # ghi bản ứng viên TRƯỚC khi restore
        record_version(logger, learner, splits, k, n_seen, accepted, train_sec, dev_probs=dev_probs)
        if accepted:
            best_f1, best_state = f1, learner.snapshot()
        else:
            learner.restore(best_state)


@register("s1")
def s1(learner: Learner, stream: Stream, splits: Splits, cfg: dict[str, Any], logger: RunLogger) -> None:
    _online(learner, stream, splits, cfg, logger, select_on_dev=False, merge_every=None)


@register("s2")
def s2(learner: Learner, stream: Stream, splits: Splits, cfg: dict[str, Any], logger: RunLogger) -> None:
    _online(learner, stream, splits, cfg, logger, select_on_dev=True, merge_every=None)


@register("s3")
def s3(learner: Learner, stream: Stream, splits: Splits, cfg: dict[str, Any], logger: RunLogger) -> None:
    _online(learner, stream, splits, cfg, logger, select_on_dev=True,
            merge_every=int(cfg_value(cfg, "s3_merge_every")))
