"""Phần dùng chung của các chiến lược (issue #7, L-M2).

- `train_initial`: huấn luyện khởi tạo/offline theo code gốc (`baseline/functions.py:81-157`):
  tối đa `max_epochs` epoch, dừng sớm theo **loss trên dev** với `patience`, giữ bản loss thấp nhất.
- `dev_macro_f1`, `record_version`: chấm bản ứng viên trên dev và ghi một phiên bản vào `RunLogger`.
Không hàm nào đọc nhãn test: `splits.test` chỉ có văn bản (contracts).
"""
from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from lab03.contracts import Learner, RunLogger, Splits, Stream

EPS = 1e-12

# Giá trị mặc định theo plan 3b-B, 3b-C (dùng khi cấu hình không ghi)
DEFAULTS = {"init_epochs": 20, "init_patience": 5, "batch_epochs": 1, "s3_merge_every": 4}


def cfg_value(cfg: dict[str, Any], key: str) -> Any:
    value = cfg.get(key)
    return DEFAULTS[key] if value is None else value


def rows(df: pd.DataFrame, ids: Sequence[str]) -> tuple[list[str], list[int]]:
    """Văn bản và nhãn của các id (theo đúng thứ tự `ids`) trong một DataFrame train."""
    indexed = df.set_index("id")
    missing = [i for i in ids if i not in indexed.index]
    if missing:
        raise KeyError(f"{len(missing)} stream ids not found in train, e.g. {missing[:3]}")
    sub = indexed.loc[list(ids)]
    return sub["text"].astype(str).tolist(), sub["label"].astype(int).tolist()


def dev_macro_f1(probs: np.ndarray, y: np.ndarray) -> float:
    """Macro F1 như paper: sklearn `average="macro"` (`baseline/functions.py:162-170`)."""
    return float(f1_score(y, np.argmax(probs, axis=1), average="macro", zero_division=0))


def dev_loss(probs: np.ndarray, y: np.ndarray) -> float:
    """Cross-entropy trung bình trên dev, tính từ `predict_proba`."""
    p = np.clip(probs[np.arange(len(y)), y], EPS, 1.0)
    return float(-np.log(p).mean())


def train_initial(learner: Learner, texts: Sequence[str], labels: Sequence[int],
                  dev_texts: Sequence[str], dev_labels: Sequence[int],
                  max_epochs: int = 20, patience: int = 5) -> dict[str, Any]:
    """Huấn luyện từ trạng thái hiện tại, mỗi lần một epoch; giữ bản có loss dev thấp nhất.

    Dừng khi `patience` epoch liền không giảm loss. Cuối cùng `restore()` bản tốt nhất và, nếu learner
    có `reset_optimizer()`, gọi hàm đó để pha online dùng optimizer mới như code gốc (`model_2n.py:319`).
    """
    y_dev = np.asarray(dev_labels, dtype=int)
    best_loss, best_state, best_epoch, since_best = np.inf, None, 0, 0
    epochs_run = 0
    for epoch in range(1, int(max_epochs) + 1):
        learner.fit(texts, labels, epochs=1)
        epochs_run = epoch
        loss = dev_loss(learner.predict_proba(dev_texts), y_dev)
        if loss < best_loss:
            best_loss, best_state, best_epoch, since_best = loss, learner.snapshot(), epoch, 0
        else:
            since_best += 1
            if since_best >= int(patience):
                break
    if best_state is not None:
        learner.restore(best_state)
    reset = getattr(learner, "reset_optimizer", None)
    if callable(reset):
        reset()
    return {"epochs_run": epochs_run, "best_epoch": best_epoch, "best_dev_loss": float(best_loss)}


def record_version(logger: RunLogger, learner: Learner, splits: Splits, version: int, n_seen: int,
                   accepted: bool, train_sec: float, dev_probs: np.ndarray | None = None) -> float:
    """Ghi một phiên bản cho **bản ứng viên** hiện tại: xác suất dev và test, dòng `versions.csv`.

    Trả F1 dev. Gọi trước khi S2/S3 `restore()`, để xác suất ghi lại là của bản ứng viên.
    """
    if dev_probs is None:
        dev_probs = learner.predict_proba(splits.dev["text"].astype(str).tolist())
    f1 = dev_macro_f1(dev_probs, splits.dev["label"].to_numpy(dtype=int))
    logger.save_probs("dev", version, dev_probs)
    logger.save_probs("test", version, learner.predict_proba(splits.test["text"].astype(str).tolist()))
    logger.log_version(version, n_seen, accepted, f1, train_sec)
    return f1


def init_version(learner: Learner, stream: Stream, splits: Splits, cfg: dict[str, Any],
                 logger: RunLogger) -> tuple[float, dict[str, Any]]:
    """Phiên bản 0 của mọi chiến lược online: `train_initial` trên `stream.init`. Trả (F1 dev, snapshot)."""
    texts, labels = rows(splits.train, stream.init)
    t0 = time.perf_counter()
    train_initial(learner, texts, labels, splits.dev["text"].astype(str).tolist(),
                  splits.dev["label"].tolist(), cfg_value(cfg, "init_epochs"), cfg_value(cfg, "init_patience"))
    f1 = record_version(logger, learner, splits, 0, len(stream.init), True, time.perf_counter() - t0)
    return f1, learner.snapshot()
