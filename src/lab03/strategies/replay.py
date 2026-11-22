"""Cải tiến 1: replay buffer trên S2 (issue #14, L-X1 · Phúc).

Trộn mẫu cũ đã lưu vào mỗi lô cập nhật của S2 để giảm quên và giảm dao động
(Chaudhry et al. 2019, arXiv:1902.10486; Rolnick et al. 2019, NeurIPS).
- Lưu mẫu bằng reservoir sampling (Algorithm R, Vitter 1985) với RNG riêng
  `np.random.default_rng(seed + 1000)` để không làm lệch thứ tự minibatch so với S2.
- Ở mỗi lô k: rút r mẫu không hoàn lại từ buffer TRƯỚC khi đưa lô k vào; học E epoch trên
  (lô k ∪ r mẫu cũ); ghi xác suất dev/test bản ứng viên; chọn theo dev như S2 (nhận khi
  F1 dev > best_f1, hòa giữ cũ, không nhận thì `restore(best_state)`).
- Sau bước cập nhật luôn đưa lô k vào buffer (không rollback buffer khi S2 từ chối).
- `replay_size = 0` (hoặc `replay_sample = 0`) cho kết quả trùng khớp với S2.
"""
from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np

from lab03.contracts import Learner, RunLogger, Splits, Stream
from lab03.strategies import register
from lab03.strategies.common import cfg_value, dev_macro_f1, init_version, record_version, rows

DEFAULT_REPLAY_SIZE = 512
DEFAULT_REPLAY_SAMPLE = 128
BUFFER_SEED_OFFSET = 1000


class ReservoirBuffer:
    """Bộ nhớ mẫu cũ cỡ cố định duy trì phân phối đều theo Algorithm R (Vitter 1985)."""

    def __init__(self, capacity: int, seed: int) -> None:
        if capacity < 0:
            raise ValueError(f"replay_size must be >= 0, got {capacity}")
        self.capacity = int(capacity)
        self.rng = np.random.default_rng(int(seed) + BUFFER_SEED_OFFSET)
        self._items: list[str] = []
        self.n_seen = 0

    def __len__(self) -> int:
        return len(self._items)

    @property
    def items(self) -> list[str]:
        return list(self._items)

    def add(self, ids: Sequence[str]) -> None:
        """Đưa một lô id vào reservoir; bảo đảm mỗi mẫu đã thấy có xác suất giữ bằng nhau."""
        if self.capacity == 0:
            self.n_seen += len(ids)
            return
        for item in ids:
            self.n_seen += 1
            if len(self._items) < self.capacity:
                self._items.append(item)
            else:
                j = int(self.rng.integers(0, self.n_seen))
                if j < self.capacity:
                    self._items[j] = item

    def sample(self, k: int) -> list[str]:
        """Rút đều, không hoàn lại tối đa k id từ buffer hiện có."""
        if k < 0:
            raise ValueError(f"replay_sample must be >= 0, got {k}")
        if k == 0 or not self._items:
            return []
        n = min(k, len(self._items))
        indices = self.rng.choice(len(self._items), size=n, replace=False)
        return [self._items[int(i)] for i in indices]


@register("replay")
def replay(learner: Learner, stream: Stream, splits: Splits, cfg: dict[str, Any], logger: RunLogger) -> None:
    capacity = DEFAULT_REPLAY_SIZE if cfg.get("replay_size") is None else int(cfg["replay_size"])
    sample_size = DEFAULT_REPLAY_SAMPLE if cfg.get("replay_sample") is None else int(cfg["replay_sample"])
    if capacity < 0:
        raise ValueError(f"replay_size must be >= 0, got {capacity}")
    if sample_size < 0:
        raise ValueError(f"replay_sample must be >= 0, got {sample_size}")

    buf_seed = int(cfg["seed"]) if cfg.get("seed") is not None else int(stream.seed)
    buffer = ReservoirBuffer(capacity=capacity, seed=buf_seed)

    best_f1, best_state = init_version(learner, stream, splits, cfg, logger)
    buffer.add(stream.init)

    epochs = int(cfg_value(cfg, "batch_epochs"))
    n_seen = len(stream.init)
    for k in range(1, len(stream.batches) + 1):
        batch = list(stream.batches[k - 1])
        n_seen += len(batch)
        replay_ids = buffer.sample(sample_size)
        train_ids = batch + replay_ids
        texts, labels = rows(splits.train, train_ids)

        t0 = time.perf_counter()
        learner.fit(texts, labels, epochs=epochs)
        train_sec = time.perf_counter() - t0

        dev_probs = learner.predict_proba(splits.dev["text"].astype(str).tolist())
        f1 = dev_macro_f1(dev_probs, splits.dev["label"].to_numpy(dtype=int))
        accepted = f1 > best_f1
        # ghi bản ứng viên TRƯỚC khi restore
        record_version(logger, learner, splits, k, n_seen, accepted, train_sec, dev_probs=dev_probs)
        if accepted:
            best_f1, best_state = f1, learner.snapshot()
        else:
            learner.restore(best_state)

        # đưa lô k vào buffer sau bước cập nhật; không rollback khi S2 từ chối
        buffer.add(batch)
