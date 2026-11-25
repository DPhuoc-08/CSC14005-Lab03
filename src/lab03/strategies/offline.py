"""Chiến lược `offline` (issue #7, L-M2): offline 100%.

Huấn luyện từ đầu trên toàn bộ train của luồng (init + 52 lô, plan 3b-C) theo quy trình offline ở 3b-B,
rồi ghi đúng một phiên bản (v0) với xác suất dev và test.
"""
from __future__ import annotations

import time
from typing import Any

from lab03.contracts import Learner, RunLogger, Splits, Stream
from lab03.strategies import register
from lab03.strategies.common import cfg_value, record_version, rows, train_initial


@register("offline")
def offline(learner: Learner, stream: Stream, splits: Splits, cfg: dict[str, Any], logger: RunLogger) -> None:
    ids = list(stream.init) + [i for batch in stream.batches for i in batch]
    texts, labels = rows(splits.train, ids)
    t0 = time.perf_counter()
    train_initial(learner, texts, labels, splits.dev["text"].astype(str).tolist(),
                  splits.dev["label"].tolist(), cfg_value(cfg, "init_epochs"), cfg_value(cfg, "init_patience"))
    record_version(logger, learner, splits, 0, len(ids), True, time.perf_counter() - t0)
