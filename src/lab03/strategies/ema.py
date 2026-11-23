"""Cải tiến 2: phục vụ trung bình trượt (EMA) của trọng số qua các phiên bản (issue #15, L-X2 · Phước).

Polyak & Juditsky (1992), *SIAM J. Control Optim.* 30(4); Izmailov et al. (2018), UAI. Trọng số học θ đi đúng như
S1 (luôn học tiếp lô mới, không chọn theo dev). Mô hình **phục vụ** là θ̄:
    θ̄_0 = θ_0;   sau lần cập nhật k:  θ̄_k = α·θ̄_(k−1) + (1−α)·θ_k   (trên từng tensor của `snapshot()`).
Mỗi phiên bản: s = snapshot() (θ_k) → cập nhật θ̄ → restore(θ̄) → ghi xác suất dev/test của θ̄ → restore(s) để
học tiếp. `accepted = 1` ở mọi phiên bản (mô hình phục vụ ở phiên bản k chính là bản ghi k, như S1 trong
`eval/metrics.serving_versions`). Optimizer không bị ảnh hưởng vì `restore` chỉ nạp trọng số.
α = 0 trùng S1; α = 1 giữ nguyên v0. Cấu hình: `ema_decay` (mặc định 0.7).
"""
from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np

from lab03.contracts import Learner, RunLogger, Splits, Stream
from lab03.strategies import register
from lab03.strategies.common import cfg_value, init_version, record_version, rows

DEFAULT_DECAY = 0.7
# thuộc tính số thực của bộ phân loại sklearn được lấy trung bình (mô hình giả L-I4)
SKLEARN_WEIGHTS = ("coef_", "intercept_")


def _is_float_array(x: Any) -> bool:
    return isinstance(x, np.ndarray) and np.issubdtype(x.dtype, np.floating)


def average_states(avg: Any, new: Any, alpha: float) -> Any:
    """α·avg + (1−α)·new trên mọi trọng số số thực; phần còn lại (bộ đếm, cờ, số nguyên) lấy từ `new`.

    Hỗ trợ: dict lồng nhau, mảng numpy, tensor torch (state_dict của TransformerLearner), và bộ phân loại
    sklearn có `coef_`/`intercept_` (DummyLearner). Không sửa `avg` hay `new`.
    """
    if isinstance(avg, dict):
        if set(avg) != set(new):
            raise ValueError(f"snapshots have different keys: {sorted(set(avg) ^ set(new))}")
        return {k: average_states(avg[k], new[k], alpha) for k in new}
    if _is_float_array(new):
        return alpha * np.asarray(avg) + (1.0 - alpha) * new
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None and isinstance(new, torch.Tensor):
        if new.is_floating_point():
            return alpha * avg.detach() + (1.0 - alpha) * new.detach()
        return new.clone()
    if all(hasattr(new, a) for a in SKLEARN_WEIGHTS):
        out = copy.deepcopy(new)
        for a in SKLEARN_WEIGHTS:
            setattr(out, a, alpha * getattr(avg, a) + (1.0 - alpha) * getattr(new, a))
        return out
    return copy.deepcopy(new)


@register("ema")
def ema(learner: Learner, stream: Stream, splits: Splits, cfg: dict[str, Any], logger: RunLogger) -> None:
    alpha = DEFAULT_DECAY if cfg.get("ema_decay") is None else float(cfg["ema_decay"])
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"ema_decay must be in [0, 1], got {alpha}")
    _, theta_bar = init_version(learner, stream, splits, cfg, logger)  # v0: θ̄_0 = θ_0
    epochs = int(cfg_value(cfg, "batch_epochs"))
    n_seen = len(stream.init)
    for k in range(1, len(stream.batches) + 1):
        n_seen += len(stream.batches[k - 1])
        texts, labels = rows(splits.train, stream.batches[k - 1])
        t0 = time.perf_counter()
        learner.fit(texts, labels, epochs=epochs)                 # θ học như S1
        theta = learner.snapshot()                                # θ_k
        theta_bar = average_states(theta_bar, theta, alpha)       # θ̄_k
        train_sec = time.perf_counter() - t0
        learner.restore(theta_bar)
        record_version(logger, learner, splits, k, n_seen, True, train_sec)   # xác suất của θ̄_k
        learner.restore(theta)                                    # học tiếp trên θ_k
