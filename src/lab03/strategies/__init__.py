"""Các chiến lược online learning: S1, S2, S3 (L-M2), replay (L-X1), ema (L-X2).

Mỗi chiến lược là một hàm đăng ký bằng `@register("<tên>")`, cùng chữ ký `StrategyFn`.
Mỗi người code trong file riêng (s1_s3.py, replay.py, ema.py) nên không đụng nhau.
"""
from __future__ import annotations

from typing import Any, Callable

from lab03.contracts import Learner, RunLogger, Splits, Stream

StrategyFn = Callable[[Learner, Stream, Splits, dict[str, Any], RunLogger], None]
REGISTRY: dict[str, StrategyFn] = {}


def register(name: str) -> Callable[[StrategyFn], StrategyFn]:
    def deco(fn: StrategyFn) -> StrategyFn:
        if name in REGISTRY:
            raise ValueError(f"Strategy {name!r} registered twice")
        REGISTRY[name] = fn
        return fn

    return deco


def run_strategy(name: str, learner: Learner, stream: Stream, splits: Splits,
                 cfg: dict[str, Any], logger: RunLogger) -> None:
    """Chạy một chiến lược.

    Quy ước chung cho mọi chiến lược:
    - Huấn luyện khởi tạo trên `stream.init` là phiên bản 0, rồi mỗi lô của luồng sinh tối đa một phiên bản mới.
    - Mỗi phiên bản: `logger.log_version(...)` và `logger.save_probs("dev"/"test", v, ...)`
      (test chỉ có văn bản, không có nhãn).
    - Không đọc nhãn test.
    """
    from lab03.strategies import ema, offline, replay, s1_s3  # noqa: F401  (đăng ký khi import)

    if name not in REGISTRY:
        raise KeyError(f"Unknown strategy {name!r}; available: {sorted(REGISTRY)}")
    REGISTRY[name](learner, stream, splits, cfg, logger)
