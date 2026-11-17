"""Chạy một thí nghiệm từ file cấu hình.

    python -m lab03.run configs/<file>.yaml --seed 0

Ghép: Splits.load → Stream.load → learner theo cấu hình → run_strategy → RunLogger.
Viết xong khi có L-I4 (#6) và L-M2 (#7); đến lúc đó file này là điểm vào chung.
"""
from __future__ import annotations

import argparse


def main() -> None:
    p = argparse.ArgumentParser(description="Run one online-learning experiment")
    p.add_argument("config")
    p.add_argument("--seed", type=int, required=True)
    p.parse_args()
    raise NotImplementedError("Wired up in L-M2 (#7)")


if __name__ == "__main__":
    main()
