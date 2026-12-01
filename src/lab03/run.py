"""Chạy một thí nghiệm từ file cấu hình (issue #7, L-M2).

    python -m lab03.run configs/virecax/s2_e1_dummy.yaml --seed 0 [--overwrite]

Ghép: Splits.load → Stream.load(streams/<ds>_seed<k>.json) → learner theo `learner:` → RunLogger → run_strategy.
- `config.yaml` của lần chạy = cấu hình + `manifest_sha256` của `manifests/<ds>.json` (plan 3b-E; `eval/report.py`
  đọc khóa này để từ chối lần chạy có dữ liệu cũ). Đổi manifest thì đổi `run_id`.
- `meta.yaml` ghi commit, phiên bản Python và thư viện, máy: các trường này đổi theo môi trường nên KHÔNG nằm trong
  `config.yaml`, để cùng cấu hình + seed thì cùng `run_id`.
- `meta.yaml` có thêm `machine.cpu_model` (tên CPU thật) và `machine.cpu_count` để bảng C1 kiểm cùng thiết bị (#69).
- Seed đặt cho `random`, `numpy`, `torch` (K4). Không đọc `test_labels.parquet`.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import platform
import random
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from lab03 import contracts
from lab03.contracts import RunLogger, Splits, Stream
from lab03.strategies import run_strategy

LIBRARIES = ("numpy", "pandas", "scikit-learn", "pyarrow", "pyyaml", "torch", "transformers")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_learner(cfg: dict[str, Any], n_classes: int, seed: int):
    """Ánh xạ `learner:` → đối tượng Learner (bảng Tham số của #7)."""
    name = cfg["learner"]
    if name == "dummy":
        from lab03.learners.dummy import DummyLearner
        return DummyLearner(n_classes, seed=seed)
    if name in ("distilbert-cnn", "visobert-lstm"):
        from lab03.learners.transformer import TransformerLearner
        bb, head = ("distilbert", "cnn") if name == "distilbert-cnn" else ("visobert", "lstm")
        cache = contracts.ROOT / "cache" / f"{cfg['dataset']}_{bb}.npy"
        return TransformerLearner(cache=str(cache), n_classes=n_classes, head=head, seed=seed)
    raise ValueError(f"Unknown learner {name!r}; expected dummy, distilbert-cnn or visobert-lstm")


def manifest_sha256(dataset: str) -> str:
    path = contracts.ROOT / "manifests" / f"{dataset}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; build the dataset first (L-I1 / L-I2)")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cpu_model(cpuinfo: Path = Path("/proc/cpuinfo")) -> str | None:
    """Tên CPU thật (C1 cần biết hai nhóm run chạy cùng loại CPU, #69/#84); None nếu không đọc được.

    `platform.processor()` trên Linux/Kaggle chỉ trả `x86_64`, trên macOS trả `arm`, nên không đủ.
    Linux: dòng `model name` đầu tiên của /proc/cpuinfo. macOS: `sysctl machdep.cpu.brand_string`.
    Windows: `platform.processor()` đã là tên cụ thể (ví dụ `Intel64 Family 6 ...`).
    """
    system = platform.system()
    if system == "Linux":
        try:
            for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
                key, _, value = line.partition(":")
                if key.strip() == "model name" and value.strip():
                    return " ".join(value.split())
        except OSError:
            return None
        return None
    if system == "Darwin":
        try:
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], check=True,
                                 capture_output=True, text=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
        return out or None
    if system == "Windows":
        return platform.processor() or None
    return None


def run_meta() -> dict[str, Any]:
    def version(lib: str) -> str | None:
        try:
            return metadata.version(lib)
        except metadata.PackageNotFoundError:
            return None
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=contracts.ROOT, check=True,
                                capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=contracts.ROOT,
                                    check=True, capture_output=True, text=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unknown", None
    return {"commit": commit, "dirty": dirty, "python": platform.python_version(),
            "libraries": {lib: version(lib) for lib in LIBRARIES},
            "machine": {"system": platform.system(), "machine": platform.machine(), "processor": platform.processor(),
                        "cpu_model": cpu_model(), "cpu_count": os.cpu_count()}}


def run(config_path: Path, seed: int, overwrite: bool = False) -> Path:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    for key in ("dataset", "learner", "strategy"):
        if key not in cfg:
            raise ValueError(f"{config_path}: missing `{key}`")
    if "." in str(cfg.get("name", "")):
        raise ValueError(f"{config_path}: `name` must not contain '.' (it is part of facts.yaml keys)")
    set_seed(seed)
    splits = Splits.load(cfg["dataset"])
    stream = Stream.load(contracts.stream_path(cfg["dataset"], seed))
    run_cfg = {**cfg, "manifest_sha256": manifest_sha256(cfg["dataset"])}
    logger = RunLogger(run_cfg, seed, root=contracts.RUNS_DIR, overwrite=overwrite)
    (logger.dir / "meta.yaml").write_text(yaml.safe_dump(run_meta(), sort_keys=True), encoding="utf-8")
    learner = make_learner(cfg, splits.n_classes, seed)
    run_strategy(cfg["strategy"], learner, stream, splits, run_cfg, logger)
    return logger.dir


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Run one online-learning experiment")
    p.add_argument("config", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--overwrite", action="store_true", help="replace an existing runs/<run_id>/")
    args = p.parse_args(argv)
    out = run(args.config, args.seed, args.overwrite)
    print(f"Wrote {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
