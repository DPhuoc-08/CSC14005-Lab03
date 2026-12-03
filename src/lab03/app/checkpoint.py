"""Tạo, lưu và nạp phiên bản ban đầu (v0) của DistilBERT-CNN cho ứng dụng (issue #73, L-O2b · Khang).

Runner chỉ lưu xác suất, không lưu trọng số, nên app cần file này để chấm tin ngay sau khi cài.

    python -m lab03.app.checkpoint --config configs/virecax/app_v0.yaml --seed 0 --out checkpoints/virecax-distilbert-cnn-s0
    python -m lab03.app.checkpoint --check checkpoints/virecax-distilbert-cnn-s0

Một checkpoint là một thư mục: `head.pt` (`state_dict` của đầu CNN) và `meta.json` (schema 1).
Thư mục này nằm ngoài Git và ZIP. v0 học trên `stream.init` đúng như S1–S3; dev chỉ dùng để dừng sớm
và tính Macro F1. Không dự đoán test, không đọc nhãn test.

Backend (#67):

    learner, meta = load_checkpoint(path)   # learner đã có encoder để chấm tin ngoài cache

torch chỉ được import khi thật sự lưu hoặc nạp trọng số, để CI trên CPU không cần thư viện này.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

from lab03 import contracts, embed, run
from lab03.app.service import LABELS
from lab03.data import virecax
from lab03.learners.encoder import Encoder, FrozenEncoder
from lab03.strategies.common import cfg_value, dev_macro_f1, rows, train_initial

SCHEMA_VERSION = 1
WEIGHTS_FILE = "head.pt"
META_FILE = "meta.json"
DATASET, LEARNER, HEAD, DIM, POOLING = "virecax", "distilbert-cnn", "cnn", 768, "mean"


class CheckpointError(RuntimeError):
    """Checkpoint thiếu, hỏng hoặc không khớp cấu hình. Thông báo bằng tiếng Anh, hiển thị được."""


def _root_path(*parts: str) -> Path:
    return contracts.ROOT.joinpath(*parts)


def default_cache() -> Path:
    return _root_path("cache", f"{DATASET}_distilbert.npy")


def default_manifest() -> Path:
    return _root_path("manifests", f"cache_{DATASET}_distilbert.json")


def _cache_manifest(path: Path | None) -> dict[str, Any]:
    path = Path(path) if path else default_manifest()
    if not path.is_file():
        raise CheckpointError(f"Cache manifest not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- schema
def expected_fields(manifest: dict[str, Any]) -> dict[str, Any]:
    """Các trường phải khớp tuyệt đối thì app mới dùng được trọng số."""
    return {"schema_version": SCHEMA_VERSION, "dataset": DATASET, "labels": list(LABELS), "n_classes": len(LABELS),
            "head": HEAD, "dim": DIM, "pooling": POOLING, "max_length": embed.MAX_LENGTH,
            "backbone": manifest["backbone"], "hf_revision": manifest["hf_revision"]}


# khóa -> kiểu: giá trị mà việc nạp lại và backend (#67) cần đọc
REQUIRED_VALUES = {"seed": int, "lr": float, "minibatch": int, "batch_epochs": int, "f1_dev": float,
                   "train_sec": float, "weights_sha256": str, "cache_npy_sha256": str, "cache_ids_sha256": str}


def read_meta(path: str | Path, manifest: Path | None = None) -> dict[str, Any]:
    """Đọc và kiểm `meta.json` cùng SHA-256 của trọng số. Không cần torch."""
    path = Path(path)
    if not path.is_dir():
        raise CheckpointError(f"Checkpoint directory not found: {path}")
    for name in (META_FILE, WEIGHTS_FILE):
        if not (path / name).is_file():
            raise CheckpointError(f"Checkpoint {path} has no {name}")
    try:
        meta = json.loads((path / META_FILE).read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointError(f"{path / META_FILE} is not valid JSON: {exc}") from exc
    if not isinstance(meta, dict):
        raise CheckpointError(f"{path / META_FILE} must hold a JSON object")

    for key, want in expected_fields(_cache_manifest(manifest)).items():
        if meta.get(key) != want:
            raise CheckpointError(f"Checkpoint {path}: `{key}` is {meta.get(key)!r}, expected {want!r}")
    for key, kind in REQUIRED_VALUES.items():
        value = meta.get(key)
        if not isinstance(value, (int, float) if kind is float else kind) or isinstance(value, bool):
            raise CheckpointError(f"Checkpoint {path}: `{key}` is missing or not a {kind.__name__}")
    # NaN lọt qua mọi phép so sánh, nên S2 (#67) sẽ quyết định sai nếu nhận giá trị này
    if not 0.0 <= meta["f1_dev"] <= 1.0:
        raise CheckpointError(f"Checkpoint {path}: `f1_dev` must be a finite number in [0, 1], got {meta['f1_dev']}")
    if embed.sha256_file(path / WEIGHTS_FILE) != meta["weights_sha256"]:
        raise CheckpointError(f"Checkpoint {path}: {WEIGHTS_FILE} does not match `weights_sha256` in {META_FILE}")
    return meta


# ---------------------------------------------------------------- lưu / nạp
def save_checkpoint(path: str | Path, state: dict[str, Any], meta: dict[str, Any],
                    overwrite: bool = False) -> dict[str, Any]:
    """Ghi `state` (từ `learner.snapshot()`) và `meta`; trả meta kèm `weights_sha256`.

    `meta.json` được ghi sau cùng, nên một lần ghi dở không nạp được.
    """
    import torch

    path = Path(path)
    if not overwrite and any((path / name).exists() for name in (WEIGHTS_FILE, META_FILE)):
        raise CheckpointError(f"Checkpoint {path} already exists; pass --overwrite to replace it")
    path.mkdir(parents=True, exist_ok=True)
    (path / META_FILE).unlink(missing_ok=True)
    buffer = io.BytesIO()
    torch.save(state, buffer)
    (path / WEIGHTS_FILE).write_bytes(buffer.getvalue())
    meta = {**meta, "weights_sha256": hashlib.sha256(buffer.getvalue()).hexdigest()}
    (path / META_FILE).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def _ids_file(cache: Path) -> Path:
    return cache.with_name(cache.stem + ".ids.json")


def _check_cache(cache: Path) -> None:
    ids = _ids_file(cache)
    for needed in (cache, ids):
        if not needed.is_file():
            raise CheckpointError(f"Embedding cache file not found: {needed}")
    # đầu CNN nhận vector dài bao nhiêu cũng chạy, nên phải kiểm số chiều ở đây
    shape = np.load(cache, mmap_mode="r").shape
    if len(shape) != 2 or shape[1] != DIM:
        raise CheckpointError(f"Embedding cache {cache.name} has shape {shape}, expected (n, {DIM})")


def _check_cache_digests(cache: Path, meta: dict[str, Any]) -> None:
    """Cache và file ids phải đúng là hai file đã dùng khi tạo checkpoint.

    Cache khác cùng shape, hoặc ids bị thay, vẫn nạp được nhưng gán nhầm vector cho văn bản.
    """
    for file, key in ((cache, "cache_npy_sha256"), (_ids_file(cache), "cache_ids_sha256")):
        if embed.sha256_file(file) != meta[key]:
            raise CheckpointError(f"{file} does not match `{key}` of the checkpoint; "
                                  "use the cache it was built with, or create the checkpoint again")


def load_checkpoint(path: str | Path, cache: str | Path | None = None, encoder: Encoder | None = None,
                    manifest: Path | None = None):
    """Trả `(TransformerLearner, meta)` với trọng số đã nạp và optimizer Adam mới.

    `cache` mặc định `cache/virecax_distilbert.npy`; `encoder` mặc định là encoder đóng băng của cache
    (#65, chỉ tải DistilBERT khi gặp tin ngoài cache).
    Trạng thái RNG của dropout và thứ tự minibatch không được lưu, bắt đầu lại từ `seed`.
    """
    meta = read_meta(path, manifest)
    cache = Path(cache) if cache else default_cache()
    _check_cache(cache)
    _check_cache_digests(cache, meta)
    try:
        import torch
        from lab03.learners.transformer import TransformerLearner
    except ImportError as exc:
        raise CheckpointError("torch is required to load a checkpoint: pip install -r requirements-gpu.txt") from exc

    encoder = encoder or FrozenEncoder.from_manifest(manifest or default_manifest())
    learner = TransformerLearner(cache, n_classes=meta["n_classes"], head=meta["head"], seed=meta["seed"],
                                 lr=meta["lr"], minibatch=meta["minibatch"], encoder=encoder)
    try:
        learner.restore(torch.load(Path(path) / WEIGHTS_FILE, map_location="cpu", weights_only=True))
    except Exception as exc:  # file hỏng hoặc khóa/kích thước không khớp đầu CNN
        raise CheckpointError(f"Cannot load {Path(path) / WEIGHTS_FILE}: {exc}") from exc
    return learner, meta


# ---------------------------------------------------------------- tạo v0
def torch_num_threads() -> int:
    """Số luồng intra-op torch đang dùng. Cùng seed và cache, đổi số này là đổi trọng số v0 (#69)."""
    import torch

    return int(torch.get_num_threads())


def create_v0(config_path: str | Path, seed: int, out: str | Path, overwrite: bool = False) -> dict[str, Any]:
    """Huấn luyện v0 trên `stream.init` (như `strategies.common.init_version`), lưu, nạp lại và đối chiếu."""
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if cfg.get("dataset") != DATASET or cfg.get("learner") != LEARNER:
        raise CheckpointError(f"{config_path}: expected `dataset: {DATASET}` and `learner: {LEARNER}`")
    out = Path(out)
    if not overwrite and any((out / name).exists() for name in (WEIGHTS_FILE, META_FILE)):
        raise CheckpointError(f"Checkpoint {out} already exists; pass --overwrite to replace it")  # trước khi học
    manifest = _cache_manifest(None)

    run.set_seed(seed)
    splits = contracts.Splits.load(DATASET)
    if splits.label_names != list(LABELS):
        raise CheckpointError(f"Dataset labels are {splits.label_names}, expected {list(LABELS)}")
    stream = contracts.Stream.load(contracts.stream_path(DATASET, seed))
    cache = default_cache()
    _check_cache(cache)
    cache_sha = embed.sha256_file(cache)
    # manifest quyết định backbone/revision ghi vào checkpoint và dùng để mã hóa tin mới,
    # nên cache phải đúng là cache của manifest đó
    if cache_sha != manifest.get("npy_sha256"):
        raise CheckpointError(f"{cache} does not match `npy_sha256` in {default_manifest()}; use that cache, "
                              "or recompute cache and manifest together with `python -m lab03.embed`")
    learner = run.make_learner(cfg, splits.n_classes, seed)

    texts, labels = rows(splits.train, stream.init)
    dev_texts = splits.dev["text"].astype(str).tolist()
    started = time.perf_counter()
    info = train_initial(learner, texts, labels, dev_texts, splits.dev["label"].tolist(),
                         cfg_value(cfg, "init_epochs"), cfg_value(cfg, "init_patience"))
    train_sec = time.perf_counter() - started
    threads = torch_num_threads()  # chỉ ghi lại, không cố định
    dev_probs = learner.predict_proba(dev_texts)

    environment = run.run_meta()
    meta = {
        **expected_fields(manifest),
        "seed": seed,
        "lr": float(learner.lr),
        "minibatch": int(learner.minibatch),
        "init_epochs": int(cfg_value(cfg, "init_epochs")),
        "init_patience": int(cfg_value(cfg, "init_patience")),
        "batch_epochs": int(cfg_value(cfg, "batch_epochs")),
        "epochs_run": info["epochs_run"],
        "best_epoch": info["best_epoch"],
        "best_dev_loss": info["best_dev_loss"],
        "f1_dev": dev_macro_f1(dev_probs, splits.dev["label"].to_numpy(dtype=int)),
        "train_sec": round(train_sec, 3),
        "torch_num_threads": threads,  # tùy chọn khi đọc: checkpoint tạo trước đó không có khóa này
        "n_init": len(stream.init),
        "config": cfg,
        "dataset_manifest_sha256": run.manifest_sha256(DATASET),
        "cache_npy_sha256": cache_sha,
        "cache_ids_sha256": embed.sha256_file(_ids_file(cache)),
        "commit": environment["commit"],
        "dirty": environment["dirty"],
        "python": environment["python"],
        "libraries": environment["libraries"],
    }
    meta = save_checkpoint(out, learner.snapshot(), meta, overwrite=overwrite)

    reloaded, _ = load_checkpoint(out, cache=cache)
    if not np.array_equal(reloaded.predict_proba(dev_texts), dev_probs):
        raise CheckpointError("Reloaded checkpoint gives different dev probabilities")
    return meta


# ---------------------------------------------------------------- kiểm checkpoint trên máy đang dùng
def synthetic_post() -> str:
    """Tin tổng hợp đúng mẫu 21 trường (K5), không lấy từ dữ liệu thật nên không có trong cache."""
    fields = " ".join(f"{caption}: tin tổng hợp để kiểm tra [SEP]" for caption, _ in virecax.FIELDS)
    return "[CLS] " + fields


def check(path: str | Path, cache: str | Path | None = None, encoder: Encoder | None = None) -> np.ndarray:
    """Nạp hai lần, chấm một tin tổng hợp ngoài cache và so xác suất. Trả mảng (3,)."""
    post = synthetic_post()
    probs = [load_checkpoint(path, cache=cache, encoder=encoder)[0].predict_proba([post]) for _ in range(2)]
    if not np.array_equal(probs[0], probs[1]):
        raise CheckpointError("Two loads of the same checkpoint give different probabilities")
    return probs[0][0]


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Create or check the app's initial checkpoint (L-O2b).")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", type=Path, help="create v0 from this config")
    mode.add_argument("--check", type=Path, metavar="DIR", help="load DIR and score a synthetic posting")
    p.add_argument("--seed", type=int, help="required with --config")
    p.add_argument("--out", type=Path, help="checkpoint directory, required with --config")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)
    if args.config and (args.seed is None or args.out is None):
        p.error("--config needs --seed and --out")

    try:
        if args.check:
            probs = check(args.check)
            print("Synthetic posting: " + ", ".join(f"{name}={value:.6f}" for name, value in zip(LABELS, probs)))
            print("PASS")
        else:
            meta = create_v0(args.config, args.seed, args.out, overwrite=args.overwrite)
            print(f"Wrote {args.out}: dev Macro F1 {meta['f1_dev']:.6f}, {meta['epochs_run']} epochs "
                  f"(best {meta['best_epoch']}), {meta['train_sec']:.1f} s "
                  f"with {meta['torch_num_threads']} torch threads; "
                  "reload gives identical dev probabilities")
    except (CheckpointError, FileNotFoundError) as exc:  # thiếu data/, streams/ hoặc manifest
        raise SystemExit(f"Error: {exc}") from None


if __name__ == "__main__":
    main()
