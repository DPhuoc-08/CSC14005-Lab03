"""Tính cache embedding bằng encoder đóng băng (issue #28, L-M1a · Phước).

Chạy một lần trên GPU cho mỗi cặp (dataset, backbone); mọi lần chạy sau đọc cache trên CPU.

    python -m lab03.embed --dataset virecax --backbone distilbert-base-multilingual-cased --out cache/

Đầu ra:
- `cache/<ds>_<bb>.npy`: float32, N × hidden (768), thứ tự train → dev → test.
- `cache/<ds>_<bb>.ids.json`: danh sách `{"id", "sha1", "n_tokens"}` cùng thứ tự với `.npy`;
  `n_tokens` là số token **trước khi cắt** (L-A1 dùng để biết tin nào bị cắt).
- `manifests/cache_<ds>_<bb>.json`: schema ở issue #28.

Quy ước theo code gốc (plan 3b-B, commit 223137a):
- Chuỗi: bỏ `[CLS]`, đổi `[SEP]` thành `</s>` (`baseline/my_datasets.py:28`, K5).
- Token hóa: `add_special_tokens=True`, `max_length=512`, `truncation=True`, `padding="max_length"`
  (`my_datasets.py:29`).
- DistilBERT: trung bình `last_hidden_state` trên cả 512 vị trí, tính cả padding (`models.py:106`, D6).
  Backbone khác (ViSoBERT): `pooler_output` (`models.py:107-108`).
- `eval()`, fp32, `torch.no_grad()` (K3).
- Trọng số không có trong checkpoint (ViSoBERT thiếu `pooler.dense.*`, kiểm 20/11) được transformers khởi tạo
  ngẫu nhiên. Code gốc dùng đúng pooler ngẫu nhiên đó, đóng băng, không đặt seed (`models.py:68-71, 107-108`).
  Ở đây khởi tạo với seed cố định `INIT_SEED` để cache tái lập được (K9); manifest ghi seed, danh sách khóa
  thiếu và SHA-256 của phần khởi tạo. Chỉ chấp nhận thiếu khóa `pooler.*`.

Chỉ đọc cột `text`; không đọc nhãn, nhất là nhãn test.
torch và transformers import trong hàm, để CI trên CPU không cần hai thư viện này.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from lab03.contracts import ROOT, SPLITS, Splits

MAX_LENGTH = 512
INIT_SEED = 0   # seed khởi tạo trọng số thiếu trong checkpoint (K9)
ALLOWED_MISSING_PREFIX = "pooler."
DEFAULT_BATCH_SIZE = 64
MANIFESTS_DIR = ROOT / "manifests"

# Tên ngắn của backbone trong tên file cache (issue #28, bước 1).
SHORT_NAMES = {
    "distilbert-base-multilingual-cased": "distilbert",
    "uitnlp/visobert": "visobert",
}


def short_name(backbone: str) -> str:
    if backbone not in SHORT_NAMES:
        raise ValueError(f"Unknown backbone {backbone!r}; known: {sorted(SHORT_NAMES)}. "
                         "Pass --short-name to use another model.")
    return SHORT_NAMES[backbone]


def prepare_text(text: str) -> str:
    """Biến đổi chuỗi như code gốc trước khi token hóa (`baseline/my_datasets.py:28`)."""
    return text.replace("[CLS]", "").replace("[SEP]", "</s>")


def sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_encoder(backbone: str, device: str = "cpu",
                 revision: str | None = None) -> tuple[Any, list[str], str | None]:
    """Nạp encoder đóng băng; trọng số thiếu trong checkpoint được khởi tạo với seed `INIT_SEED` (K9).

    `revision` ghim bản trên Hugging Face (None = bản mới nhất), dùng khi mã hóa tin mới (#65).
    Trả (model, khóa thiếu, SHA-256 của các tensor được khởi tạo ngẫu nhiên hoặc None). RNG chung không bị đổi.
    """
    import torch
    from transformers import AutoModel

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(INIT_SEED)
        model, info = AutoModel.from_pretrained(backbone, revision=revision, torch_dtype=torch.float32,
                                                output_loading_info=True)
    missing = sorted(info.get("missing_keys", []))
    bad = [k for k in missing if not k.startswith(ALLOWED_MISSING_PREFIX)]
    if bad:
        raise ValueError(f"{backbone}: weights missing from the checkpoint outside the pooler: {bad}")
    init_sha = None
    if missing:
        state = model.state_dict()
        h = hashlib.sha256()
        for k in missing:
            h.update(k.encode("utf-8"))
            h.update(state[k].detach().cpu().contiguous().numpy().tobytes())
        init_sha = h.hexdigest()
    model = model.to(device)
    model.requires_grad_(False)
    return model, missing, init_sha


def pooling_for(model: Any) -> str:
    """'mean' cho DistilBERT, 'pooler' cho backbone khác, như nhánh if ở `models.py:105-108`."""
    return "mean" if model.config.model_type == "distilbert" else "pooler"


def count_tokens(tokenizer: Any, texts: Sequence[str]) -> list[int]:
    """Số token của từng chuỗi đã biến đổi, có token đặc biệt, chưa cắt."""
    enc = tokenizer(list(texts), add_special_tokens=True, truncation=False)
    return [len(ids) for ids in enc["input_ids"]]


def embed_texts(model: Any, tokenizer: Any, texts: Sequence[str], batch_size: int = DEFAULT_BATCH_SIZE,
                device: str = "cpu", max_length: int = MAX_LENGTH) -> np.ndarray:
    """Vector của từng chuỗi (đã qua `prepare_text`), shape (len(texts), hidden_size), float32."""
    import torch

    pooling = pooling_for(model)
    model.eval()
    out = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            chunk = list(texts[start:start + batch_size])
            enc = tokenizer(chunk, add_special_tokens=True, max_length=max_length, truncation=True,
                            padding="max_length", return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            result = model(**enc)
            if pooling == "mean":
                vec = result.last_hidden_state.mean(dim=1)  # cả padding, đúng D6
            else:
                if getattr(result, "pooler_output", None) is None:
                    raise ValueError(f"{model.config.model_type} has no pooler_output")
                vec = result.pooler_output
            out[start:start + len(chunk)] = vec.float().cpu().numpy()
    return out


def build_cache(splits: Splits, backbone: str, out_dir: Path, bb: str | None = None,
                batch_size: int = DEFAULT_BATCH_SIZE, device: str | None = None,
                manifest_dir: Path = MANIFESTS_DIR, max_length: int = MAX_LENGTH) -> dict[str, Any]:
    """Tính cache cho cả ba tập của một dataset, ghi .npy, .ids.json và manifest. Trả manifest."""
    import torch
    import transformers
    from transformers import AutoTokenizer

    bb = bb or short_name(backbone)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir, manifest_dir = Path(out_dir), Path(manifest_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(backbone)
    model, missing, init_sha = load_encoder(backbone, device)
    if missing:
        print(f"{backbone}: {missing} not in the checkpoint; initialised with seed {INIT_SEED} (K9)")

    frames = {"train": splits.train, "dev": splits.dev, "test": splits.test}
    all_ids = [i for split in SPLITS for i in frames[split]["id"].astype(str)]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("ids overlap between splits; cache rows would be ambiguous")

    started = time.perf_counter()
    vectors, records, truncated = [], [], {}
    for split in SPLITS:
        df = frames[split]
        raw = df["text"].astype(str).tolist()
        prepared = [prepare_text(t) for t in raw]
        n_tokens = count_tokens(tokenizer, prepared)
        truncated[split] = float(np.mean([n > max_length for n in n_tokens])) if n_tokens else 0.0
        vectors.append(embed_texts(model, tokenizer, prepared, batch_size=batch_size, device=device,
                                   max_length=max_length))
        records += [{"id": i, "sha1": sha1(t), "n_tokens": n}
                    for i, t, n in zip(df["id"].astype(str), raw, n_tokens)]
        print(f"{splits.dataset}/{split}: {len(df)} texts, truncated {truncated[split]:.2%}")
    minutes = (time.perf_counter() - started) / 60

    matrix = np.concatenate(vectors, axis=0).astype(np.float32)
    stem = f"{splits.dataset}_{bb}"
    npy_path = out_dir / f"{stem}.npy"
    np.save(npy_path, matrix)
    (out_dir / f"{stem}.ids.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")

    dataset_manifest = manifest_dir / f"{splits.dataset}.json"
    manifest = {
        "dataset": splits.dataset,
        "backbone": backbone,
        "hf_revision": getattr(model.config, "_commit_hash", None),
        "missing_keys": missing,
        "random_init_seed": INIT_SEED if missing else None,
        "random_init_sha256": init_sha,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "n": int(matrix.shape[0]),
        "dim": int(matrix.shape[1]),
        "npy_sha256": sha256_file(npy_path),
        "dataset_manifest_sha256": sha256_file(dataset_manifest) if dataset_manifest.exists() else None,
        "minutes": round(minutes, 2),
        "truncated_frac": {k: round(v, 6) for k, v in truncated.items()},
    }
    (manifest_dir / f"cache_{stem}.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {npy_path} ({matrix.shape[0]} x {matrix.shape[1]}) in {minutes:.1f} min")
    return manifest


def load_cache(dataset: str, bb: str, cache_dir: Path) -> tuple[np.ndarray, dict[str, int]]:
    """Đọc cache: trả ma trận và ánh xạ id → số dòng (L-M1b dùng)."""
    cache_dir = Path(cache_dir)
    matrix = np.load(cache_dir / f"{dataset}_{bb}.npy")
    records = json.loads((cache_dir / f"{dataset}_{bb}.ids.json").read_text(encoding="utf-8"))
    if len(records) != matrix.shape[0]:
        raise ValueError(f"cache rows ({matrix.shape[0]}) != ids ({len(records)})")
    return matrix, {r["id"]: k for k, r in enumerate(records)}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compute frozen-encoder embedding cache (L-M1a).")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--backbone", required=True, help="Hugging Face model id")
    parser.add_argument("--out", type=Path, default=ROOT / "cache")
    parser.add_argument("--short-name", default=None, help="override <bb> in file names")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    args = parser.parse_args(argv)
    build_cache(Splits.load(args.dataset), args.backbone, args.out, bb=args.short_name,
                batch_size=args.batch_size, device=args.device)


if __name__ == "__main__":
    main()
