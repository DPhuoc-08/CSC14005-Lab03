"""Mã hóa tin chưa có trong cache cho đầu CNN (issue #65, L-O2a · Khang).

Cùng encoder đóng băng, cùng biến đổi chuỗi và cùng pooling như `lab03.embed` (#28): 512 token, vector 768 chiều.
Đầu vào là chuỗi đã chuẩn hóa và ghép trường theo mẫu của `data/virecax.py` (K5).

    from lab03.learners.encoder import FrozenEncoder
    learner = TransformerLearner(cache, n_classes=3, encoder=FrozenEncoder.from_manifest())

Kiểm trên cache thật (cần `data/virecax/`, `cache/`, torch; không đọc nhãn, không in văn bản):

    python -m lab03.learners.encoder --cache cache/virecax_distilbert.npy --split dev -n 20

torch và transformers chỉ được import khi thật sự mã hóa, để CI trên CPU không cần hai thư viện này.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Callable, Mapping, MutableMapping, Sequence

import numpy as np

from lab03 import embed
from lab03.contracts import DATA_DIR, ROOT
from lab03.data import virecax

Encoder = Callable[[Sequence[str]], np.ndarray]  # n chuỗi -> mảng float32 (n, dim), cùng thứ tự

DEFAULT_MANIFEST = embed.MANIFESTS_DIR / "cache_virecax_distilbert.json"
CAPTIONS = tuple(caption for caption, _ in virecax.FIELDS)
REQUIRED_CAPTIONS = ("tiêu đề", "mô tả")  # title, body
_HEAD, _TAIL = "[CLS] ", " [SEP]"


class InvalidPostError(ValueError):
    """Tin ngoài cache không hợp lệ. Thông báo chỉ nêu vị trí và lý do, không chứa văn bản tin."""


# ---------------------------------------------------------------- kiểm đầu vào
def post_problem(text: object) -> str | None:
    """Lý do tin không hợp lệ, hoặc None. Tin dài hơn 512 token vẫn hợp lệ (được cắt như lúc huấn luyện)."""
    if not isinstance(text, str):
        return "not a string"
    if not (text.startswith(_HEAD) and text.endswith(_TAIL)):
        return "not in the field template"
    parts = text[len(_HEAD):-len(_TAIL)].split(_TAIL + " ")
    if len(parts) != len(CAPTIONS) or any(not p.startswith(f"{c}: ") for c, p in zip(CAPTIONS, parts)):
        return "not in the field template"
    values = {c: p[len(c) + 2:].strip() for c, p in zip(CAPTIONS, parts)}
    empty = [raw for caption, raw in virecax.FIELDS if caption in REQUIRED_CAPTIONS and not values[caption]]
    if empty:
        return "missing required field(s): " + ", ".join(empty)
    return None


# ---------------------------------------------------------------- cấp vector
def _check_vectors(vectors: object, n: int, dim: int, source: str = "encoder") -> np.ndarray:
    if not isinstance(vectors, np.ndarray) or vectors.shape != (n, dim):
        raise ValueError(f"{source} must give an array of shape ({n}, {dim}), "
                         f"got {getattr(vectors, 'shape', type(vectors).__name__)}")
    if vectors.dtype != np.float32:
        raise ValueError(f"{source} must give float32, got {vectors.dtype}")
    if not np.isfinite(vectors).all():
        raise ValueError(f"{source} gave NaN or infinite values")
    return vectors


def gather_vectors(texts: Sequence[str], index: Mapping[str, int], cached: np.ndarray,
                   extra: MutableMapping[str, np.ndarray], encoder: Encoder) -> np.ndarray:
    """Mảng float32 (len(texts), dim) theo đúng thứ tự `texts`.

    Khóa là SHA1 của văn bản gốc: lấy từ cache (`index` → hàng của `cached`), rồi từ `extra` (đã mã hóa trước
    đó), còn lại mới gọi `encoder`, mỗi văn bản một lần. Một tin không hợp lệ thì cả lượt bị từ chối và
    `extra` không đổi.
    """
    keys, new = [], {}  # new: sha1 -> (vị trí đầu tiên, văn bản)
    for i, text in enumerate(texts):
        if not isinstance(text, str):
            raise InvalidPostError(f"invalid post(s): position {i}: not a string")
        key = hashlib.sha1(text.encode("utf-8")).hexdigest()
        keys.append(key)
        if key not in index and key not in extra:
            new.setdefault(key, (i, text))

    if new:
        problems = [f"position {i}: {why}" for i, text in new.values() if (why := post_problem(text))]
        if problems:
            raise InvalidPostError("invalid post(s): " + "; ".join(problems))
        vectors = _check_vectors(encoder([text for _, text in new.values()]), len(new), cached.shape[1])
        for key, vector in zip(new, vectors):
            extra[key] = vector.copy()

    out = np.empty((len(keys), cached.shape[1]), dtype=np.float32)
    for i, key in enumerate(keys):
        out[i] = cached[index[key]] if key in index else extra[key]
    return out


class FrozenEncoder:
    """Encoder đóng băng của cache, nạp ở lần gọi đầu tiên."""

    def __init__(self, backbone: str, revision: str | None = None, device: str = "cpu", batch_size: int = 8):
        self.backbone = backbone
        self.revision = revision
        self.device = device
        self.batch_size = batch_size
        self._model = self._tokenizer = None

    @classmethod
    def from_manifest(cls, path: str | Path = DEFAULT_MANIFEST, **kwargs) -> "FrozenEncoder":
        """Cùng backbone và revision đã dùng để tính cache (`manifests/cache_<ds>_<bb>.json`)."""
        manifest = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(manifest["backbone"], revision=manifest["hf_revision"], **kwargs)

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        if self._model is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.backbone, revision=self.revision)
            self._model = embed.load_encoder(self.backbone, self.device, revision=self.revision)[0]
        return embed.embed_texts(self._model, self._tokenizer, [embed.prepare_text(t) for t in texts],
                                 batch_size=self.batch_size, device=self.device)


# ---------------------------------------------------------------- kiểm trên cache thật
def main(argv: Sequence[str] | None = None) -> None:
    """Mã hóa lại `n` tin đã cache và so vector; kiểm quy tắc đầu vào trên cả tập."""
    import pandas as pd

    p = argparse.ArgumentParser(description="Re-encode cached posts and compare with the cache (L-O2a).")
    p.add_argument("--cache", type=Path, default=ROOT / "cache" / "virecax_distilbert.npy")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--split", choices=("train", "dev"), default="dev")
    p.add_argument("-n", type=int, default=20)
    p.add_argument("--atol", type=float, default=1e-4)
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)

    texts = pd.read_parquet(DATA_DIR / "virecax" / f"{args.split}.parquet", columns=["text"])["text"].tolist()
    rejected = sum(post_problem(t) is not None for t in texts)
    print(f"Input rule: {rejected} of {len(texts)} {args.split} posts would be rejected if uncached")

    matrix = np.load(args.cache)
    records = json.loads(args.cache.with_name(args.cache.stem + ".ids.json").read_text(encoding="utf-8"))
    index = {r["sha1"]: i for i, r in enumerate(records)}
    picked = [texts[i] for i in np.linspace(0, len(texts) - 1, min(args.n, len(texts)), dtype=int)]
    cached = matrix[[index[embed.sha1(t)] for t in picked]]
    fresh = FrozenEncoder.from_manifest(args.manifest, device=args.device)(picked)
    try:  # NaN làm mọi phép so sánh sai thành False, nên phải kiểm cả hai phía trước khi tính sai số
        _check_vectors(cached, len(picked), matrix.shape[-1], "cache")
        _check_vectors(fresh, len(picked), matrix.shape[-1])
    except ValueError as exc:
        raise SystemExit(f"FAIL: {exc}") from None
    diff = float(np.abs(fresh - cached).max())
    print(f"Re-encoded {len(picked)} cached posts: dtype {fresh.dtype}, shape {fresh.shape}, "
          f"max |diff| = {diff:.3e} (atol {args.atol:g})")
    if not diff <= args.atol:
        raise SystemExit("FAIL: re-encoded vectors differ from the cache")
    print("PASS")


if __name__ == "__main__":
    main()
