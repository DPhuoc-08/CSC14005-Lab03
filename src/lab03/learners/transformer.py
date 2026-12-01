"""Learner transformer: đầu CNN của DistilBERT-CNN học trên vector đã cache (issue #8, L-M1b · Khang).

Encoder (DistilBERT hoặc ViSoBERT) bị đóng băng và đã được tính một lần ở `lab03.embed` (#28), nên ở đây chỉ còn
đầu nhỏ được huấn luyện, chạy được trên CPU: `cnn` (`baseline/models.py:84-128`) hoặc `lstm` (#30, giữ D14).

Văn bản ngoài cache chỉ chấm được khi truyền `encoder` (#65, `learners/encoder.py`).

Theo giao diện `contracts.Learner`. `snapshot()` trả bản sao `state_dict` của đầu (trên CPU);
optimizer không nằm trong snapshot, dùng `reset_optimizer()` để tạo Adam mới.

Import torch nằm trong hàm để module này vẫn import được trên CI không cài torch.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from lab03.learners.encoder import Encoder, gather_vectors

PREDICT_BATCH = 256  # chỉ ảnh hưởng tốc độ, không ảnh hưởng kết quả (eval, không dropout) với đầu độc lập từng tin
COUPLED_HEADS = ("lstm",)  # đầu mà các tin trong một lô ảnh hưởng nhau (D14), nên predict dùng đúng minibatch


def text_sha1(text: str) -> str:
    """Khóa tra cache: SHA1 của văn bản gốc (cột `text` của parquet), mã hóa UTF-8.

    `lab03.embed` (#28) phải băm đúng cách này khi ghi `<ds>_<bb>.ids.json`.
    """
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def ids_path(cache: str | Path) -> Path:
    """cache/<ds>_<bb>.npy -> cache/<ds>_<bb>.ids.json"""
    cache = Path(cache)
    return cache.with_name(cache.stem + ".ids.json")


# ---------------------------------------------------------------- các đầu phân loại
def _build_cnn(dim: int, n_classes: int):
    """Đầu CNN đúng `baseline/models.py:84-128`: vector `dim` chiều được coi là chuỗi 1 kênh."""
    from torch import nn

    return nn.Sequential(
        nn.Unflatten(1, (1, dim)),                 # (B, dim) -> (B, 1, dim)
        nn.Conv1d(1, 64, kernel_size=64, padding=64),
        nn.ReLU(),
        nn.Conv1d(64, 32, kernel_size=32, padding=32),
        nn.ReLU(),
        nn.AdaptiveMaxPool1d(1),                   # max pool toàn chuỗi
        nn.Flatten(),                              # (B, 32)
        nn.Linear(32, 512),
        nn.Dropout(0.4),
        nn.ReLU(),
        nn.Linear(512, 256),
        nn.Dropout(0.4),
        nn.ReLU(),
        nn.Linear(256, n_classes),
        nn.LogSoftmax(dim=1),
    )


def _build_lstm(dim: int, n_classes: int):
    """Đầu LSTM đúng `baseline/models.py:74-83, 95-128` (ViSoBERT-LSTM của paper).

    Giữ nguyên hành vi của code gốc (D14): đầu vào (B, dim) là tensor 2 chiều, nên `nn.LSTM` coi nó là MỘT
    chuỗi không có batch, dài B và mỗi bước có `dim` đặc trưng. Cả minibatch là một chuỗi, nên kết quả của
    tin i phụ thuộc vào các tin đứng trước nó trong cùng minibatch (và LSTM đọc theo thứ tự đó). Vì vậy
    `predict_proba` phải chia theo thứ tự tập dữ liệu với minibatch 32, không xáo.

    Giới hạn khi so với Bảng 16: thứ tự không xáo lấy từ baseline offline (`baseline/functions.py:evaluate`);
    hệ thống online đã công bố (`system/processor/model_2n.py:378-398, 595-621`) chấm dev/test bằng `DataLoader`
    có `shuffle=True` (minibatch 32), và `system/config.yaml` đặt `cls_padding: 400` cho ViSoBERT (cache dùng 512).
    """
    from torch import nn

    class FirstOutput(nn.Module):
        """Lấy `output` của LSTM, bỏ `(h_n, c_n)`."""

        def __init__(self, lstm: nn.LSTM):
            super().__init__()
            self.lstm = lstm

        def forward(self, x):
            return self.lstm(x)[0]

    return nn.Sequential(
        FirstOutput(nn.LSTM(dim, 128, num_layers=1, batch_first=True)),   # (B, dim) -> (B, 128)
        FirstOutput(nn.LSTM(128, 128, num_layers=1, batch_first=True)),   # (B, 128) -> (B, 128)
        nn.Linear(128, 512),
        nn.Dropout(0.4),
        nn.ReLU(),
        nn.Linear(512, 256),
        nn.Dropout(0.4),
        nn.ReLU(),
        nn.Linear(256, n_classes),
        nn.LogSoftmax(dim=1),
    )


# Thêm đầu mới chỉ cần thêm một builder vào bảng này (lstm: #30).
_HEAD_BUILDERS: dict[str, Callable[[int, int], Any]] = {"cnn": _build_cnn, "lstm": _build_lstm}


def _build_head(head: str, dim: int, n_classes: int):
    if head not in _HEAD_BUILDERS:
        raise ValueError(f"Unknown head {head!r}; available: {sorted(_HEAD_BUILDERS)}")
    return _HEAD_BUILDERS[head](dim, n_classes)


# ---------------------------------------------------------------- learner
class TransformerLearner:
    """Đầu phân loại học trên vector cache, theo giao diện `contracts.Learner`.

    `cache` là đường dẫn `cache/<ds>_<bb>.npy` (float32, N x dim); file `.ids.json` cùng tên
    (danh sách `{"id", "sha1", "n_tokens"}` theo đúng thứ tự hàng) nằm cạnh nó.
    Seed quyết định khởi tạo trọng số, thứ tự minibatch và mặt nạ dropout, và không đụng tới
    RNG toàn cục của torch.

    `encoder` (ví dụ `FrozenEncoder.from_manifest()`) mã hóa văn bản không có trong cache; vector mới được nhớ
    trong RAM theo SHA1. Không truyền thì văn bản ngoài cache báo `KeyError` như đường chạy thí nghiệm.
    """

    def __init__(self, cache: str | Path, n_classes: int, head: str = "cnn", seed: int = 0,
                 lr: float = 1e-3, minibatch: int = 32, num_threads: int | None = None,
                 encoder: Encoder | None = None):
        import torch

        if num_threads is not None:
            torch.set_num_threads(num_threads)

        self.n_classes = n_classes
        self.head_name = head
        self.seed = seed
        self.lr = lr
        self.minibatch = minibatch

        self._vectors, self._index = self._load_cache(Path(cache))
        self._tensor = torch.from_numpy(self._vectors)  # dùng chung bộ nhớ, không chép
        self.encoder = encoder
        self._extra: dict[str, np.ndarray] = {}  # sha1 -> vector của văn bản ngoài cache

        # Khởi tạo trọng số theo seed, giữ RNG toàn cục nguyên vẹn.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.head = _build_head(head, self._vectors.shape[1], n_classes)
            self._dropout_state = torch.get_rng_state()  # dòng RNG riêng cho dropout
        self._shuffle_gen = torch.Generator().manual_seed(seed)
        self.reset_optimizer()

    # ---- cache
    @staticmethod
    def _load_cache(cache: Path) -> tuple[np.ndarray, dict[str, int]]:
        vectors = np.load(cache)
        if vectors.ndim != 2:
            raise ValueError(f"Cache {cache.name}: expected a 2-D array, got shape {vectors.shape}")
        entries = json.loads(ids_path(cache).read_text(encoding="utf-8"))
        if len(entries) != len(vectors):
            raise ValueError(f"Cache {cache.name}: {len(vectors)} vectors but {len(entries)} ids entries")
        index: dict[str, int] = {}
        for i, entry in enumerate(entries):
            index.setdefault(entry["sha1"], i)  # văn bản trùng nhau dùng chung vector đầu tiên
        return np.ascontiguousarray(vectors, dtype=np.float32), index

    def _rows(self, texts: Sequence[str]) -> list[int]:
        rows, missing = [], 0
        for text in texts:
            row = self._index.get(text_sha1(text))
            if row is None:
                missing += 1
            rows.append(row)
        if missing:
            # Không đưa văn bản vào thông báo lỗi (dữ liệu ViReCAX không được lộ ra log).
            raise KeyError(f"{missing} of {len(rows)} texts are not in the embedding cache")
        return rows

    def _features(self, texts: Sequence[str]):
        import torch

        if self.encoder is not None and any(not isinstance(t, str) or text_sha1(t) not in self._index for t in texts):
            return torch.from_numpy(gather_vectors(texts, self._index, self._vectors, self._extra, self.encoder))
        return self._tensor[torch.as_tensor(self._rows(texts), dtype=torch.long)]

    # ---- Learner
    def reset_optimizer(self) -> None:
        """Tạo Adam mới (lr theo cấu hình, còn lại mặc định PyTorch), bỏ trạng thái moment cũ."""
        import torch

        self.optimizer = torch.optim.Adam(self.head.parameters(), lr=self.lr)

    def fit(self, texts: Sequence[str], labels: Sequence[int], epochs: int = 1) -> None:
        """Học tiếp từ trạng thái hiện tại (không khởi tạo lại)."""
        import torch
        from torch import nn

        if len(texts) != len(labels):
            raise ValueError(f"texts and labels differ in length: {len(texts)} vs {len(labels)}")
        if len(texts) == 0:
            return
        x = self._features(texts)
        y = torch.as_tensor(np.asarray(labels), dtype=torch.long)
        loss_fn = nn.CrossEntropyLoss()  # đầu vào là log_softmax, như code gốc (tương đương NLL)

        self.head.train()
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(self._dropout_state)
            for _ in range(epochs):
                order = torch.randperm(len(x), generator=self._shuffle_gen)
                for start in range(0, len(x), self.minibatch):
                    idx = order[start:start + self.minibatch]
                    self.optimizer.zero_grad()
                    loss = loss_fn(self.head(x[idx]), y[idx])
                    loss.backward()
                    self.optimizer.step()
            self._dropout_state = torch.get_rng_state()

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Mảng (len(texts), n_classes), mỗi dòng cộng lại bằng 1 (= exp(log_softmax))."""
        import torch

        if len(texts) == 0:
            return np.zeros((0, self.n_classes))
        x = self._features(texts)
        self.head.eval()
        # Đầu CNN tính từng tin độc lập nên chia lô tùy ý. Đầu LSTM coi cả lô là một chuỗi (D14), nên phải
        # chia đúng minibatch của code gốc (evaluate: shuffle=False), nếu không xác suất đổi theo cách chia.
        step = self.minibatch if self.head_name in COUPLED_HEADS else PREDICT_BATCH
        out = []
        with torch.no_grad():
            for start in range(0, len(x), step):
                out.append(self.head(x[start:start + step]).double().exp())
        return torch.cat(out).numpy()

    def snapshot(self) -> dict[str, Any]:
        """Bản sao `state_dict` của đầu (trên CPU). Không gồm optimizer."""
        return {k: v.detach().cpu().clone() for k, v in self.head.state_dict().items()}

    def restore(self, state: dict[str, Any]) -> None:
        self.head.load_state_dict(state)
