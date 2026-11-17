"""Hợp đồng giao diện chung của Lab 03 (issue L-I0).

Mọi module code theo file này, nên các việc làm song song được mà không phải chờ nhau:
dữ liệu (L-I1, L-I2) ghi đúng định dạng ở đây, chiến lược (L-M2, L-X1, L-X2) chỉ gọi
`Learner`, phần đánh giá (L-I3) chỉ đọc log của `RunLogger`.

Muốn đổi bất cứ thứ gì trong file này: mở issue có label `change`, không sửa thẳng trong PR khác.
"""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np
import pandas as pd
import yaml

# ---------------------------------------------------------------- đường dẫn và hằng số
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"        # không commit (.gitignore)
STREAMS_DIR = ROOT / "streams"  # chỉ chứa id, được commit
RUNS_DIR = ROOT / "runs"        # log + xác suất, được commit (trừ checkpoint)

DATASETS = ("virecax", "emscad")
SPLITS = ("train", "dev", "test")
DATA_COLUMNS = ("id", "text", "label")       # cột của data/<ds>/{train,dev}.parquet
TEST_COLUMNS = ("id", "text")                # test.parquet KHÔNG có nhãn
TEST_LABELS_FILE = "test_labels.parquet"     # cột id, label; chỉ eval --unlock-test được đọc
VERSIONS_COLUMNS = ("version", "n_seen", "accepted", "f1_dev", "train_sec")


def data_path(dataset: str, split: str) -> Path:
    """data/<dataset>/<split>.parquet"""
    if dataset not in DATASETS or split not in SPLITS:
        raise ValueError(f"Unknown dataset/split: {dataset}/{split}")
    return DATA_DIR / dataset / f"{split}.parquet"


def labels_path(dataset: str) -> Path:
    """data/<dataset>/labels.json: danh sách tên nhãn, vị trí = giá trị int trong cột label."""
    return DATA_DIR / dataset / "labels.json"


# ---------------------------------------------------------------- dữ liệu đã nạp
@dataclass
class Splits:
    """Dữ liệu một dataset đưa cho chiến lược. Test chỉ có văn bản, không có nhãn."""

    dataset: str
    train: pd.DataFrame          # cột DATA_COLUMNS
    dev: pd.DataFrame            # cột DATA_COLUMNS
    test: pd.DataFrame           # cột TEST_COLUMNS
    label_names: list[str]

    @property
    def n_classes(self) -> int:
        return len(self.label_names)

    @classmethod
    def load(cls, dataset: str) -> "Splits":
        train = pd.read_parquet(data_path(dataset, "train"))
        dev = pd.read_parquet(data_path(dataset, "dev"))
        test = pd.read_parquet(data_path(dataset, "test"))
        label_names = json.loads(labels_path(dataset).read_text(encoding="utf-8"))
        splits = cls(dataset, train, dev, test, label_names)
        splits.validate()
        return splits

    def validate(self) -> None:
        for name, df, cols in (("train", self.train, DATA_COLUMNS), ("dev", self.dev, DATA_COLUMNS),
                               ("test", self.test, TEST_COLUMNS)):
            if list(df.columns[: len(cols)]) != list(cols):
                raise ValueError(f"{name}: expected leading columns {cols}, got {list(df.columns)}")
            if df["id"].duplicated().any():
                raise ValueError(f"{name}: duplicated ids")
        if "label" in self.test.columns:
            raise ValueError("test must not contain labels; keep them in test_labels.parquet")


# ---------------------------------------------------------------- luồng
@dataclass
class Stream:
    """20% khởi tạo + 80% luồng chia thành các lô. Chỉ chứa id, nên commit được."""

    dataset: str
    seed: int
    init: list[str]
    batches: list[list[str]] = field(default_factory=list)

    def validate(self) -> None:
        seen: set[str] = set(self.init)
        if len(seen) != len(self.init):
            raise ValueError("init has duplicated ids")
        for i, batch in enumerate(self.batches):
            if not batch:
                raise ValueError(f"batch {i} is empty")
            overlap = seen.intersection(batch)
            if overlap or len(set(batch)) != len(batch):
                raise ValueError(f"batch {i} overlaps earlier ids or itself")
            seen.update(batch)

    def save(self, path: Path | None = None) -> Path:
        self.validate()
        path = path or stream_path(self.dataset, self.seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "Stream":
        stream = cls(**json.loads(Path(path).read_text(encoding="utf-8")))
        stream.validate()
        return stream


def stream_path(dataset: str, seed: int) -> Path:
    return STREAMS_DIR / f"{dataset}_seed{seed}.json"


# ---------------------------------------------------------------- mô hình
@runtime_checkable
class Learner(Protocol):
    """Mô hình giả (L-I4) và transformer (L-M1) cùng một giao diện này."""

    n_classes: int

    def fit(self, texts: Sequence[str], labels: Sequence[int], epochs: int = 1) -> None:
        """Học tiếp từ trạng thái hiện tại (không khởi tạo lại)."""

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Trả mảng (len(texts), n_classes), mỗi dòng cộng lại bằng 1."""

    def snapshot(self) -> dict[str, Any]:
        """Bản sao trạng thái (trọng số) để S2 quay lại phiên bản tốt nhất, EMA lấy trung bình."""

    def restore(self, state: dict[str, Any]) -> None:
        """Nạp lại trạng thái từ snapshot()."""


# ---------------------------------------------------------------- log một lần chạy
def run_id(config: dict[str, Any], seed: int) -> str:
    """<dataset>-<strategy>-s<seed>-<hash cấu hình>. Cùng cấu hình + seed thì cùng id."""
    blob = json.dumps({k: v for k, v in config.items() if k != "seed"}, sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha1(blob.encode("utf-8")).hexdigest()[:8]
    return f"{config['dataset']}-{config['strategy']}-s{seed}-{digest}"


class RunLogger:
    """Ghi runs/<run_id>/: config.yaml, versions.csv, probs/<split>_v<k>.npy.

    Mọi độ đo (kể cả trên test sau khi mở khóa) tính lại từ các file này, không cần huấn luyện lại.
    """

    def __init__(self, config: dict[str, Any], seed: int, root: Path = RUNS_DIR, overwrite: bool = False):
        self.run_id = run_id(config, seed)
        self.dir = Path(root) / self.run_id
        if self.dir.exists() and not overwrite:
            raise FileExistsError(f"Run {self.run_id} already exists; pass overwrite=True to rerun")
        (self.dir / "probs").mkdir(parents=True, exist_ok=True)
        with open(self.dir / "config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump({**config, "seed": seed}, f, allow_unicode=True, sort_keys=True)
        with open(self.dir / "versions.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(VERSIONS_COLUMNS)

    def log_version(self, version: int, n_seen: int, accepted: bool, f1_dev: float, train_sec: float) -> None:
        with open(self.dir / "versions.csv", "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([version, n_seen, int(accepted), f"{f1_dev:.6f}", f"{train_sec:.3f}"])

    def save_probs(self, split: str, version: int, probs: np.ndarray) -> Path:
        if split not in ("dev", "test"):
            raise ValueError(f"Probabilities are saved for dev/test only, got {split}")
        path = self.dir / "probs" / f"{split}_v{version}.npy"
        np.save(path, np.asarray(probs, dtype=np.float32))
        return path
