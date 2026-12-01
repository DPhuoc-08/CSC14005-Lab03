"""Phân tích lỗi của một cấu hình trên một dataset (issue #31, L-A1 · Khang).

    python -m lab03.eval.errors --dataset virecax --config s2@E* --split dev
    python -m lab03.eval.errors --dataset emscad --config s2_e1 --split dev --examples 4
    python -m lab03.eval.errors --dataset virecax --config s2_e5 --split test    # chỉ sau khi `report --unlock-test`

Mô hình phân tích là mô hình phục vụ sau lô cuối (như `report.run_metrics`), gộp các seed bằng cách cộng ma trận nhầm lẫn.
`--config` là tên cấu hình trong runs/ hoặc `<chiến lược>@E*` (ví dụ `s2@E*`): E* chọn trên DEV theo luật của #18
(`app_claims.choose_e_star`), kể cả khi báo cáo test, vì plan mục 3 cấm chọn bằng test.

Đầu ra (tên có <ds>_<config>_<split>):
- reports/tables/errors_cm_*.csv          ma trận nhầm lẫn (đếm, hàng = nhãn thật, cột = dự đoán)
- reports/tables/errors_cm_norm_*.csv     chuẩn hóa theo hàng (mỗi hàng cộng lại bằng 1)
- reports/tables/errors_types_*.csv       đếm theo loại lỗi (nhãn thật -> dự đoán) và nhóm lỗi đã đăng ký trong #31
- reports/tables/errors_length_*.csv      tỉ lệ lỗi theo nhóm độ dài (bị cắt khi n_tokens > 512 hay không)
- reports/figures/errors_cm_*.png         hình ma trận (đếm và chuẩn hóa)
- reports/examples_local/*.md             ví dụ lỗi đã che (CHỈ dev; thư mục này nằm trong .gitignore, không commit)

Nhãn test chỉ được đọc qua `report.read_test_labels` và chỉ khi `reports/test_unlock.log` có dòng mở khóa của dataset.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from lab03 import contracts  # noqa: E402
from lab03.embed import MAX_LENGTH as MAX_TOKENS  # noqa: E402  (tin dài hơn bị cắt khi mã hóa)
from lab03.eval import app_claims, metrics, report  # noqa: E402
from lab03.learners.transformer import ids_path  # noqa: E402

DEFAULT_LABELS = {"virecax": ["CLEAN", "WARNING", "SEEDING"], "emscad": ["REAL", "FAKE"]}
BACKBONE = {"distilbert-cnn": "distilbert", "visobert-lstm": "visobert"}
# Nhóm lỗi gồm nhiều ô của ma trận, đã đăng ký trong #31: tên -> các cặp (nhãn thật, dự đoán). Ô đơn (ví dụ
# WARNING->CLEAN) đã có sẵn trong bảng nên không lặp lại ở đây.
ERROR_GROUPS = {
    "virecax": {
        "SEEDING<->WARNING": (("SEEDING", "WARNING"), ("WARNING", "SEEDING")),
        "abnormal->CLEAN": (("WARNING", "CLEAN"), ("SEEDING", "CLEAN")),
    },
    "emscad": {},
}


class ErrorsInputError(SystemExit):
    """Thiếu đầu vào hoặc vi phạm khóa test; dừng với thông báo rõ."""


# ---------------------------------------------------------------- tính toán thuần numpy
def confusion(y: np.ndarray, pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Ma trận đếm (n_classes, n_classes): hàng = nhãn thật, cột = dự đoán."""
    y, pred = np.asarray(y, dtype=int), np.asarray(pred, dtype=int)
    if len(y) != len(pred):
        raise ValueError("labels and predictions differ in length")
    return np.bincount(y * n_classes + pred, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def row_normalise(cm: np.ndarray) -> np.ndarray:
    """Chia từng hàng cho tổng hàng; hàng rỗng giữ nguyên 0."""
    cm = np.asarray(cm, dtype=np.float64)
    total = cm.sum(axis=1, keepdims=True)
    return np.divide(cm, total, out=np.zeros_like(cm), where=total > 0)


def error_types(cm: np.ndarray, names: list[str], dataset: str) -> pd.DataFrame:
    """Mỗi ô ngoài đường chéo là một loại lỗi, thêm các nhóm lỗi đã đăng ký của dataset.

    Cột: error (thật->dự đoán), count, share_of_errors (trong mọi lỗi), rate_of_true (trong số tin của lớp thật).
    """
    cm = np.asarray(cm)
    total_errors = int(cm.sum() - np.trace(cm))
    class_support = cm.sum(axis=1)
    rows = []
    for t, tn in enumerate(names):
        for p, pn in enumerate(names):
            if t != p:
                rows.append((f"{tn}->{pn}", int(cm[t, p]), int(class_support[t])))
    index = {n: i for i, n in enumerate(names)}
    for group, cells in ERROR_GROUPS.get(dataset, {}).items():
        if not all(t in index and p in index for t, p in cells):
            continue
        count = sum(int(cm[index[t], index[p]]) for t, p in cells)
        support = int(sum(cm[index[t]].sum() for t in {t for t, _ in cells}))
        rows.append((group, count, support))
    df = pd.DataFrame(rows, columns=["error", "count", "support_true"])
    df["share_of_errors"] = df["count"] / total_errors if total_errors else 0.0
    df["rate_of_true"] = np.divide(df["count"], df["support_true"], out=np.zeros(len(df)), where=df["support_true"] > 0)
    return df[["error", "count", "share_of_errors", "rate_of_true", "support_true"]]


def length_table(wrong: np.ndarray, n_tokens: np.ndarray, max_tokens: int = MAX_TOKENS) -> pd.DataFrame:
    """Tỉ lệ lỗi theo nhóm độ dài.

    wrong: (n_seeds, n) bool, tin nào bị dự đoán sai ở từng seed. Gộp seed bằng cách cộng số lỗi và số lượt dự đoán.
    """
    wrong = np.atleast_2d(np.asarray(wrong, dtype=bool))
    truncated = np.asarray(n_tokens) > max_tokens
    rows = []
    for label, mask in ((f"<= {max_tokens} tokens", ~truncated), (f"> {max_tokens} tokens (truncated)", truncated)):
        n_posts = int(mask.sum())
        n_pred = n_posts * wrong.shape[0]
        n_err = int(wrong[:, mask].sum())
        rows.append({"group": label, "n_posts": n_posts, "n_predictions": n_pred, "n_errors": n_err,
                     "error_rate": n_err / n_pred if n_pred else float("nan")})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- che thông tin
_PATTERNS = [
    # Trường liên hệ của khuôn ViReCAX (`virecax.join_fields`): giá trị nằm giữa "<tên trường>: " và " [SEP]".
    (re.compile(r"((?:tên công ty|địa chỉ|số điện thoại|người liên hệ): )(?!\s*\[SEP\]).+?(?= \[SEP\])"),
     r"\1<HIDDEN>"),
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "<EMAIL>"),
    (re.compile(r"https?://\S+|www\.\S+|\b(?:zalo\.me|fb\.com|fb\.me|m\.me|t\.me|facebook\.com|bit\.ly)/\S+"), "<URL>"),
    (re.compile(r"(?<!\w)(?:\+?84|\(?0)(?:[\s.()-]{0,3}\d){8,10}(?!\d)"), "<PHONE>"),
    (re.compile(r"\b\d{9,}\b"), "<NUMBER>"),
]


def mask_text(text: str, limit: int = 300) -> str:
    """Che các trường liên hệ của ViReCAX, email, URL, số điện thoại và dãy số dài rồi cắt `limit` ký tự đầu.

    Chỉ che được các mẫu có dạng cố định. Tên người và địa chỉ viết trong tiêu đề, mô tả,
    quyền lợi... KHÔNG che tự động được: người chọn ví dụ phải
    đọc lại từng đoạn trước khi đưa vào báo cáo (issue #31 bước 4).
    """
    for pattern, repl in _PATTERNS:
        text = pattern.sub(repl, text)
    text = text.replace("[CLS]", " ").replace("[SEP]", ";")     # dấu của khuôn, không phải nội dung tin
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[:limit].rstrip() + " [...]"


def wrong_class(probs: np.ndarray, wrong: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Với mỗi tin: lớp bị đoán sai hay gặp nhất qua các seed sai (-1 nếu không seed nào sai) và độ tin trung bình vào lớp đó."""
    wrong = np.atleast_2d(wrong)
    n_seeds, n, n_classes = probs.shape
    preds = probs.argmax(axis=2)
    counts = np.zeros((n, n_classes))
    conf = np.zeros((n, n_classes))
    for s in range(n_seeds):
        idx = np.flatnonzero(wrong[s])
        counts[idx, preds[s, idx]] += 1
        conf[idx, preds[s, idx]] += probs[s, idx, preds[s, idx]]
    best = counts.argmax(axis=1)
    best[counts.sum(axis=1) == 0] = -1
    mean_conf = np.divide(conf[np.arange(n), np.maximum(best, 0)], counts[np.arange(n), np.maximum(best, 0)],
                          out=np.zeros(n), where=counts[np.arange(n), np.maximum(best, 0)] > 0)
    return best, mean_conf


def pick_examples(y: np.ndarray, probs: np.ndarray, wrong: np.ndarray, names: list[str], n: int) -> list[int]:
    """Chọn n tin sai theo vòng tròn qua các loại lỗi (loại nhiều lỗi nhất trước).

    Loại lỗi của một tin = (nhãn thật, lớp bị đoán sai hay gặp nhất qua các seed sai). Trong mỗi loại, ưu tiên tin
    sai ở nhiều seed nhất, rồi tin có độ tin cao nhất vào lớp sai. Kết quả xác định, không dùng ngẫu nhiên.
    """
    wrong = np.atleast_2d(wrong)
    n_wrong = wrong.sum(axis=0)
    cls, conf = wrong_class(np.asarray(probs), wrong)
    by_type: dict[tuple[int, int], list[int]] = {}
    for i in np.flatnonzero(n_wrong > 0):
        by_type.setdefault((int(y[i]), int(cls[i])), []).append(int(i))
    for members in by_type.values():
        members.sort(key=lambda i: (-n_wrong[i], -conf[i], i))
    order = sorted(by_type, key=lambda k: (-len(by_type[k]), k))
    picked: list[int] = []
    while len(picked) < n and any(by_type[k] for k in order):
        for k in order:
            if by_type[k] and len(picked) < n:
                picked.append(by_type[k].pop(0))
    return picked


# ---------------------------------------------------------------- đọc đầu vào
def label_names(paths: report.Paths, dataset: str, n_classes: int) -> list[str]:
    path = Path(paths.data) / dataset / "labels.json"
    names = json.loads(path.read_text(encoding="utf-8")) if path.exists() else list(DEFAULT_LABELS[dataset])
    if len(names) != n_classes:
        raise ErrorsInputError(f"{dataset}: {len(names)} label names but the probabilities have {n_classes} classes")
    return [str(n).upper() for n in names]


def resolve_config(config: str, dataset: str, by_name: dict, y_dev: np.ndarray) -> str:
    """Tên cấu hình thật. `<chiến lược>@E*` chọn E* trên dev (luật của #18), không bao giờ trên test."""
    if "@" not in config:
        if config not in by_name:
            raise ErrorsInputError(f"{dataset}: no runs named {config!r}; available: {sorted(by_name)}")
        return config
    strategy, marker = config.split("@", 1)
    if marker != "E*":
        raise ErrorsInputError(f"--config {config!r}: only '<strategy>@E*' is understood")
    registered = app_claims._registered_groups(by_name)
    table_dev = {}
    for name, members in registered.items():
        f1s = [metrics.scores(y_dev, _served_probs(r, "dev")[0])["macro_f1"] for r in members]
        # làm tròn 4 chữ số như `report.aggregate`, để E* ở đây trùng `_meta.e_star` của facts.yaml cả khi sát nút
        table_dev[name] = {"macro_f1": {"mean": round(float(np.mean(f1s)), 4)}}
    e_star = app_claims.choose_e_star(table_dev, by_name)
    if e_star is None:
        raise ErrorsInputError(f"{dataset}: cannot choose E* on dev: no registered S1-S3 baseline runs")
    name = f"{strategy}_e{e_star}"
    if name not in by_name:
        raise ErrorsInputError(f"{dataset}: E*={e_star} on dev but there are no runs named {name!r}")
    return name


def _served_probs(run: report.Run, split: str) -> tuple[np.ndarray, int]:
    """Xác suất của mô hình phục vụ sau lô cuối của một run, và số phiên bản đó."""
    serving = metrics.serving_versions(run.versions, str(run.cfg["strategy"]))
    version = int(serving[-1])
    path = run.dir / "probs" / f"{split}_v{version}.npy"
    if not path.exists():
        raise ErrorsInputError(f"{run.id}: missing {path.name}")
    return np.load(path), version


def require_unlocked(paths: report.Paths, dataset: str) -> None:
    log = Path(paths.reports) / report.UNLOCK_LOG
    lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    if not any(f" dataset={dataset} " in line for line in lines):
        raise ErrorsInputError(f"Test labels of {dataset} are still locked ({report.UNLOCK_LOG} has no entry). "
                               "Unlock them once with `python -m lab03.eval.report --unlock-test` first. Nothing was read.")


def load_n_tokens(cache_root: Path, dataset: str, learner: str, ids: list[str]) -> np.ndarray | None:
    """n_tokens của từng id trong `ids`, từ cache/<ds>_<bb>.ids.json của #28. None nếu chưa có cache."""
    backbone = BACKBONE.get(learner)
    if backbone is None:
        return None
    path = ids_path(Path(cache_root) / f"{dataset}_{backbone}.npy")
    if not path.exists():
        return None
    by_id = {e["id"]: int(e["n_tokens"]) for e in json.loads(path.read_text(encoding="utf-8"))}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise ErrorsInputError(f"{path.name}: {len(missing)} of {len(ids)} ids of the split are not in the cache")
    return np.array([by_id[i] for i in ids])


# ---------------------------------------------------------------- hình
def plot_confusion(cm: np.ndarray, names: list[str], title: str, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(4.2 * 2 + 0.6, 3.9))
    for ax, data, fmt, sub in ((axes[0], cm, "d", "count"), (axes[1], row_normalise(cm), ".2f", "row-normalised")):
        im = ax.imshow(data, cmap="Blues", vmin=0, vmax=data.max() if data.max() > 0 else 1)
        ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
        ax.set_yticks(range(len(names)), names)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(sub)
        for i in range(len(names)):
            for j in range(len(names)):
                value = data[i, j]
                ax.text(j, i, format(int(value) if fmt == "d" else value, fmt), ha="center", va="center",
                        color="white" if value > data.max() * 0.6 else "black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(title)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- điều phối
@dataclass
class Result:
    config: str
    cm: np.ndarray
    names: list[str]
    types: pd.DataFrame
    length: pd.DataFrame | None
    examples: Path | None
    seeds: list[int]
    versions: list[int]


def analyse(paths: report.Paths, dataset: str, config: str, split: str, *, cache_root: Path | None = None,
            n_examples: int = 0) -> Result:
    if split not in ("dev", "test"):
        raise ErrorsInputError("--split must be dev or test")
    if n_examples and split != "dev":
        raise ErrorsInputError("--examples is only for dev: examples are chosen on dev, never on test")
    runs = report.load_runs(paths)
    runs = [r for r in runs if r.dataset == dataset]
    report.check_manifests(runs, paths)
    by_name = report.group_runs(runs).get(dataset, {})
    if not by_name:
        raise ErrorsInputError(f"{dataset}: no runs in {paths.runs}")
    y_dev = report.load_dev_labels(paths, dataset)
    name = resolve_config(config, dataset, by_name, y_dev)
    members = [r for r in by_name[name] if r.cfg.get("learner") != "dummy"]
    if not members:
        raise ErrorsInputError(f"{dataset}/{name}: only dummy runs; run the real configuration first")

    if split == "dev":
        y = y_dev
    else:
        require_unlocked(paths, dataset)
        y, _ = report.read_test_labels(paths, dataset)

    served = [_served_probs(r, split) for r in members]
    probs = np.stack([p for p, _ in served])
    if probs.shape[1] != len(y):
        raise ErrorsInputError(f"{name}: probabilities have {probs.shape[1]} rows but the {split} labels have {len(y)}")
    n_classes = probs.shape[2]
    names = label_names(paths, dataset, n_classes)
    preds = probs.argmax(axis=2)                                  # (seeds, n)
    cm = sum(confusion(y, p, n_classes) for p in preds)           # cộng ma trận qua seed
    wrong = preds != y[None, :]

    reports = Path(paths.reports)
    stem = f"{dataset}_{name}_{split}"
    tables, figures = reports / "tables", reports / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cm, index=[f"true_{n}" for n in names], columns=[f"pred_{n}" for n in names]).to_csv(tables / f"errors_cm_{stem}.csv")
    pd.DataFrame(row_normalise(cm), index=[f"true_{n}" for n in names], columns=[f"pred_{n}" for n in names]).round(4).to_csv(
        tables / f"errors_cm_norm_{stem}.csv")
    types = error_types(cm, names, dataset)
    types.round(4).to_csv(tables / f"errors_types_{stem}.csv", index=False)
    plot_confusion(cm, names, f"{dataset} {name} ({split}, {len(members)} seeds summed)", figures / f"errors_cm_{stem}.png")

    split_ids = pd.read_parquet(Path(paths.data) / dataset / f"{split}.parquet", columns=["id"])["id"].tolist()
    n_tokens = load_n_tokens(cache_root if cache_root is not None else contracts.ROOT / "cache", dataset,
                             str(members[0].cfg["learner"]), split_ids)
    length = None
    if n_tokens is not None:
        length = length_table(wrong, n_tokens)
        length.round(4).to_csv(tables / f"errors_length_{stem}.csv", index=False)

    examples = None
    if n_examples:
        examples = write_examples(paths, dataset, name, y, probs, wrong, names, n_examples, reports / "examples_local")
    return Result(name, cm, names, types, length, examples, [r.seed for r in members], [v for _, v in served])


def write_examples(paths: report.Paths, dataset: str, name: str, y: np.ndarray, probs: np.ndarray, wrong: np.ndarray,
                   names: list[str], n: int, out_dir: Path) -> Path:
    dev = pd.read_parquet(Path(paths.data) / dataset / "dev.parquet")
    picks = pick_examples(y, probs, wrong, names, n)
    cls, conf = wrong_class(probs, wrong)
    lines = [f"# Error examples (dev): {dataset} / {name}",
             "",
             "LOCAL ONLY. Do not commit this folder (`.gitignore`). The ViReCAX contact fields, emails, URLs, phone numbers and",
             "long numbers are masked automatically; names and addresses in free text are NOT. Read every excerpt before quoting.",
             ""]
    for rank, i in enumerate(picks, 1):
        lines += [f"## {rank}. {names[int(y[i])]} -> {names[int(cls[i])]}",
                  f"- id: `{dev['id'].iloc[i]}`; wrong in {int(wrong[:, i].sum())} of {wrong.shape[0]} seeds; "
                  f"mean P({names[int(cls[i])]}) over the wrong seeds = {conf[i]:.2f}",
                  f"- excerpt: {mask_text(str(dev['text'].iloc[i]))}", ""]
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{dataset}_{name}_dev.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Error analysis of one configuration (issue #31)")
    ap.add_argument("--dataset", required=True, choices=contracts.DATASETS)
    ap.add_argument("--config", required=True, help="config name in runs/, or <strategy>@E* (E* chosen on dev)")
    ap.add_argument("--split", required=True, choices=("dev", "test"))
    ap.add_argument("--examples", type=int, default=0, help="write N masked dev examples to reports/examples_local/")
    ap.add_argument("--cache", type=Path, default=None, help="folder with <ds>_<bb>.ids.json (default: ./cache)")
    args = ap.parse_args(argv)
    res = analyse(report.Paths(), args.dataset, args.config, args.split, cache_root=args.cache, n_examples=args.examples)
    print(f"{args.dataset}/{res.config} ({args.split}): seeds {res.seeds}, served versions {res.versions}", file=sys.stderr)
    print(res.types.to_string(index=False), file=sys.stderr)
    if res.length is None:
        print("No cache/<ds>_<bb>.ids.json: length table skipped.", file=sys.stderr)
    else:
        print(res.length.to_string(index=False), file=sys.stderr)
    if res.examples:
        print(f"Examples: {res.examples} (local only, not committed)", file=sys.stderr)


if __name__ == "__main__":
    main()
