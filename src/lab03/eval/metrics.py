"""Độ đo (issue #5, L-I3 · Hiệp): Macro F1, Acc/P/R, ECE, độ dao động, mô hình phục vụ, paired bootstrap.

Mọi hàm thuần numpy/sklearn, không đọc file, nên test được bằng log giả.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_recall_fscore_support)

# Chiến lược mà mô hình phục vụ ở phiên bản k chính là bản ứng viên k (plan 3b-C).
SERVE_LATEST = ("s1", "ema", "offline")


def _pred(probs: np.ndarray) -> np.ndarray:
    return np.argmax(np.asarray(probs), axis=1)


def scores(y: np.ndarray, probs: np.ndarray) -> dict:
    """Accuracy, macro P/R/F1 và F1 từng lớp. Macro F1 dùng sklearn average="macro" như paper."""
    y = np.asarray(y)
    pred = _pred(probs)
    n_classes = np.asarray(probs).shape[1]
    labels = list(range(n_classes))
    p, r, f1, _ = precision_recall_fscore_support(y, pred, labels=labels, average="macro", zero_division=0)
    per_class = f1_score(y, pred, labels=labels, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_precision": float(p),
        "macro_recall": float(r),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "f1_per_class": [float(v) for v in per_class],
    }


def binary_extra(y: np.ndarray, probs: np.ndarray) -> dict:
    """Chỉ cho bài toán 2 lớp (EMSCAD): F1 lớp 1 (FAKE) và PR-AUC của lớp 1."""
    probs = np.asarray(probs)
    if probs.shape[1] != 2:
        raise ValueError(f"binary_extra needs 2 classes, got {probs.shape[1]}")
    y = np.asarray(y)
    return {
        "f1_fake": float(f1_score(y, _pred(probs), pos_label=1, average="binary", zero_division=0)),
        "pr_auc": float(average_precision_score(y == 1, probs[:, 1])),
    }


def ece(y: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (Guo et al. 2017): bin đều trên [0,1] theo độ tin của lớp dự đoán.

    Bin (lo, hi], riêng bin đầu gồm cả 0. Trung bình có trọng số theo số mẫu mỗi bin.
    """
    probs = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y)
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y).astype(np.float64)
    bins = np.clip(np.ceil(conf * n_bins).astype(int) - 1, 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            total += mask.sum() * abs(correct[mask].mean() - conf[mask].mean())
    return float(total / len(y))


def oscillation(f1_series: Sequence[float]) -> float:
    """Độ lệch chuẩn (ddof=0) của mức thay đổi F1 giữa hai phiên bản liền nhau của mô hình phục vụ."""
    f1 = np.asarray(f1_series, dtype=np.float64)
    if len(f1) < 2:
        return 0.0
    return float(np.std(np.diff(f1), ddof=0))


def serving_versions(versions_df: pd.DataFrame, strategy: str) -> np.ndarray:
    """Phiên bản mô hình phục vụ tại mỗi phiên bản k (mảng cùng độ dài, theo thứ tự `version`).

    S1, EMA (và offline): chính k. S2, S3, replay: phiên bản accepted=1 gần nhất <= k; v0 luôn được nhận.
    """
    df = versions_df.sort_values("version")
    versions = df["version"].to_numpy(dtype=int)
    accepted = df["accepted"].to_numpy(dtype=int)
    if strategy in SERVE_LATEST:
        return versions.copy()
    out = np.empty(len(versions), dtype=int)
    last = int(versions[0])  # v0 luôn được nhận
    for i, (v, a) in enumerate(zip(versions, accepted)):
        if i == 0 or a:
            last = int(v)
        out[i] = last
    return out


def _macro_f1_batched(y: np.ndarray, pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Macro F1 cho nhiều mẫu bootstrap một lần. y, pred: (c, n). Khớp sklearn: bỏ lớp vắng cả ở y lẫn pred."""
    c, _ = y.shape
    flat = (np.arange(c)[:, None] * n_classes * n_classes + y * n_classes + pred).ravel()
    cm = np.bincount(flat, minlength=c * n_classes * n_classes).reshape(c, n_classes, n_classes)
    tp = np.diagonal(cm, axis1=1, axis2=2).astype(np.float64)
    fn = cm.sum(axis=2) - tp
    fp = cm.sum(axis=1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    present = denom > 0
    return f1.sum(axis=1) / np.maximum(present.sum(axis=1), 1)


def paired_bootstrap(y: np.ndarray, probs_a: Sequence[np.ndarray], probs_b: Sequence[np.ndarray], *,
                     n_boot: int = 10_000, seed: int = 0, chunk: int = 500) -> dict:
    """Hiệu số Macro F1 (A - B) và KTC percentile 95%.

    probs_a, probs_b: danh sách xác suất (n, K) theo seed, cùng thứ tự seed, cùng tập đánh giá y.
    Mỗi lần lấy mẫu lại chỉ số tin (có hoàn lại) dùng CHUNG cho hai hệ và mọi seed; trị thống kê là
    trung bình qua seed của (F1_A - F1_B). `mean` là giá trị quan sát trên toàn bộ mẫu, không phải
    trung bình bootstrap.
    """
    y = np.asarray(y)
    if len(probs_a) != len(probs_b) or len(probs_a) == 0:
        raise ValueError("probs_a and probs_b need the same, non-zero number of seeds")
    n = len(y)
    k = np.asarray(probs_a[0]).shape[1]
    preds_a = [_pred(p) for p in probs_a]
    preds_b = [_pred(p) for p in probs_b]
    for arr in preds_a + preds_b:
        if len(arr) != n:
            raise ValueError("probabilities and labels differ in length")

    def stat(idx: np.ndarray) -> np.ndarray:
        yy = y[idx]
        diff = np.zeros(len(idx))
        for pa, pb in zip(preds_a, preds_b):
            diff += _macro_f1_batched(yy, pa[idx], k) - _macro_f1_batched(yy, pb[idx], k)
        return diff / len(preds_a)

    observed = float(stat(np.arange(n)[None, :])[0])
    rng = np.random.default_rng(seed)
    draws = []
    remaining = n_boot
    while remaining > 0:
        c = min(chunk, remaining)
        draws.append(stat(rng.integers(0, n, size=(c, n))))
        remaining -= c
    dist = np.concatenate(draws)
    lo, hi = np.percentile(dist, [2.5, 97.5])
    return {"mean": observed, "ci_low": float(lo), "ci_high": float(hi), "B": int(n_boot)}
