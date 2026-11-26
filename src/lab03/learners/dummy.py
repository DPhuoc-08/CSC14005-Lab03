"""Mô hình giả trên CPU: TF-IDF + SGDClassifier.partial_fit (issue #6, L-I4).

Theo đúng giao diện `contracts.Learner`, để chiến lược, đánh giá và hình vẽ xong trước khi có cache thật.
- TF-IDF fit **một lần** ở lần `fit` đầu tiên (chính là tập khởi tạo 20%), các lần sau chỉ `transform`:
  từ vựng không học từ luồng, giống encoder đóng băng của mô hình thật.
- Mỗi epoch là một lượt `partial_fit` trên dữ liệu đã xáo bằng RNG của learner (theo seed).
- `snapshot()`/`restore()` chỉ chứa **bộ phân loại** (`coef_`, `intercept_`, bộ đếm bước `t_`…), như
  trọng số của mô hình thật. Vectorizer và RNG xáo dữ liệu không quay lại, giống optimizer giữ nguyên
  khi S2 khôi phục bản tốt nhất (plan 3b-C).
"""
from __future__ import annotations

import copy
from typing import Any, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier

# Tham số theo bảng của #6 (mặc định đề xuất; mô hình giả không so với paper)
TFIDF_PARAMS = dict(ngram_range=(1, 2), min_df=2, max_features=50_000, sublinear_tf=True)
SGD_ALPHA = 1e-4


class DummyLearner:
    def __init__(self, n_classes: int, seed: int = 0):
        self.n_classes = int(n_classes)
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self._vectorizer: TfidfVectorizer | None = None
        self._clf = SGDClassifier(loss="log_loss", alpha=SGD_ALPHA, random_state=self.seed, shuffle=False)
        self._fitted = False

    # ---------------------------------------------------------------- huấn luyện
    def fit(self, texts: Sequence[str], labels: Sequence[int], epochs: int = 1) -> None:
        """Học tiếp từ trạng thái hiện tại; lần đầu fit TF-IDF trên chính `texts`."""
        texts = list(texts)
        y = np.asarray(labels, dtype=int)
        if len(texts) != len(y):
            raise ValueError(f"texts ({len(texts)}) and labels ({len(y)}) differ in length")
        if len(texts) == 0:
            return
        if self._vectorizer is None:
            self._vectorizer = TfidfVectorizer(**TFIDF_PARAMS)
            X = self._vectorizer.fit_transform(texts)
        else:
            X = self._vectorizer.transform(texts)
        classes = np.arange(self.n_classes)
        for _ in range(int(epochs)):
            order = self._rng.permutation(len(y))
            if not self._fitted:
                self._clf.partial_fit(X[order], y[order], classes=classes)
                self._fitted = True
            else:
                self._clf.partial_fit(X[order], y[order])

    # ---------------------------------------------------------------- dự đoán
    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("DummyLearner.predict_proba called before fit")
        probs = self._clf.predict_proba(self._vectorizer.transform(list(texts)))
        # cột theo đúng thứ tự lớp 0..n_classes-1
        if list(self._clf.classes_) != list(range(self.n_classes)):
            raise RuntimeError(f"unexpected classes_ {self._clf.classes_}")
        return probs

    # ---------------------------------------------------------------- trạng thái
    def snapshot(self) -> dict[str, Any]:
        return {"clf": copy.deepcopy(self._clf), "fitted": self._fitted}

    def restore(self, state: dict[str, Any]) -> None:
        self._clf = copy.deepcopy(state["clf"])
        self._fitted = bool(state["fitted"])
