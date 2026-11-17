"""Mô hình giả trên CPU: TF-IDF + SGDClassifier.partial_fit (issue #6, L-I4 · Phúc).

Theo đúng giao diện `contracts.Learner`, để chiến lược, đánh giá và hình vẽ xong trước khi có GPU.
Lưu ý: TF-IDF fit một lần trên văn bản của phần khởi tạo, không fit lại trên luồng.
"""
from __future__ import annotations


class DummyLearner:
    def __init__(self, n_classes: int, seed: int = 0):
        raise NotImplementedError("L-I4 (#6)")
