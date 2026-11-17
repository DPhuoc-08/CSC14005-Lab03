"""Learner transformer: DistilBERT-CNN theo baseline/models.py của paper (issue #8, L-M1 · Khang).

Theo giao diện `contracts.Learner`; fp16, seed. `snapshot()` trả state_dict trên CPU.
Thư viện: requirements-gpu.txt (torch, transformers), import trong hàm để CI trên CPU không cần torch.
"""
from __future__ import annotations


class TransformerLearner:
    def __init__(self, model_name: str, n_classes: int, head: str = "cnn", seed: int = 0, **kwargs):
        raise NotImplementedError("L-M1 (#8)")
