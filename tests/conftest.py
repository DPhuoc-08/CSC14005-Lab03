"""Dữ liệu giả dùng chung cho test: không cần dữ liệu thật để phát triển."""
import numpy as np
import pandas as pd
import pytest

from lab03.contracts import Splits


@pytest.fixture
def toy_splits() -> Splits:
    rng = np.random.default_rng(0)
    words = ["luong", "cao", "tuyen", "gap", "cong", "ty", "ro", "rang", "phi", "dat", "coc"]

    def frame(n, prefix, with_label=True):
        texts = [" ".join(rng.choice(words, size=12)) for _ in range(n)]
        df = pd.DataFrame({"id": [f"{prefix}{i}" for i in range(n)], "text": texts})
        if with_label:
            df["label"] = rng.integers(0, 3, size=n)
        return df

    return Splits("virecax", frame(100, "tr"), frame(30, "dv"), frame(30, "te", with_label=False),
                  ["CLEAN", "WARNING", "SEEDING"])
