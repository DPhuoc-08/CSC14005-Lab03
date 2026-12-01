"""Test đường cấp vector cho tin ngoài cache (issue #65). Không cần torch, trừ test cuối với mô hình tí hon."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from lab03 import embed
from lab03.data import virecax
from lab03.learners import encoder as encoder_module
from lab03.learners.encoder import FrozenEncoder, InvalidPostError, gather_vectors, post_problem

DIM = 768


def post(title="nhan vien ban hang", body="cong viec tai cua hang"):
    """Tin tổng hợp theo mẫu K5; mọi trường khác để trống."""
    values = {"tiêu đề": title, "mô tả": body}
    return "[CLS] " + " ".join(f"{c}: {values.get(c, '')} [SEP]" for c, _ in virecax.FIELDS)


class FakeEncoder:
    """Vector tất định theo văn bản; ghi lại mỗi lượt gọi."""

    def __init__(self):
        self.calls = []

    def __call__(self, texts):
        self.calls.append(list(texts))
        return np.stack([np.full(DIM, hashlib.sha1(t.encode()).digest()[0], dtype=np.float32) for t in texts])


def cache_of(*texts):
    matrix = np.arange(len(texts) * DIM, dtype=np.float32).reshape(len(texts), DIM)
    return {embed.sha1(t): i for i, t in enumerate(texts)}, matrix


# ---------------------------------------------------------------- đầu vào
def test_valid_post_with_empty_optional_fields():
    assert post_problem(post()) is None
    assert post_problem(post(body="x " * 2000)) is None  # tin dài được cắt, không phải lỗi


@pytest.mark.parametrize("text, why", [
    (None, "not a string"),
    ("", "template"),
    ("free text", "template"),
    ("[CLS] tiêu đề: a [SEP] mô tả: b [SEP]", "template"),
    (post(title=""), "title"),
    (post(body="  "), "body"),
])
def test_invalid_posts(text, why):
    assert why in post_problem(text)


# ---------------------------------------------------------------- cấp vector
def test_cached_rows_are_read_unchanged_without_encoding():
    """Hồi quy: tin đã cache lấy đúng hàng cache, kể cả văn bản không theo mẫu, và không gọi encoder."""
    index, matrix = cache_of("old a", "old b")
    encoder = FakeEncoder()
    out = gather_vectors(["old b", "old a", "old b"], index, matrix, {}, encoder)
    np.testing.assert_array_equal(out, matrix[[1, 0, 1]])
    assert encoder.calls == []


def test_mixed_batch_keeps_order_and_encodes_each_new_text_once():
    cached_text = post(title="cu")
    index, matrix = cache_of(cached_text)
    a, b, extra, encoder = post(title="a"), post(title="b"), {}, FakeEncoder()
    expected_a, expected_b = FakeEncoder()([a, b])
    out = gather_vectors([a, cached_text, b, a], index, matrix, extra, encoder)
    assert out.dtype == np.float32 and out.shape == (4, DIM)
    np.testing.assert_array_equal(out, np.stack([expected_a, matrix[0], expected_b, expected_a]))
    assert encoder.calls == [[a, b]]

    np.testing.assert_array_equal(gather_vectors([b, a], index, matrix, extra, encoder), out[[2, 0]])
    assert encoder.calls == [[a, b]]  # đã nhớ vector


def test_one_bad_post_rejects_the_batch_without_leaking_text():
    index, matrix = cache_of("old")
    extra, encoder = {}, FakeEncoder()
    with pytest.raises(InvalidPostError) as err:
        gather_vectors([post(title="secretword"), post(body="")], index, matrix, extra, encoder)
    assert "position 1" in str(err.value) and "secretword" not in str(err.value)
    with pytest.raises(InvalidPostError) as err:
        gather_vectors([post(), 5], index, matrix, extra, encoder)
    assert "position 1" in str(err.value)
    with pytest.raises(InvalidPostError) as err:
        gather_vectors([post(), "secretword free text"], index, matrix, extra, encoder)
    assert "secretword" not in str(err.value)
    assert extra == {} and encoder.calls == []


@pytest.mark.parametrize("bad", [
    np.zeros((1, DIM - 1), dtype=np.float32),
    np.zeros((2, DIM), dtype=np.float32),
    np.zeros((1, DIM), dtype=np.float64),
    np.full((1, DIM), np.nan, dtype=np.float32),
])
def test_wrong_encoder_output_is_refused(bad):
    index, matrix = cache_of("old")
    extra = {}
    with pytest.raises(ValueError):
        gather_vectors([post()], index, matrix, extra, lambda texts: bad)
    assert extra == {}


# ---------------------------------------------------------------- lệnh đối chiếu cache
def run_cli(tmp_path, monkeypatch, cached, fresh):
    """Chạy `main` trên một tin tổng hợp với cache và encoder giả."""
    text = post()
    (tmp_path / "virecax").mkdir()
    pd.DataFrame({"text": [text]}).to_parquet(tmp_path / "virecax" / "dev.parquet")
    np.save(tmp_path / "c.npy", cached)
    (tmp_path / "c.ids.json").write_text(json.dumps([{"sha1": embed.sha1(text)}]), encoding="utf-8")
    monkeypatch.setattr(encoder_module, "DATA_DIR", tmp_path)
    monkeypatch.setattr(FrozenEncoder, "from_manifest", lambda *a, **k: lambda texts: fresh)
    encoder_module.main(["--cache", str(tmp_path / "c.npy")])


def row(value=0.0, dtype=np.float32, dim=DIM):
    out = np.zeros((1, dim), dtype=dtype)
    out[0, 0] = value
    return out


def test_cli_passes_on_matching_vectors(tmp_path, monkeypatch, capsys):
    run_cli(tmp_path, monkeypatch, row(1.0), row(1.0))
    assert "PASS" in capsys.readouterr().out


@pytest.mark.parametrize("cached, fresh", [
    (row(np.nan), row()),
    (row(), row(np.nan)),
    (row(np.inf), row(np.inf)),
    (row(), row(-np.inf)),
    (row(dtype=np.float64), row()),
    (row(), row(dtype=np.float64)),
    (row(), row(dim=DIM - 1)),
    (row(), row(1.0)),  # hữu hạn nhưng lệch quá atol
])
def test_cli_fails_on_bad_or_different_vectors(tmp_path, monkeypatch, capsys, cached, fresh):
    with pytest.raises(SystemExit) as err:
        run_cli(tmp_path, monkeypatch, cached, fresh)
    assert str(err.value).startswith("FAIL")  # chuỗi trong SystemExit cho mã thoát 1
    assert "PASS" not in capsys.readouterr().out


# ---------------------------------------------------------------- encoder thật, mô hình tí hon
def test_frozen_encoder_reproduces_cached_vectors(toy_splits, tmp_path):
    pytest.importorskip("torch", reason="torch not installed (GPU requirements only)")
    pytest.importorskip("transformers", reason="transformers not installed (GPU requirements only)")
    tiny = "hf-internal-testing/tiny-random-DistilBertModel"
    try:
        embed.build_cache(toy_splits, tiny, tmp_path / "cache", bb="tiny", batch_size=16, device="cpu",
                          manifest_dir=tmp_path / "manifests")
    except OSError as exc:
        pytest.skip(f"cannot download {tiny}: {exc}")
    matrix, index = embed.load_cache("virecax", "tiny", tmp_path / "cache")
    texts = toy_splits.dev["text"].tolist()[:3]
    encoder = FrozenEncoder.from_manifest(tmp_path / "manifests" / "cache_virecax_tiny.json", batch_size=2)
    fresh = encoder(texts)
    assert fresh.dtype == np.float32
    np.testing.assert_allclose(fresh, matrix[[index[i] for i in toy_splits.dev["id"][:3]]], rtol=1e-4, atol=1e-5)
