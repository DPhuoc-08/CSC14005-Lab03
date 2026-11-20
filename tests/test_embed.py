"""Test cho lab03.embed (L-M1a, #28) với mô hình tí hon trên CPU."""
import json

import numpy as np
import pytest

from lab03 import embed

TINY = "hf-internal-testing/tiny-random-DistilBertModel"


def test_prepare_text_drops_cls_and_maps_sep():
    text = "[CLS] tiêu đề: a [SEP] ngành nghề: b [SEP]"
    assert embed.prepare_text(text) == " tiêu đề: a </s> ngành nghề: b </s>"


def test_short_name_known_and_unknown():
    assert embed.short_name("distilbert-base-multilingual-cased") == "distilbert"
    assert embed.short_name("uitnlp/visobert") == "visobert"
    with pytest.raises(ValueError):
        embed.short_name("bert-base-uncased")


@pytest.fixture
def tiny_cache(toy_splits, tmp_path):
    pytest.importorskip("torch", reason="torch not installed (GPU requirements only)")
    pytest.importorskip("transformers", reason="transformers not installed (GPU requirements only)")
    try:
        manifest = embed.build_cache(toy_splits, TINY, tmp_path / "cache", bb="tiny", batch_size=16,
                                     device="cpu", manifest_dir=tmp_path / "manifests")
    except OSError as exc:  # không tải được mô hình (không có mạng)
        pytest.skip(f"cannot download {TINY}: {exc}")
    return toy_splits, tmp_path, manifest


def test_cache_shape_order_and_manifest(tiny_cache):
    splits, tmp_path, manifest = tiny_cache
    matrix, index = embed.load_cache("virecax", "tiny", tmp_path / "cache")
    n = len(splits.train) + len(splits.dev) + len(splits.test)
    assert matrix.shape[0] == n == manifest["n"]
    assert matrix.dtype == np.float32 and matrix.shape[1] == manifest["dim"]
    assert np.isfinite(matrix).all()

    records = json.loads((tmp_path / "cache" / "virecax_tiny.ids.json").read_text(encoding="utf-8"))
    expected = list(splits.train["id"]) + list(splits.dev["id"]) + list(splits.test["id"])
    assert [r["id"] for r in records] == expected
    assert records[0]["sha1"] == embed.sha1(splits.train["text"].iloc[0])
    assert all(r["n_tokens"] > 0 for r in records)

    saved = json.loads((tmp_path / "manifests" / "cache_virecax_tiny.json").read_text(encoding="utf-8"))
    assert saved == manifest
    assert saved["npy_sha256"] == embed.sha256_file(tmp_path / "cache" / "virecax_tiny.npy")
    assert set(saved["truncated_frac"]) == {"train", "dev", "test"}


def test_vector_is_mean_over_all_positions(tiny_cache):
    """DistilBERT: trung bình trên cả 512 vị trí, tính cả padding (D6), không phải mean có mask."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    splits, tmp_path, _ = tiny_cache
    matrix, index = embed.load_cache("virecax", "tiny", tmp_path / "cache")
    tok, model = AutoTokenizer.from_pretrained(TINY), AutoModel.from_pretrained(TINY).eval()
    text = embed.prepare_text(splits.dev["text"].iloc[0])
    enc = tok([text], max_length=512, truncation=True, padding="max_length", return_tensors="pt")
    with torch.no_grad():
        expected = model(**enc).last_hidden_state.mean(dim=1)[0].numpy()
    np.testing.assert_allclose(matrix[index[splits.dev["id"].iloc[0]]], expected, rtol=1e-4, atol=1e-5)


def test_truncation_counted_before_cut(tiny_cache):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TINY)
    assert embed.count_tokens(tok, ["a " * 600])[0] > embed.MAX_LENGTH
