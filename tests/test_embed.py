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


# ---------------------------------------------------------------- K9: trọng số thiếu trong checkpoint
TINY_XLMR = "hf-internal-testing/tiny-xlm-roberta"  # giống ViSoBERT: checkpoint không có pooler.dense.*


def _need_hf():
    pytest.importorskip("torch", reason="torch not installed (GPU requirements only)")
    pytest.importorskip("transformers", reason="transformers not installed (GPU requirements only)")


def test_missing_pooler_is_initialised_reproducibly():
    _need_hf()
    import torch

    try:
        m1, missing1, sha1_ = embed.load_encoder(TINY_XLMR)
    except OSError as exc:
        pytest.skip(f"cannot download {TINY_XLMR}: {exc}")
    before = torch.random.get_rng_state()
    m2, missing2, sha2_ = embed.load_encoder(TINY_XLMR)
    assert torch.equal(torch.random.get_rng_state(), before)  # RNG chung không bị đổi
    assert missing1 == missing2 == ["pooler.dense.bias", "pooler.dense.weight"]
    assert sha1_ == sha2_ and sha1_ is not None
    assert torch.equal(m1.pooler.dense.weight, m2.pooler.dense.weight)
    assert not any(p.requires_grad for p in m1.parameters())


def test_manifest_records_random_init(toy_splits, tmp_path):
    _need_hf()
    try:
        manifest = embed.build_cache(toy_splits, TINY_XLMR, tmp_path / "cache", bb="tinyxlmr", batch_size=16,
                                     device="cpu", manifest_dir=tmp_path / "manifests", max_length=64)
    except OSError as exc:
        pytest.skip(f"cannot download {TINY_XLMR}: {exc}")
    assert manifest["missing_keys"] == ["pooler.dense.bias", "pooler.dense.weight"]
    assert manifest["random_init_seed"] == embed.INIT_SEED and len(manifest["random_init_sha256"]) == 64
    again = embed.build_cache(toy_splits, TINY_XLMR, tmp_path / "cache2", bb="tinyxlmr", batch_size=16,
                              device="cpu", manifest_dir=tmp_path / "manifests2", max_length=64)
    assert again["npy_sha256"] == manifest["npy_sha256"]  # cùng seed thì cùng cache


def test_distilbert_manifest_has_no_random_init(tiny_cache):
    _, _, manifest = tiny_cache
    assert manifest["missing_keys"] == [] and manifest["random_init_seed"] is None
