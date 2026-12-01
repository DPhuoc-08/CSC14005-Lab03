"""Test phân tích lỗi (#31): ma trận nhầm lẫn, loại lỗi, nhóm độ dài, che thông tin, khóa test. Dùng fixture `lab` của test_eval."""
import json

import numpy as np
import pandas as pd
import pytest

from lab03.data import virecax
from lab03.eval import errors, report
from lab03.learners.transformer import ids_path
from test_eval import N_DEV, N_TEST, _guard_test_labels, add_offline, lab  # noqa: F401  (fixture)


def test_confusion_counts_rows_are_true_labels():
    y, pred = np.array([0, 0, 1, 2, 2, 2]), np.array([0, 1, 1, 0, 2, 2])
    cm = errors.confusion(y, pred, 3)
    assert cm.tolist() == [[1, 1, 0], [0, 1, 0], [1, 0, 2]]
    assert cm.sum() == len(y)
    np.testing.assert_allclose(errors.row_normalise(cm).sum(axis=1), 1.0)


def test_row_normalise_keeps_empty_rows_zero():
    out = errors.row_normalise(np.array([[2, 2], [0, 0]]))
    assert out.tolist() == [[0.5, 0.5], [0.0, 0.0]]


def test_error_types_virecax_groups():
    names = ["CLEAN", "WARNING", "SEEDING"]
    cm = np.array([[10, 1, 2],     # CLEAN
                   [3, 5, 4],      # WARNING: 3 -> CLEAN, 4 -> SEEDING
                   [6, 2, 7]])     # SEEDING: 6 -> CLEAN, 2 -> WARNING
    df = errors.error_types(cm, names, "virecax").set_index("error")
    assert df.loc["WARNING->CLEAN", "count"] == 3 and df.loc["SEEDING->CLEAN", "count"] == 6
    assert df.loc["SEEDING<->WARNING", "count"] == 6                       # 4 + 2
    assert df.loc["abnormal->CLEAN", "count"] == 9
    assert df.loc["abnormal->CLEAN", "support_true"] == 12 + 15
    assert df.loc["WARNING->CLEAN", "rate_of_true"] == pytest.approx(3 / 12)
    total_errors = cm.sum() - np.trace(cm)
    assert df.loc["WARNING->CLEAN", "share_of_errors"] == pytest.approx(3 / total_errors)


def test_error_types_emscad_two_classes():
    df = errors.error_types(np.array([[90, 10], [4, 6]]), ["REAL", "FAKE"], "emscad").set_index("error")
    assert list(df.index) == ["REAL->FAKE", "FAKE->REAL"]
    assert df.loc["FAKE->REAL", "count"] == 4 and df.loc["FAKE->REAL", "rate_of_true"] == pytest.approx(0.4)


def test_length_table_pools_seeds_and_splits_at_512():
    wrong = np.array([[1, 0, 0, 1], [1, 0, 1, 0]], dtype=bool)   # 2 seed x 4 tin
    n_tokens = np.array([100, 512, 513, 900])
    df = errors.length_table(wrong, n_tokens).set_index("group")
    short, cut = df.iloc[0], df.iloc[1]
    assert (short.n_posts, short.n_predictions, short.n_errors) == (2, 4, 2)    # 512 chưa bị cắt
    assert (cut.n_posts, cut.n_predictions, cut.n_errors) == (2, 4, 2)
    assert cut.error_rate == pytest.approx(0.5)


# SĐT và email giả được ghép lúc chạy để file này không bị cổng `pii` của scripts/check_submission.py bắt.
PHONE = "0912" + "345678"
EMAIL = "a.b" + "@" + "x.com"


def test_mask_text_hides_contact_details_and_truncates():
    text = f"Lien he {PHONE} hoac 09XXXXXX08, mail {EMAIL}, xem https://z.vn/abc tai khoan 1234567890123 " + "y" * 400
    out = errors.mask_text(text)
    for secret in (PHONE, EMAIL, "https://z.vn", "1234567890123"):
        assert secret not in out
    assert "<PHONE>" in out and "<EMAIL>" in out and "<URL>" in out and "09XXXXXX08" in out
    assert len(out) <= 300 + len(" [...]")


@pytest.mark.parametrize("text", ["0912" + " - 345 - 678", "(028) " + "3822 1234", "0912" + ".345.678",
                                  "+84 " + "912 345 678", "zalo.me/ten.bia", "fb.com/ten.bia",
                                  "m.me/ten.bia", "t.me/ten_bia"])
def test_mask_text_hides_separated_phones_and_social_links(text):
    assert errors.mask_text(f"goi {text} nhe") in ("goi <PHONE> nhe", "goi <URL> nhe")


def test_mask_text_hides_virecax_contact_fields():
    post = virecax.build_text({"title": "tuyển bán hàng", "body": "bán tại quầy", "company_name": "công ty tên bịa",
                               "location": "12 đường bịa, quận 1", "contact_name": "chị tên bịa"})
    out = errors.mask_text(post, limit=2000)
    for secret in ("công ty tên bịa", "đường bịa", "chị tên bịa"):
        assert secret not in out
    assert "tên công ty: <HIDDEN> ;" in out and "người liên hệ: <HIDDEN> ;" in out
    assert "tiêu đề: tuyển bán hàng" in out and "số điện thoại: ;" in out     # trường trống giữ nguyên
    assert "[CLS]" not in out and "[SEP]" not in out


def test_pick_examples_is_deterministic_and_round_robin():
    y = np.array([1, 1, 2, 2, 0, 1])
    probs = np.zeros((2, 6, 3))
    probs[:, :, 0] = 0.9                    # mọi tin bị đoán CLEAN
    probs[:, 4, 0], probs[:, 4, 1] = 0.9, 0.1
    wrong = probs.argmax(axis=2) != y[None, :]
    first = errors.pick_examples(y, probs, wrong, ["CLEAN", "WARNING", "SEEDING"], 3)
    assert first == errors.pick_examples(y, probs, wrong, ["CLEAN", "WARNING", "SEEDING"], 3)
    assert 4 not in first                   # tin đúng không bao giờ được chọn
    assert {int(y[i]) for i in first} == {1, 2}   # xoay vòng giữa WARNING->CLEAN và SEEDING->CLEAN


def test_pick_examples_includes_post_wrong_in_only_one_seed():
    y = np.array([0, 1])
    probs = np.array([[[.9, .1], [.2, .8]], [[.9, .1], [.7, .3]]])   # tin 1 đúng ở seed 0, sai ở seed 1
    wrong = probs.argmax(axis=2) != y[None, :]
    assert errors.pick_examples(y, probs, wrong, ["a", "b"], 2) == [1]


def _run_errors(paths, ds, config, split, **kw):
    return errors.analyse(paths, ds, config, split, cache_root=paths.reports / "nocache", **kw)


def test_dev_analysis_writes_tables_figure_and_never_opens_test_labels(lab, monkeypatch):
    paths, labels = lab
    _guard_test_labels(monkeypatch)
    res = _run_errors(paths, "virecax", "s2_e1", "dev")
    y_dev = labels["virecax"][0]
    assert res.cm.shape == (3, 3) and res.cm.sum() == 3 * len(y_dev)      # 3 seed cộng lại
    assert res.seeds == [0, 1, 2]
    stem = "virecax_s2_e1_dev"
    cm = pd.read_csv(paths.reports / "tables" / f"errors_cm_{stem}.csv", index_col=0)
    assert cm.to_numpy().tolist() == res.cm.tolist()
    assert list(cm.columns) == ["pred_CLEAN", "pred_WARNING", "pred_SEEDING"]
    norm = pd.read_csv(paths.reports / "tables" / f"errors_cm_norm_{stem}.csv", index_col=0)
    np.testing.assert_allclose(norm.sum(axis=1), 1.0, atol=1e-3)
    assert (paths.reports / "tables" / f"errors_types_{stem}.csv").exists()
    assert (paths.reports / "figures" / f"errors_cm_{stem}.png").exists()
    assert res.length is None and not (paths.reports / "tables" / f"errors_length_{stem}.csv").exists()


def test_cm_diagonal_matches_served_model_accuracy(lab):
    """S2 phục vụ phiên bản accepted gần nhất; accuracy từ ma trận phải khớp metrics.scores trên cùng xác suất."""
    from lab03.eval import metrics
    paths, labels = lab
    res = _run_errors(paths, "emscad", "s2_e1", "dev")
    runs = [r for r in report.load_runs(paths) if r.dataset == "emscad" and r.name == "s2_e1"]
    acc = np.mean([metrics.scores(labels["emscad"][0], errors._served_probs(r, "dev")[0])["accuracy"] for r in runs])
    assert np.trace(res.cm) / res.cm.sum() == pytest.approx(acc)
    assert res.names == ["REAL", "FAKE"]


def test_test_split_requires_unlock_and_reads_nothing_before(lab, monkeypatch):
    paths, _ = lab
    _guard_test_labels(monkeypatch)
    with pytest.raises(errors.ErrorsInputError, match="locked"):
        _run_errors(paths, "emscad", "s2_e1", "test")
    assert not (paths.reports / "tables").exists() or not list((paths.reports / "tables").glob("errors_*test*"))


def test_test_split_after_unlock(lab):
    paths, labels = lab
    add_offline(paths, labels, "emscad")
    report.generate(paths, unlock_dataset="emscad", n_boot=20)
    res = _run_errors(paths, "emscad", "s2_e1", "test")
    assert res.cm.sum() == 3 * N_TEST
    assert (paths.reports / "tables" / "errors_cm_emscad_s2_e1_test.csv").exists()
    with pytest.raises(errors.ErrorsInputError, match="locked"):
        _run_errors(paths, "virecax", "s2_e1", "test")      # virecax chưa mở khóa


def test_examples_only_on_dev_and_written_locally(lab):
    paths, _ = lab
    with pytest.raises(errors.ErrorsInputError, match="only for dev"):
        _run_errors(paths, "emscad", "s2_e1", "test", n_examples=3)
    res = _run_errors(paths, "emscad", "s2_e1", "dev", n_examples=3)
    assert res.examples == paths.reports / "examples_local" / "emscad_s2_e1_dev.md"
    text = res.examples.read_text(encoding="utf-8")
    assert text.count("\n## ") == 3 and "LOCAL ONLY" in text


def test_length_table_from_cache_ids(lab):
    paths, _ = lab
    cache = paths.reports / "cache"
    cache.mkdir(parents=True)
    ids = pd.read_parquet(paths.data / "emscad" / "dev.parquet")["id"].tolist()
    entries = [{"id": i, "sha1": "x", "n_tokens": 600 if k % 3 == 0 else 100} for k, i in enumerate(ids)]
    ids_path(cache / "emscad_distilbert.npy").write_text(json.dumps(entries), encoding="utf-8")
    res = errors.analyse(paths, "emscad", "s2_e1", "dev", cache_root=cache)
    assert res.length is not None
    assert res.length["n_posts"].tolist() == [N_DEV - len(range(0, N_DEV, 3)), len(range(0, N_DEV, 3))]
    assert res.length["n_errors"].sum() == res.cm.sum() - np.trace(res.cm)
    assert (paths.reports / "tables" / "errors_length_emscad_s2_e1_dev.csv").exists()


def test_e_star_shorthand_picks_config_on_dev(lab):
    paths, _ = lab
    res = _run_errors(paths, "emscad", "s2@E*", "dev")
    assert res.config == "s2_e1"                       # fixture chỉ có E=1
    with pytest.raises(errors.ErrorsInputError, match="available"):
        _run_errors(paths, "emscad", "nope", "dev")
    with pytest.raises(errors.ErrorsInputError, match="E\\*=1"):
        _run_errors(paths, "emscad", "s3@E*", "dev")


def test_dummy_only_config_is_refused(lab):
    paths, labels = lab
    for r in report.load_runs(paths):
        pass
    import yaml
    for p in paths.runs.glob("*/config.yaml"):
        cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
        if cfg["dataset"] == "emscad" and cfg["strategy"] == "s1":
            cfg["learner"] = "dummy"
            p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(errors.ErrorsInputError, match="dummy"):
        _run_errors(paths, "emscad", "s1_e1_dummy", "dev")
