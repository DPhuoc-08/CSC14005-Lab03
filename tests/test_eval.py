"""Test L-I3 (#5): độ đo, báo cáo, khóa test, check_numbers. Chạy trên log giả sinh bằng RunLogger."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import f1_score

from lab03 import contracts
from lab03.eval import check_numbers, metrics, report

N_DEV, N_TEST, N_VERSIONS = 60, 40, 6


# ---------------------------------------------------------------- dữ liệu giả
def _probs(rng, y, n_classes, noise):
    """Xác suất đúng nhãn với độ nhiễu `noise` (nhỏ thì tốt)."""
    logits = rng.normal(size=(len(y), n_classes)) * noise
    logits[np.arange(len(y)), y] += 2.0
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


@pytest.fixture
def lab(tmp_path):
    """Một dataset 'emscad' (2 lớp) và 'virecax' (3 lớp) giả, mỗi cấu hình 3 seed."""
    rng = np.random.default_rng(1)
    paths = report.Paths(runs=tmp_path / "runs", data=tmp_path / "data",
                         manifests=tmp_path / "manifests", reports=tmp_path / "reports")
    shas = {}
    labels = {}
    for ds, k in (("emscad", 2), ("virecax", 3)):
        d = paths.data / ds
        d.mkdir(parents=True)
        y_dev, y_test = rng.integers(0, k, N_DEV), rng.integers(0, k, N_TEST)
        pd.DataFrame({"id": [f"d{i}" for i in range(N_DEV)], "text": "x", "label": y_dev}).to_parquet(d / "dev.parquet")
        pd.DataFrame({"id": [f"t{i}" for i in range(N_TEST)], "text": "x"}).to_parquet(d / "test.parquet")
        pd.DataFrame({"id": [f"t{i}" for i in range(N_TEST)], "label": y_test}).to_parquet(d / contracts.TEST_LABELS_FILE)
        paths.manifests.mkdir(exist_ok=True)
        (paths.manifests / f"{ds}.json").write_text(json.dumps({"dataset": ds}), encoding="utf-8")
        shas[ds] = hashlib.sha256((paths.manifests / f"{ds}.json").read_bytes()).hexdigest()
        labels[ds] = (y_dev, y_test, k)
    for ds in ("emscad", "virecax"):
        y_dev, y_test, k = labels[ds]
        for strategy, noise in (("s1", 2.0), ("s2", 1.0)):
            for seed in range(3):
                cfg = {"dataset": ds, "strategy": strategy, "batch_epochs": 1, "learner": "distilbert-cnn",
                       "manifest_sha256": shas[ds]}
                lg = contracts.RunLogger(cfg, seed, root=paths.runs)
                for v in range(N_VERSIONS):
                    lg.log_version(v, 100 * v, accepted=(v % 2 == 0 or v == 0), f1_dev=0.5, train_sec=0.1)
                    lg.save_probs("dev", v, _probs(rng, y_dev, k, noise))
                    lg.save_probs("test", v, _probs(rng, y_test, k, noise))
    return paths, labels


# Run offline 100% (1 version) cho mỗi seed, kèm meta.yaml; cần cho mọi lần mở khóa test (C1, C2).
def add_offline(paths, labels, ds, seeds=(0, 1, 2), train_sec=5.0):
    y_dev, y_test, k = labels[ds]
    rng = np.random.default_rng(9)
    sha = report._sha256(paths.manifests / f"{ds}.json")
    for seed in seeds:
        cfg = {"dataset": ds, "strategy": "offline", "learner": "distilbert-cnn", "manifest_sha256": sha}
        lg = contracts.RunLogger(cfg, seed, root=paths.runs)
        lg.log_version(0, 5000, True, 0.5, train_sec)
        lg.save_probs("dev", 0, _probs(rng, y_dev, k, 0.5))
        lg.save_probs("test", 0, _probs(rng, y_test, k, 0.5))
        (lg.dir / "meta.yaml").write_text(yaml.safe_dump({"machine": {"system": "Linux", "machine": "x86_64", "processor": "cpu-x"}}))


def _guard_test_labels(monkeypatch):
    """Báo lỗi nếu bất kỳ đường nào mở test_labels.parquet."""
    real_read_parquet, real_read_bytes, real_open = pd.read_parquet, Path.read_bytes, Path.open

    def bad(path):
        if contracts.TEST_LABELS_FILE in str(path):
            raise AssertionError("test_labels.parquet was opened")

    monkeypatch.setattr(pd, "read_parquet", lambda p, *a, **k: (bad(p), real_read_parquet(p, *a, **k))[1])
    monkeypatch.setattr(Path, "read_bytes", lambda self: (bad(self), real_read_bytes(self))[1])
    monkeypatch.setattr(Path, "open", lambda self, *a, **k: (bad(self), real_open(self, *a, **k))[1])


# ---------------------------------------------------------------- metrics
def test_scores_matches_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 200)
    probs = _probs(rng, y, 3, 1.5)
    s = metrics.scores(y, probs)
    pred = probs.argmax(1)
    assert s["macro_f1"] == pytest.approx(f1_score(y, pred, average="macro"))
    assert s["accuracy"] == pytest.approx((pred == y).mean())
    assert s["f1_per_class"] == pytest.approx(list(f1_score(y, pred, average=None)))
    assert 0 <= s["macro_precision"] <= 1 and 0 <= s["macro_recall"] <= 1


def test_binary_extra():
    y = np.array([0, 0, 1, 1, 1, 0])
    probs = np.array([[.9, .1], [.6, .4], [.2, .8], [.3, .7], [.55, .45], [.4, .6]])
    out = metrics.binary_extra(y, probs)
    assert out["f1_fake"] == pytest.approx(f1_score(y, probs.argmax(1), pos_label=1))
    assert 0 < out["pr_auc"] <= 1
    with pytest.raises(ValueError):
        metrics.binary_extra(np.array([0, 1, 2]), np.full((3, 3), 1 / 3))


def test_ece_perfect_and_overconfident():
    y = np.array([0, 1, 0, 1])
    perfect = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    assert metrics.ece(y, perfect) == pytest.approx(0.0)
    wrong = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])  # tin 1.0 mà sai hết
    assert metrics.ece(y, wrong) == pytest.approx(1.0)
    half = np.array([[0.75, 0.25]] * 4)  # độ tin 0.75, đúng 2/4 = 0.5
    assert metrics.ece(np.array([0, 0, 1, 1]), half) == pytest.approx(0.25)


def test_oscillation():
    assert metrics.oscillation([0.5, 0.5, 0.5]) == 0.0
    f1 = [0.5, 0.6, 0.4, 0.7]
    assert metrics.oscillation(f1) == pytest.approx(np.std(np.diff(f1), ddof=0))
    assert metrics.oscillation([0.5]) == 0.0


def test_serving_versions():
    df = pd.DataFrame({"version": range(6), "n_seen": 0, "accepted": [0, 1, 0, 0, 1, 0],
                       "f1_dev": 0.0, "train_sec": 0.0})
    # v0 luôn được nhận dù accepted=0
    assert metrics.serving_versions(df, "s2").tolist() == [0, 1, 1, 1, 4, 4]
    assert metrics.serving_versions(df, "s3").tolist() == [0, 1, 1, 1, 4, 4]
    assert metrics.serving_versions(df, "s1").tolist() == [0, 1, 2, 3, 4, 5]


def test_paired_bootstrap():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 300)
    good = [_probs(rng, y, 3, 0.5) for _ in range(3)]
    bad = [_probs(rng, y, 3, 4.0) for _ in range(3)]
    res = metrics.paired_bootstrap(y, good, bad, n_boot=500, seed=0)
    expected = np.mean([f1_score(y, g.argmax(1), average="macro") - f1_score(y, b.argmax(1), average="macro")
                        for g, b in zip(good, bad)])
    assert res["mean"] == pytest.approx(expected)
    assert res["ci_low"] > 0 and res["ci_low"] <= res["ci_high"] and res["B"] == 500
    assert res == metrics.paired_bootstrap(y, good, bad, n_boot=500, seed=0)  # tái lập
    same = metrics.paired_bootstrap(y, good, good, n_boot=200, seed=0)
    assert same["mean"] == 0 and same["ci_low"] <= 0 <= same["ci_high"]


# ---------------------------------------------------------------- report
def test_report_outputs_and_schema(lab):
    paths, _ = lab
    facts = report.generate(paths, n_boot=200)
    on_disk = yaml.safe_load((paths.reports / "facts.yaml").read_text(encoding="utf-8"))
    assert set(on_disk["_meta"]) == {"generated_at", "commit", "unlocked", "e_star"}
    assert on_disk["_meta"]["unlocked"] == {"virecax": False, "emscad": False}
    entry = on_disk["emscad.s2_e1.dev.macro_f1"]
    assert set(entry) == {"mean", "std", "n_seeds", "runs"} and entry["n_seeds"] == 3 and len(entry["runs"]) == 3
    diff = on_disk["emscad.s1_e1_vs_s2_e1.dev.diff_macro_f1"]
    assert set(diff) == {"mean", "ci_low", "ci_high", "B", "runs_a", "runs_b"} and diff["B"] == 200
    assert "emscad.s2_e1.dev.pr_auc" in on_disk and "virecax.s2_e1.dev.pr_auc" not in on_disk  # chỉ 2 lớp
    assert "virecax.s2_e1.dev.f1_class2" in on_disk
    assert not any(".test." in k for k in on_disk)
    assert (paths.reports / "tables" / "emscad_dev.csv").exists()
    assert (paths.reports / "tables" / "emscad_dev.md").exists()
    assert (paths.reports / "figures" / "emscad_dev_f1_by_version.png").stat().st_size > 0
    assert facts["_meta"]["unlocked"]["emscad"] is False


def test_report_without_unlock_never_opens_test_labels(lab, monkeypatch):
    paths, _ = lab
    _guard_test_labels(monkeypatch)
    report.generate(paths, n_boot=50)  # nếu mở nhãn test thì AssertionError


def test_unlock_logs_and_second_unlock_needs_reason(lab):
    paths, labels = lab
    add_offline(paths, labels, "emscad")
    report.generate(paths, unlock_dataset="emscad", n_boot=50)
    log = (paths.reports / report.UNLOCK_LOG).read_text(encoding="utf-8").splitlines()
    assert len(log) == 1
    for field in ("ts=", "dataset=emscad", "commit=", "labels_sha256=", "runs=", "reason=-"):
        assert field in log[0]
    facts = yaml.safe_load((paths.reports / "facts.yaml").read_text(encoding="utf-8"))
    assert facts["_meta"]["unlocked"] == {"virecax": False, "emscad": True}
    assert "emscad.s2_e1.test.macro_f1" in facts and "virecax.s2_e1.test.macro_f1" not in facts

    with pytest.raises(SystemExit):  # lần hai không có --reason
        report.generate(paths, unlock_dataset="emscad", n_boot=50)
    assert len((paths.reports / report.UNLOCK_LOG).read_text(encoding="utf-8").splitlines()) == 1

    report.generate(paths, unlock_dataset="emscad", reason="fix typo", n_boot=50)
    lines = (paths.reports / report.UNLOCK_LOG).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and "reason=fix typo" in lines[1]


def test_plain_report_keeps_unlocked_test_numbers(lab, monkeypatch):
    paths, labels = lab
    add_offline(paths, labels, "emscad")
    report.generate(paths, unlock_dataset="emscad", n_boot=50)
    before = yaml.safe_load((paths.reports / "facts.yaml").read_text(encoding="utf-8"))
    _guard_test_labels(monkeypatch)
    report.generate(paths, n_boot=50)
    after = yaml.safe_load((paths.reports / "facts.yaml").read_text(encoding="utf-8"))
    assert after["emscad.s2_e1.test.macro_f1"] == before["emscad.s2_e1.test.macro_f1"]
    assert after["_meta"]["unlocked"]["emscad"] is True


def test_report_rejects_stale_manifest(lab):
    paths, _ = lab
    (paths.manifests / "emscad.json").write_text('{"dataset": "emscad", "changed": true}', encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        report.generate(paths, n_boot=50)
    assert "manifest" in str(exc.value)


def test_oracle_gap_and_oscillation_values(lab):
    paths, labels = lab
    runs = [r for r in report.load_runs(paths) if r.dataset == "emscad" and r.name == "s2_e1" and r.seed == 0]
    y_dev = labels["emscad"][0]
    m, series = report.run_metrics(runs[0], "dev", y_dev)
    assert m["oracle_gap"] == pytest.approx(series["f1_cand"].max() - series["f1_serving"][-1])
    assert m["oracle_gap"] >= 0
    assert m["oscillation"] == pytest.approx(np.std(np.diff(series["f1_serving"]), ddof=0))
    assert m["mean_f1"] == pytest.approx(series["f1_serving"].mean())
    # s2: v1,v3,v5 không được nhận nên phục vụ giữ bản chẵn gần nhất
    assert series["f1_serving"][1] == series["f1_serving"][0]


# ---------------------------------------------------------------- check_numbers
def make_pdf(path: Path, lines: list[str]) -> None:
    """PDF tối thiểu một trang, font Helvetica, mỗi dòng một lệnh Tj."""
    body = "BT /F1 12 Tf 14 TL 50 750 Td " + " ".join(f"({ln}) Tj T*" for ln in lines) + " ET"
    objs = ["<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
            "/Resources << /Font << /F1 5 0 R >> >> >>",
            f"<< /Length {len(body)} >>\nstream\n{body}\nendstream",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offsets = "%PDF-1.4\n", []
    for i, obj in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{obj}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    path.write_bytes(out.encode("latin-1"))


def test_check_numbers_lists_only_wrong_number(tmp_path):
    facts = {"_meta": {"commit": "abc"},
             "emscad.s2_e1.dev.macro_f1": {"mean": 0.4821, "std": 0.0123, "n_seeds": 3, "runs": ["r1"]},
             "emscad.a_vs_b.dev.diff_macro_f1": {"mean": 0.0123, "ci_low": -0.004, "ci_high": 0.029, "B": 10000,
                                                 "runs_a": ["r1"], "runs_b": ["r2"]}}
    (tmp_path / "facts.yaml").write_text(yaml.safe_dump(facts), encoding="utf-8")
    (tmp_path / "manual.yaml").write_text(
        yaml.safe_dump({"paper_f1": {"value": 61.37, "source": "paper p.20, Table 16"}}), encoding="utf-8")
    make_pdf(tmp_path / "r.pdf", [
        "S2 reaches 48.21 percent macro F1 (std 1.23) in Section 5.2.",     # đúng, mục 5.2 bị bỏ qua
        "The difference is 0.0123 with CI [-0.4, 2.9].",                       # đúng
        "The paper reports 61.37 on ViReCAX, doi 10.1007/s00521-026-12153-5.",  # có nguồn thủ công; DOI bỏ qua
        "Our EMA reaches 57.89 which is not in facts.",                         # sai
    ])
    res = check_numbers.check(tmp_path / "r.pdf", tmp_path / "facts.yaml", tmp_path / "manual.yaml")
    assert [u["text"] for u in res["unsourced"]] == ["57.89"]
    out = tmp_path / "out.json"
    rc = check_numbers.main(["--pdf", str(tmp_path / "r.pdf"), "--facts", str(tmp_path / "facts.yaml"),
                             "--manual", str(tmp_path / "manual.yaml"), "--out", str(out)])
    assert rc == 1 and json.loads(out.read_text(encoding="utf-8"))["unsourced"][0]["text"] == "57.89"


def test_check_numbers_manual_requires_source(tmp_path):
    (tmp_path / "facts.yaml").write_text("_meta: {}\n", encoding="utf-8")
    (tmp_path / "manual.yaml").write_text("x: {value: 1.5}\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        check_numbers.load_allowed(tmp_path / "facts.yaml", tmp_path / "manual.yaml")


# ---------------------------------------------------------------- sửa theo review PR #34
def test_config_name_and_split_key():
    assert report.config_name({"strategy": "ema", "batch_epochs": 5, "variant": "a0.7"}) == "ema_e5_a0.7"
    assert report.config_name({"strategy": "s2", "batch_epochs": 1, "learner": "dummy"}) == "s2_e1_dummy"
    assert report.config_name({"strategy": "s2", "batch_epochs": 1, "learner": "distilbert-cnn"}) == "s2_e1"
    assert report.config_name({"strategy": "s2", "name": "custom", "learner": "dummy"}) == "custom"
    assert report.split_key("virecax.ema_e5_a0.7.test.macro_f1") == ("virecax", "ema_e5_a0.7", "test")
    assert report.split_key("emscad.ema_e5_a0.7_vs_s2_e5.dev.diff_macro_f1") == (
        "emscad", "ema_e5_a0.7_vs_s2_e5", "dev")


def test_dotted_config_name_survives_second_dataset_unlock(lab):
    paths, labels = lab
    add_offline(paths, labels, "emscad")
    y_dev, y_test, k = labels["emscad"]
    sha = hashlib.sha256((paths.manifests / "emscad.json").read_bytes()).hexdigest()
    rng = np.random.default_rng(5)
    for seed in range(3):
        cfg = {"dataset": "emscad", "strategy": "ema", "batch_epochs": 5, "variant": "a0.7",
               "learner": "distilbert-cnn", "manifest_sha256": sha}
        lg = contracts.RunLogger(cfg, seed, root=paths.runs)
        for v in range(N_VERSIONS):
            lg.log_version(v, 100 * v, accepted=True, f1_dev=0.5, train_sec=0.1)
            lg.save_probs("dev", v, _probs(rng, y_dev, k, 1.0))
            lg.save_probs("test", v, _probs(rng, y_test, k, 1.0))
    report.generate(paths, unlock_dataset="emscad", n_boot=50)
    key = "emscad.ema_e5_a0.7.test.macro_f1"
    first = yaml.safe_load((paths.reports / "facts.yaml").read_text(encoding="utf-8"))
    assert key in first
    add_offline(paths, labels, "virecax")
    report.generate(paths, unlock_dataset="virecax", n_boot=50)  # EMSCAD không tính lại: số test phải được giữ
    second = yaml.safe_load((paths.reports / "facts.yaml").read_text(encoding="utf-8"))
    assert second[key] == first[key]


def test_dummy_and_real_runs_do_not_collide(lab):
    paths, labels = lab
    y_dev, y_test, k = labels["emscad"]
    sha = hashlib.sha256((paths.manifests / "emscad.json").read_bytes()).hexdigest()
    rng = np.random.default_rng(6)
    for seed in range(3):
        cfg = {"dataset": "emscad", "strategy": "s2", "batch_epochs": 1, "learner": "dummy", "manifest_sha256": sha}
        lg = contracts.RunLogger(cfg, seed, root=paths.runs)
        for v in range(N_VERSIONS):
            lg.log_version(v, 100 * v, accepted=True, f1_dev=0.5, train_sec=0.1)
            lg.save_probs("dev", v, _probs(rng, y_dev, k, 1.0))
            lg.save_probs("test", v, _probs(rng, y_test, k, 1.0))
    facts = report.generate(paths, n_boot=50, include_dummy=True)
    assert "emscad.s2_e1.dev.macro_f1" in facts and "emscad.s2_e1_dummy.dev.macro_f1" in facts
    # mặc định: lần chạy giả không vào facts, bảng hay cặp so sánh
    facts = report.generate(paths, n_boot=50)
    assert "emscad.s2_e1.dev.macro_f1" in facts
    assert not [k for k in facts if "dummy" in k]


def _add_dummy(paths, labels, ds="emscad", seeds=(0, 1, 2)):
    y_dev, y_test, k = labels[ds]
    sha = report._sha256(paths.manifests / f"{ds}.json")
    rng = np.random.default_rng(6)
    for seed in seeds:
        cfg = {"dataset": ds, "strategy": "s2", "batch_epochs": 5, "learner": "dummy", "manifest_sha256": sha}
        lg = contracts.RunLogger(cfg, seed, root=paths.runs)
        for v in range(N_VERSIONS):
            lg.log_version(v, 100 * v, accepted=True, f1_dev=0.5, train_sec=0.1)
            lg.save_probs("dev", v, _probs(rng, y_dev, k, 1.0))
            lg.save_probs("test", v, _probs(rng, y_test, k, 1.0))


def test_unlock_without_real_runs_fails_and_logs_nothing(lab, monkeypatch):
    paths, labels = lab
    import shutil
    for d in list(paths.runs.iterdir()):  # chỉ giữ run dummy của EMSCAD
        shutil.rmtree(d)
    _add_dummy(paths, labels)
    _guard_test_labels(monkeypatch)
    with pytest.raises(SystemExit, match="No valid runs"):
        report.generate(paths, unlock_dataset="emscad", n_boot=50)
    assert not (paths.reports / report.UNLOCK_LOG).exists()
    assert not (paths.reports / "facts.yaml").exists()


def test_stale_dummy_test_facts_are_dropped_but_real_ones_kept(lab, monkeypatch):
    paths, labels = lab
    add_offline(paths, labels, "emscad")
    report.generate(paths, unlock_dataset="emscad", n_boot=50)
    facts_path = paths.reports / "facts.yaml"
    old = yaml.safe_load(facts_path.read_text(encoding="utf-8"))
    old["emscad.s2_e5_dummy.test.macro_f1"] = {"mean": 0.5}
    old["emscad.s2_e5_dummy_vs_s1_e5.test.diff_macro_f1"] = {"mean": 0.1}
    old["emscad.s2_e5_vs_s1_e5_dummy.test.diff_macro_f1"] = {"mean": 0.1}
    facts_path.write_text(yaml.safe_dump(old, sort_keys=False), encoding="utf-8")
    _guard_test_labels(monkeypatch)
    after = report.generate(paths, n_boot=50)
    assert not [k for k in after if "dummy" in k]
    assert after["emscad.s2_e1.test.macro_f1"] == old["emscad.s2_e1.test.macro_f1"]
    assert after["_meta"]["unlocked"]["emscad"] is True


def test_failed_computation_does_not_write_unlock_log(lab, monkeypatch):
    paths, _ = lab

    def boom(*a, **k):
        raise RuntimeError("missing probs")

    monkeypatch.setattr(report, "compute_split", boom)
    with pytest.raises(RuntimeError):
        report.generate(paths, unlock_dataset="emscad", n_boot=50)
    assert not (paths.reports / report.UNLOCK_LOG).exists()


def test_check_numbers_is_sign_sensitive(tmp_path):
    facts = {"_meta": {}, "emscad.a_vs_b.dev.diff_macro_f1": {
        "mean": -0.0123, "ci_low": -0.031, "ci_high": 0.004, "B": 10000, "runs_a": [], "runs_b": []}}
    (tmp_path / "facts.yaml").write_text(yaml.safe_dump(facts), encoding="utf-8")
    make_pdf(tmp_path / "r.pdf", ["Difference -0.0123 and CI [-3.1, 0.4].", "Wrong sign 0.0123 here and -0.4 too."])
    res = check_numbers.check(tmp_path / "r.pdf", tmp_path / "facts.yaml", None)
    assert [u["text"] for u in res["unsourced"]] == ["0.0123", "-0.4"]


def test_check_numbers_reads_thousands_and_skips_arxiv(tmp_path):
    facts = {"_meta": {}, "virecax.c1_time.dev.train_sec_offline": {"mean": 1429.4991, "std": 3.2, "n_seeds": 3}}
    (tmp_path / "facts.yaml").write_text(yaml.safe_dump(facts), encoding="utf-8")
    make_pdf(tmp_path / "r.pdf", [
        "Retraining takes 1,429.50 s on the CPU.",                # đúng, đọc nguyên số có dấu phẩy
        "Another run took 1,214.98 s.",                            # sai: phải báo cả số, không cắt còn 214.98
        "Sanh et al., arXiv preprint arXiv:1910.01108, 2019.",     # mã arXiv bỏ qua
        "Values 0.0123,0.0456 with no space.",                     # hai số liệu riêng, không phải hàng nghìn
    ])
    res = check_numbers.check(tmp_path / "r.pdf", tmp_path / "facts.yaml", None)
    assert [u["text"] for u in res["unsourced"]] == ["1,214.98", "0.0123", "0.0456"]
