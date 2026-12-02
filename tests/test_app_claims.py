"""Test bảng C1, C2 của app (#16 bước 8–9, #69). Dùng fixture `lab` của test_eval; thêm run offline 100%."""
import numpy as np
import pandas as pd
import pytest
import yaml

from lab03 import contracts
from lab03.eval import app_claims, report
from test_eval import N_VERSIONS, _guard_test_labels, _probs, add_offline as _add_offline, lab  # noqa: F401  (fixture)


def _add_meta(paths, ds, strategies=("s1", "s2"), processor="cpu-x", system="Linux", machine="x86_64"):
    """meta.yaml (thiết bị) cho run của các chiến lược đã cho; fixture `lab` không tạo meta."""
    for d in sorted(paths.runs.iterdir()):
        cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
        if cfg["dataset"] == ds and cfg["strategy"] in strategies:
            (d / "meta.yaml").write_text(
                yaml.safe_dump({"machine": {"system": system, "machine": machine, "processor": processor}})
            )


def _facts(paths):
    return yaml.safe_load((paths.reports / "facts.yaml").read_text(encoding="utf-8"))


def test_dev_c1_c2_tables_and_facts(lab):
    paths, labels = lab
    _add_offline(paths, labels, "virecax")
    _add_meta(paths, "virecax")
    report.generate(paths, n_boot=50)
    facts = _facts(paths)
    assert facts["_meta"]["e_star"]["virecax"] == 1
    assert facts["virecax.c1_time.dev.train_sec_offline"]["mean"] == pytest.approx(5.0)
    assert facts["virecax.c1_time.dev.train_sec_s2_update"]["mean"] == pytest.approx(0.1)
    assert "virecax.c1_time.dev.speedup" not in facts  # run gốc ở các phiên riêng: chỉ cặp `*_timing` mới cho tỷ lệ
    d = facts["virecax.c1_s2_vs_offline.dev.diff_macro_f1"]
    assert d["ci_low"] <= d["mean"] <= d["ci_high"] and d["B"] == 50
    for k in (10, 20, 30):
        diff = facts[f"virecax.c2_top{k}.dev.diff_recall"]
        assert diff["ci_low"] <= diff["mean"] <= diff["ci_high"]
        assert 0 <= facts[f"virecax.c2_top{k}.dev.recall_risk"]["mean"] <= 1
    c1 = pd.read_csv(paths.reports / "tables" / "c1_virecax_dev.csv")
    assert "Linux x86_64 cpu-x" in c1.loc[0, "device"] and c1.loc[0, "E_star"] == 1
    assert "separate sessions" in c1.loc[0, "time_status"] and pd.isna(c1.loc[0, "speedup"])
    c2 = pd.read_csv(paths.reports / "tables" / "c2_virecax_dev.csv")
    assert list(c2["k_percent"]) == [10, 20, 30]
    assert (paths.reports / "figures" / "c2_virecax_dev.png").exists()
    # emscad không có run offline: không có C1, C2 cho dataset đó, và không lỗi
    assert not any(k.startswith("emscad.c1_") or k.startswith("emscad.c2_") for k in facts)
    assert not (paths.reports / "tables" / "c1_emscad_dev.csv").exists()


def test_test_claims_only_after_unlock_and_use_dev_e_star(lab, monkeypatch):
    paths, labels = lab
    _add_offline(paths, labels, "virecax")
    _add_meta(paths, "virecax")
    _guard_test_labels(monkeypatch)
    report.generate(paths, n_boot=50)  # không mở khóa: không đọc nhãn test, không có số test
    assert not list(paths.reports.rglob("c*_virecax_test*"))
    assert not any(".test." in k for k in _facts(paths) if k != "_meta")
    monkeypatch.undo()
    report.generate(paths, unlock_dataset="virecax", n_boot=50)
    facts = _facts(paths)
    assert "virecax.c1_s2_vs_offline.test.diff_macro_f1" in facts and "virecax.c2_top20.test.recall_risk" in facts
    assert (paths.reports / "tables" / "c2_virecax_test.md").exists()
    # chạy thường sau mở khóa vẫn giữ số test của C1, C2
    report.generate(paths, n_boot=50)
    assert "virecax.c2_top10.test.diff_recall" in _facts(paths)


def test_choose_e_star_tie_goes_to_five():
    from types import SimpleNamespace as NS
    mk = lambda strat, e: [NS(cfg={"strategy": strat, "batch_epochs": e, "learner": "distilbert-cnn"})]  # noqa: E731
    by_name = {"s1_e1": mk("s1", 1), "s1_e5": mk("s1", 5), "s2_e1": mk("s2", 1), "s2_e5": mk("s2", 5)}
    table = {n: {"macro_f1": {"mean": 0.5}} for n in by_name}
    assert app_claims.choose_e_star(table, by_name) == 5
    table["s1_e1"]["macro_f1"]["mean"] = 0.6
    assert app_claims.choose_e_star(table, by_name) == 1
    assert app_claims.choose_e_star({}, {}) is None


def test_e_star_and_s2_ignore_other_backbones_and_variants():
    from types import SimpleNamespace

    by_name = {
        "s2_e1": [SimpleNamespace(cfg={"learner": "distilbert-cnn", "strategy": "s2", "batch_epochs": 1})],
        "s2_e5": [SimpleNamespace(cfg={"learner": "distilbert-cnn", "strategy": "s2", "batch_epochs": 5})],
        "a_visobert": [SimpleNamespace(cfg={"learner": "visobert-lstm", "strategy": "s2", "batch_epochs": 5})],
        "a_variant": [SimpleNamespace(cfg={
            "learner": "distilbert-cnn", "strategy": "s2", "batch_epochs": 5, "variant": "trial",
        })],
    }
    scores = {"s2_e1": 0.6, "s2_e5": 0.5, "a_visobert": 1.0, "a_variant": 1.0}
    table = {name: {"macro_f1": {"mean": score}} for name, score in scores.items()}
    assert app_claims.choose_e_star(table, by_name) == 1
    assert app_claims._find(by_name, "s2", 5) == "s2_e5"


def test_speedup_needs_same_device_metadata(lab):
    """Thiếu metadata của S2 hoặc khác máy: giữ thời gian gốc, không ghi tỷ lệ, ghi trạng thái không so được."""
    paths, labels = lab
    _add_offline(paths, labels, "virecax")  # offline có meta, S2 chưa có
    report.generate(paths, n_boot=50)
    facts = _facts(paths)
    assert "virecax.c1_time.dev.speedup" not in facts
    assert facts["virecax.c1_time.dev.train_sec_s2_update"]["mean"] == pytest.approx(0.1)
    c1 = pd.read_csv(paths.reports / "tables" / "c1_virecax_dev.csv")
    assert pd.isna(c1.loc[0, "speedup"]) and c1.loc[0, "time_status"].startswith("not comparable")
    assert "not comparable" in (paths.reports / "tables" / "c1_virecax_dev.md").read_text(encoding="utf-8")
    _add_meta(paths, "virecax", processor="cpu-other")  # khác máy với offline (cpu-x)
    report.generate(paths, n_boot=50)
    assert "virecax.c1_time.dev.speedup" not in _facts(paths)
    assert "different devices" in pd.read_csv(paths.reports / "tables" / "c1_virecax_dev.csv").loc[0, "time_status"]


def test_c1_does_not_compare_timings_with_architecture_only(lab):
    paths, labels = lab
    _add_offline(paths, labels, "virecax")
    _add_meta(paths, "virecax", strategies=("offline", "s1", "s2"), processor="x86_64")
    report.generate(paths, n_boot=50)
    facts = _facts(paths)
    assert facts["virecax.c1_time.dev.train_sec_offline"]["mean"] == pytest.approx(5.0)
    assert facts["virecax.c1_time.dev.train_sec_s2_update"]["mean"] == pytest.approx(0.1)
    assert "virecax.c1_time.dev.speedup" not in facts
    c1 = pd.read_csv(paths.reports / "tables" / "c1_virecax_dev.csv")
    assert pd.isna(c1.loc[0, "speedup"])
    assert c1.loc[0, "time_status"] == "not comparable: specific device metadata missing for at least one run"


def test_c1_does_not_compare_timings_with_generic_arm_processor(lab):
    paths, labels = lab
    _add_offline(paths, labels, "virecax")
    _add_meta(paths, "virecax", strategies=("offline", "s1", "s2"), system="Darwin", machine="arm64", processor="arm")
    target_runs = [r for r in report.load_runs(paths) if r.dataset == "virecax" and r.cfg["strategy"] in ("offline", "s2")]
    assert target_runs and app_claims._device_ids(target_runs) == [None] * len(target_runs)
    report.generate(paths, n_boot=50)
    facts = _facts(paths)
    assert facts["virecax.c1_time.dev.train_sec_offline"]["mean"] == pytest.approx(5.0)
    assert facts["virecax.c1_time.dev.train_sec_s2_update"]["mean"] == pytest.approx(0.1)
    assert "virecax.c1_time.dev.speedup" not in facts
    c1 = pd.read_csv(paths.reports / "tables" / "c1_virecax_dev.csv")
    assert pd.isna(c1.loc[0, "speedup"])
    assert c1.loc[0, "time_status"] == "not comparable: specific device metadata missing for at least one run"


@pytest.mark.parametrize("seeds", [(), (0,)])
def test_unlock_refused_when_offline_evidence_missing(lab, monkeypatch, seeds):
    """Thiếu offline 100% hoặc thiếu seed: không mở nhãn test, không có log, không có bảng test."""
    paths, labels = lab
    if seeds:
        _add_offline(paths, labels, "virecax", seeds=seeds)
    _guard_test_labels(monkeypatch)
    with pytest.raises(SystemExit, match="Cannot unlock"):
        report.generate(paths, unlock_dataset="virecax", n_boot=50)
    assert not (paths.reports / report.UNLOCK_LOG).exists()
    assert not list(paths.reports.rglob("*_test*"))


def _add_timing(paths, labels, ds, names=("offline_timing", "s2_e1_timing"), processor="cpu-t", sec=(8.0, 0.2)):
    """Run đo thời gian C1 (#69): cùng cấu hình gốc nhưng `name` riêng, kèm meta.yaml có tên CPU."""
    y_dev, y_test, k = labels[ds]
    sha = report._sha256(paths.manifests / f"{ds}.json")
    rng = np.random.default_rng(11)
    for name, train_sec in zip(names, sec):
        strategy = "offline" if name.startswith("offline") else "s2"
        for seed in range(3):
            cfg = {"dataset": ds, "strategy": strategy, "learner": "distilbert-cnn", "manifest_sha256": sha, "name": name}
            if strategy == "s2":
                cfg["batch_epochs"] = 1
            lg = contracts.RunLogger(cfg, seed, root=paths.runs)
            for v in range(1 if strategy == "offline" else N_VERSIONS):
                lg.log_version(v, 100 * v, accepted=True, f1_dev=0.5, train_sec=train_sec)
                lg.save_probs("dev", v, _probs(rng, y_dev, k, 1.0))
                lg.save_probs("test", v, _probs(rng, y_test, k, 1.0))
            (lg.dir / "meta.yaml").write_text(yaml.safe_dump(
                {"machine": {"system": "Linux", "machine": "x86_64", "processor": processor}}))


def test_c1_time_uses_timing_pair_and_keeps_it_out_of_main_table(lab):
    paths, labels = lab
    _add_offline(paths, labels, "virecax")  # run gốc: meta chỉ có `cpu-x` cho offline, S2 không có meta
    _add_timing(paths, labels, "virecax")
    report.generate(paths, n_boot=50)
    facts = _facts(paths)
    assert facts["virecax.c1_time.dev.train_sec_offline"]["mean"] == pytest.approx(8.0)
    assert facts["virecax.c1_time.dev.train_sec_s2_update"]["mean"] == pytest.approx(0.2)
    assert facts["virecax.c1_time.dev.speedup"]["mean"] == pytest.approx(40.0)
    c1 = pd.read_csv(paths.reports / "tables" / "c1_virecax_dev.csv")
    assert c1.loc[0, "time_status"] == "same device"
    assert c1.loc[0, "time_source"] == "timing runs (offline_timing, s2_e1_timing)"
    # F1 của C1 vẫn tính từ run gốc, và run đo thời gian không thành hàng của bảng chính
    assert c1.loc[0, "s2_config"] == "s2_e1" and c1.loc[0, "offline_config"] == "offline"
    main = (paths.reports / "tables" / "main_virecax_dev.md").read_text(encoding="utf-8")
    assert "timing" not in main
    assert not any("_timing" in k for k in facts if k.endswith(".diff_macro_f1"))


def test_c1_time_falls_back_when_timing_pair_is_incomplete(lab):
    paths, labels = lab
    _add_offline(paths, labels, "virecax")
    _add_meta(paths, "virecax")
    _add_timing(paths, labels, "virecax", names=("offline_timing",), sec=(8.0,))  # thiếu s2_e1_timing
    report.generate(paths, n_boot=50)
    facts = _facts(paths)
    assert facts["virecax.c1_time.dev.train_sec_offline"]["mean"] == pytest.approx(5.0)
    c1 = pd.read_csv(paths.reports / "tables" / "c1_virecax_dev.csv")
    assert c1.loc[0, "time_source"].startswith("original runs")


def _write_meta(run_dir, **machine):
    (run_dir / "meta.yaml").write_text(yaml.safe_dump({"machine": {"system": "Linux", "machine": "x86_64", **machine}}))


def test_device_id_prefers_cpu_model_over_generic_processor(tmp_path):
    """Kaggle: processor chỉ là x86_64, nhưng cpu_model (từ #88) cho biết loại CPU nên so được thời gian."""
    from types import SimpleNamespace as NS
    runs = []
    for name, extra in (("a", {"cpu_model": "Intel(R) Xeon(R) CPU @ 2.20GHz", "cpu_count": 4}),
                        ("b", {"cpu_model": "Intel(R) Xeon(R) CPU @ 2.20GHz", "cpu_count": 4}),
                        ("c", {"cpu_model": "Intel(R) Xeon(R) CPU @ 2.20GHz", "cpu_count": 2}),
                        ("d", {"cpu_model": "x86_64"}), ("e", {"cpu_model": None})):
        d = tmp_path / name
        d.mkdir()
        _write_meta(d, processor="x86_64", **extra)
        runs.append(NS(dir=d))
    ids = app_claims._device_ids(runs)
    assert ids[0] == ids[1] == "Linux x86_64 Intel(R) Xeon(R) CPU @ 2.20GHz x4"
    assert app_claims._same_device(ids[:2]) == (True, "")
    assert ids[2] != ids[0] and "different devices" in app_claims._same_device([ids[0], ids[2]])[1]
    assert ids[3] is None and ids[4] is None  # chung chung hoặc thiếu: không so được (luật của #84)
    assert app_claims._same_device([ids[0], ids[3]])[0] is False


def test_timing_runs_do_not_leak_f1_into_facts_tables_or_figures(lab):
    """Run `*_timing` chỉ cấp thời gian cho C1 (#69): không có khóa F1 nào của chúng trong facts, bảng, hình."""
    paths, labels = lab
    _add_offline(paths, labels, "virecax")
    _add_timing(paths, labels, "virecax")
    report.generate(paths, n_boot=50)
    facts = _facts(paths)
    assert not [k for k in facts if "_timing" in k and not k.startswith("virecax.c1_time.")]
    assert facts["virecax.c1_time.dev.train_sec_s2_update"]["mean"] == pytest.approx(0.2)
    assert not list((paths.reports / "tables").glob("*_timing*"))
    assert "timing" not in (paths.reports / "tables" / "virecax_dev.csv").read_text(encoding="utf-8")


def test_registered_pairs_skip_timing_runs_and_keep_baseline_pairs(lab):
    """comparisons.yaml có cặp chứa run `*_timing` (không có F1) và một cặp baseline: report vẫn chạy, giữ cặp baseline."""
    paths, labels = lab
    _add_offline(paths, labels, "virecax")
    _add_timing(paths, labels, "virecax")
    paths.reports.mkdir(exist_ok=True)
    (paths.reports / "comparisons.yaml").write_text(
        yaml.safe_dump({"virecax": [["offline_timing", "offline"], ["s1_e1", "s2_e1"]]}), encoding="utf-8")
    by_name = {"offline_timing": [], "offline": [], "s1_e1": [], "s2_e1": []}
    assert report.comparison_pairs(paths, "virecax", by_name) == [("s1_e1", "s2_e1")]
    report.generate(paths, n_boot=50)
    assert (paths.reports / "facts.yaml").exists()


def test_c1_time_ignores_timing_pair_with_fewer_seeds_than_original_runs(lab):
    """Cặp `_timing` mới chạy dở (1 seed) không được ghi đè cặp gốc đủ 3 seed."""
    import shutil
    paths, labels = lab
    _add_offline(paths, labels, "virecax")
    _add_meta(paths, "virecax")
    _add_timing(paths, labels, "virecax")
    from lab03.eval.report import load_runs
    for r in load_runs(paths):
        if r.name.endswith("_timing") and r.seed != 0:
            shutil.rmtree(r.dir)
    report.generate(paths, n_boot=50)
    c1 = pd.read_csv(paths.reports / "tables" / "c1_virecax_dev.csv")
    assert c1.loc[0, "time_source"].startswith("original runs")


def test_c1_time_ignores_timing_pair_with_wrong_config(lab):
    """Run `s2_e*_timing` khác E* hoặc khác learner không được dùng cho cặp C1."""
    paths, labels = lab
    _add_offline(paths, labels, "virecax")
    _add_meta(paths, "virecax")
    _add_timing(paths, labels, "virecax")
    from lab03.eval.report import load_runs
    for r in load_runs(paths):
        if r.name == "s2_e1_timing":
            cfg = yaml.safe_load((r.dir / "config.yaml").read_text(encoding="utf-8"))
            cfg["batch_epochs"] = 5
            (r.dir / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    report.generate(paths, n_boot=50)
    c1 = pd.read_csv(paths.reports / "tables" / "c1_virecax_dev.csv")
    assert c1.loc[0, "time_source"].startswith("original runs")


def test_c1_s2_accepted_counts_updates_and_last_served_version(lab):
    """Số bản S2 được nhận (bỏ v0) và bản cuối được nhận theo seed, cho §V-C (#23)."""
    paths, labels = lab
    _add_offline(paths, labels, "virecax")
    _add_meta(paths, "virecax")
    # fixture: accepted ở v chẵn, nên trong v1..v5 có v2, v4 được nhận; đổi seed 1 để chỉ v1 được nhận
    for d in paths.runs.iterdir():
        cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
        if cfg["dataset"] == "virecax" and cfg["strategy"] == "s2" and d.name.split("-")[2] == "s1":
            v = pd.read_csv(d / "versions.csv")
            v["accepted"] = (v["version"] <= 1).astype(int)
            v.to_csv(d / "versions.csv", index=False)
    report.generate(paths, n_boot=50)
    facts = _facts(paths)
    acc = facts["virecax.c1_s2_accepted.dev.n_accepted"]
    assert acc["per_seed"] == [2, 1, 2] and acc["seeds"] == [0, 1, 2]
    assert acc["n_updates"] == [N_VERSIONS - 1] * 3
    assert acc["mean"] == pytest.approx(5 / 3, abs=1e-4) and acc["std"] == pytest.approx(np.std([2, 1, 2]), abs=1e-4)
    assert facts["virecax.c1_s2_accepted.dev.last_version"]["per_seed"] == [4, 1, 4]
    assert len(acc["runs"]) == 3 and all("-s2-" in r for r in acc["runs"])
    c1 = pd.read_csv(paths.reports / "tables" / "c1_virecax_dev.csv", dtype=str)
    assert c1.loc[0, "s2_accepted_per_seed"] == "2/1/2" and c1.loc[0, "s2_last_accepted_per_seed"] == "4/1/4"
    md = (paths.reports / "tables" / "c1_virecax_dev.md").read_text(encoding="utf-8")
    assert "S2 accepted updates" in md and "1.67 ± 0.47 of 5" in md and "last v4/v1/v4" in md
