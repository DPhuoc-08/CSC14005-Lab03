"""Test bảng C1, C2 của app (#16 bước 8–9, #69). Dùng fixture `lab` của test_eval; thêm run offline 100%."""
import numpy as np
import pandas as pd
import pytest
import yaml

from lab03 import contracts
from lab03.eval import app_claims, report
from test_eval import N_VERSIONS, _guard_test_labels, _probs, lab  # noqa: F401  (fixture)


def _add_offline(paths, labels, ds, seeds=(0, 1, 2), train_sec=5.0):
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


def _facts(paths):
    return yaml.safe_load((paths.reports / "facts.yaml").read_text(encoding="utf-8"))


def test_dev_c1_c2_tables_and_facts(lab):
    paths, labels = lab
    _add_offline(paths, labels, "virecax")
    report.generate(paths, n_boot=50)
    facts = _facts(paths)
    assert facts["_meta"]["e_star"]["virecax"] == 1
    assert facts["virecax.c1_time.dev.train_sec_offline"]["mean"] == pytest.approx(5.0)
    assert facts["virecax.c1_time.dev.train_sec_s2_update"]["mean"] == pytest.approx(0.1)
    assert facts["virecax.c1_time.dev.speedup"]["mean"] == pytest.approx(50.0)
    d = facts["virecax.c1_s2_vs_offline.dev.diff_macro_f1"]
    assert d["ci_low"] <= d["mean"] <= d["ci_high"] and d["B"] == 50
    for k in (10, 20, 30):
        diff = facts[f"virecax.c2_top{k}.dev.diff_recall"]
        assert diff["ci_low"] <= diff["mean"] <= diff["ci_high"]
        assert 0 <= facts[f"virecax.c2_top{k}.dev.recall_risk"]["mean"] <= 1
    c1 = pd.read_csv(paths.reports / "tables" / "c1_virecax_dev.csv")
    assert "Linux x86_64 cpu-x" in c1.loc[0, "device"] and c1.loc[0, "E_star"] == 1
    c2 = pd.read_csv(paths.reports / "tables" / "c2_virecax_dev.csv")
    assert list(c2["k_percent"]) == [10, 20, 30]
    assert (paths.reports / "figures" / "c2_virecax_dev.png").exists()
    # emscad không có run offline: không có C1, C2 cho dataset đó, và không lỗi
    assert not any(k.startswith("emscad.c1_") or k.startswith("emscad.c2_") for k in facts)
    assert not (paths.reports / "tables" / "c1_emscad_dev.csv").exists()


def test_test_claims_only_after_unlock_and_use_dev_e_star(lab, monkeypatch):
    paths, labels = lab
    _add_offline(paths, labels, "virecax")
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
    mk = lambda strat, e: [NS(cfg={"strategy": strat, "batch_epochs": e})]  # noqa: E731
    by_name = {"s1_e1": mk("s1", 1), "s1_e5": mk("s1", 5), "s2_e1": mk("s2", 1), "s2_e5": mk("s2", 5)}
    table = {n: {"macro_f1": {"mean": 0.5}} for n in by_name}
    assert app_claims.choose_e_star(table, by_name) == 5
    table["s1_e1"]["macro_f1"]["mean"] = 0.6
    assert app_claims.choose_e_star(table, by_name) == 1
    assert app_claims.choose_e_star({}, {}) is None
