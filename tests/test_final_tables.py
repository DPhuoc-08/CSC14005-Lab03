"""Test bảng và hình cuối (#16): bố cục bảng chính, offline20, ablation, final_choice, repro. Dùng fixture `lab` của test_eval."""
import numpy as np
import pandas as pd
import pytest
import yaml

from lab03 import contracts
from lab03.eval import final_tables, report
from test_eval import N_DEV, N_TEST, N_VERSIONS, _guard_test_labels, _probs, lab  # noqa: F401  (fixture)


def _add_runs(paths, labels, ds, strategy, extra, seeds=(0, 1, 2)):
    y_dev, y_test, k = labels[ds]
    rng = np.random.default_rng(5)
    sha = report._sha256(paths.manifests / f"{ds}.json")
    for seed in seeds:
        cfg = {"dataset": ds, "strategy": strategy, "batch_epochs": 1, "learner": "distilbert-cnn",
               "manifest_sha256": sha, **extra}
        lg = contracts.RunLogger(cfg, seed, root=paths.runs)
        for v in range(N_VERSIONS):
            lg.log_version(v, 100 * v, accepted=True, f1_dev=0.5, train_sec=0.2 * (v + 1))
            lg.save_probs("dev", v, _probs(rng, y_dev, k, 1.0))
            lg.save_probs("test", v, _probs(rng, y_test, k, 1.0))


def _md(paths, name):
    return (paths.reports / "tables" / name).read_text(encoding="utf-8")


def test_main_table_rows_columns_and_offline20(lab):
    paths, labels = lab
    report.generate(paths, n_boot=50)
    for ds in ("emscad", "virecax"):
        df = pd.read_csv(paths.reports / "tables" / f"main_{ds}_dev.csv")
        assert list(df["row"]) == ["Offline 20% (v0)", "S1, E=1", "S2, E=1"]
        assert ("f1_fake_mean" in df.columns) == (ds == "emscad") and ("pr_auc_mean" in df.columns) == (ds == "emscad")
        assert (paths.reports / "figures" / f"main_{ds}_dev_f1_seed0.png").exists()
        assert (paths.reports / "tables" / f"diag_{ds}_dev.csv").exists()
    facts = yaml.safe_load((paths.reports / "facts.yaml").read_text(encoding="utf-8"))
    assert facts["emscad.offline20.dev.macro_f1"]["n_seeds"] == 3
    # offline20 là đúng v0 của S1: không có cập nhật nên không có s/update; S1 thì có (train_sec = 0.1)
    assert "emscad.offline20.dev.sec_per_update" not in facts
    assert facts["emscad.s1_e1.dev.sec_per_update"]["mean"] == pytest.approx(0.1)
    df = pd.read_csv(paths.reports / "tables" / "main_emscad_dev.csv")
    assert pd.isna(df.loc[0, "sec_per_update_mean"])
    assert "–" in _md(paths, "main_emscad_dev.md").splitlines()[2]


def test_offline20_matches_v0_of_s1(lab):
    paths, labels = lab
    report.generate(paths, n_boot=50)
    facts = yaml.safe_load((paths.reports / "facts.yaml").read_text(encoding="utf-8"))
    from sklearn.metrics import f1_score
    y = labels["virecax"][0]
    runs = [r for r in report.load_runs(paths) if r.dataset == "virecax" and r.name == "s1_e1"]
    expect = np.mean([f1_score(y, np.load(r.dir / "probs" / "dev_v0.npy").argmax(1), average="macro") for r in runs])
    assert facts["virecax.offline20.dev.macro_f1"]["mean"] == pytest.approx(expect, abs=1e-4)


def test_ablation_and_ambiguous_choice(lab):
    paths, labels = lab
    for size in (256, 512):
        _add_runs(paths, labels, "virecax", "replay", {"replay_size": size, "variant": f"c{size}"})
    report.generate(paths, n_boot=50)  # dev: chỉ cảnh báo
    abl = pd.read_csv(paths.reports / "tables" / "ablation_virecax_dev.csv")
    assert sorted(abl["buffer size C"]) == [256, 512]
    main = pd.read_csv(paths.reports / "tables" / "main_virecax_dev.csv")
    assert sum(r.startswith("Replay") for r in main["row"]) == 2
    # mở khóa test mà chưa chọn C*: lỗi, và không ghi log mở khóa
    with pytest.raises(SystemExit, match="final_choice"):
        report.generate(paths, unlock_dataset="virecax", n_boot=50)
    assert not (paths.reports / report.UNLOCK_LOG).exists()
    (paths.reports / "final_choice.yaml").write_text(
        yaml.safe_dump({"virecax": {"replay": ["replay_e1_c512"]}}), encoding="utf-8")
    report.generate(paths, unlock_dataset="virecax", n_boot=50)
    main = pd.read_csv(paths.reports / "tables" / "main_virecax_test.csv")
    assert [r for r in main["row"] if r.startswith("Replay")] == ["Replay, E=1 (replay_e1_c512)"]
    assert not (paths.reports / "tables" / "ablation_virecax_test.csv").exists()


def test_repro_table(lab):
    paths, labels = lab
    paths.reports.mkdir(exist_ok=True)
    spec = [{"row": "S1, E=1", "config": "s1_e1", "version": 53,
             "paper": {"macro_f1": 0.5, "accuracy": 0.6, "macro_precision": None, "macro_recall": 0.4}}]
    (paths.reports / "paper_table16.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")
    report.generate(paths, n_boot=50)
    assert not (paths.reports / "tables" / "repro_virecax_test.csv").exists()  # chưa mở khóa test
    report.generate(paths, unlock_dataset="virecax", n_boot=50)
    df = pd.read_csv(paths.reports / "tables" / "repro_virecax_test.csv")
    facts = yaml.safe_load((paths.reports / "facts.yaml").read_text(encoding="utf-8"))
    ours = facts["virecax.s1_e1.test.macro_f1"]["mean"]
    assert df.loc[0, "paper_version"] == 53
    assert df.loc[0, "macro_f1_diff"] == pytest.approx(ours - 0.5, abs=1e-4)
    assert pd.isna(df.loc[0, "macro_precision_diff"])
    assert not (paths.reports / "tables" / "repro_emscad_test.csv").exists()



def test_final_outputs_exclude_dummy_runs(lab, monkeypatch):
    paths, labels = lab
    for strategy, extra in (
        ("s1", {"name": "a_smoke"}),
        ("offline", {}),
        ("replay", {"replay_size": 256, "variant": "c256"}),
        ("ema", {"ema_decay": 0.9, "variant": "a09"}),
    ):
        _add_runs(paths, labels, "virecax", strategy, {"learner": "dummy", **extra})
    _add_runs(paths, labels, "virecax", "replay", {"replay_size": 512, "variant": "c512"})
    _add_runs(paths, labels, "virecax", "ema", {"ema_decay": 0.7, "variant": "a07"})

    figure_names = {}

    def capture_names(out, dataset, split, plots, names, labels):
        figure_names[dataset, split] = names

    monkeypatch.setattr(final_tables, "write_f1_figure", capture_names)
    facts = report.generate(paths, unlock_dataset="virecax", n_boot=5)
    tables = paths.reports / "tables"
    expected = ["s1_e1", "s2_e1", "replay_e1_c512", "ema_e1_a07"]
    for split in ("dev", "test"):
        main = pd.read_csv(tables / f"main_virecax_{split}.csv")
        assert main["config"].tolist() == ["offline20", *expected]
        assert pd.isna(main.loc[0, "oscillation_mean"])
        assert figure_names["virecax", split] == expected
    ablation = pd.read_csv(tables / "ablation_virecax_dev.csv")
    assert set(ablation["config"]) == {"replay_e1_c512", "ema_e1_a07"}
    assert facts["virecax.offline20.dev.macro_f1"]["runs"] == facts["virecax.s1_e1.dev.macro_f1"]["runs"]


@pytest.mark.parametrize(("config", "score", "error"), [
    ("s3_e5", 0.5, "no experimental runs"),
    ("s1_e1", 44.67, "between 0 and 1"),
])
def test_invalid_repro_spec_leaves_test_locked(lab, monkeypatch, config, score, error):
    paths, _ = lab
    paths.reports.mkdir(exist_ok=True)
    spec = [{"row": "S1, E=1", "config": config, "paper": {"macro_f1": score}}]
    (paths.reports / "paper_table16.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")
    _guard_test_labels(monkeypatch)

    with pytest.raises(SystemExit, match=error):
        report.generate(paths, unlock_dataset="virecax", n_boot=5)
    assert not (paths.reports / report.UNLOCK_LOG).exists()


def test_later_dataset_failure_keeps_test_outputs_private(lab):
    paths, _ = lab
    missing = next(paths.runs.glob('virecax-*/probs/dev_v2.npy'))
    missing.unlink()

    with pytest.raises(FileNotFoundError, match='dev_v2.npy'):
        report.generate(paths, unlock_dataset='emscad', n_boot=5)

    assert not list(paths.reports.rglob('*emscad_test*'))
    assert not (paths.reports / report.UNLOCK_LOG).exists()
    assert not (paths.reports / 'facts.yaml').exists()


def test_unlock_log_failure_keeps_test_outputs_private(lab, monkeypatch):
    paths, _ = lab

    def fail_log(*args):
        raise OSError('cannot write unlock log')

    monkeypatch.setattr(report, 'append_unlock_log', fail_log)
    with pytest.raises(OSError, match='cannot write unlock log'):
        report.generate(paths, unlock_dataset='emscad', n_boot=5)

    assert not list(paths.reports.rglob('*emscad_test*'))
    assert not (paths.reports / 'facts.yaml').exists()
