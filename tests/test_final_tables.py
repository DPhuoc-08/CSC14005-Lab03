"""Test bảng và hình cuối (#16): bố cục bảng chính, offline20, repro; không có ablation hay final_choice (Option 1). Dùng fixture `lab` của test_eval."""
import numpy as np
import pandas as pd
import pytest
import yaml

from lab03 import contracts
from lab03.eval import final_tables, report
from test_eval import N_DEV, N_TEST, N_VERSIONS, _guard_test_labels, _probs, add_offline, lab  # noqa: F401  (fixture)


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


def test_unlock_works_with_baselines_only_and_has_no_replay_ema_rows(lab):
    """Option 1: không có replay/EMA, không cần final_choice.yaml; mở khóa chạy với chỉ S1, S2 (và offline)."""
    paths, labels = lab
    add_offline(paths, labels, "virecax")
    report.generate(paths, n_boot=50)
    report.generate(paths, unlock_dataset="virecax", n_boot=50)
    main = pd.read_csv(paths.reports / "tables" / "main_virecax_test.csv")
    assert list(main["row"]) == ["Offline 20% (v0)", "Offline 100%", "S1, E=1", "S2, E=1"]
    assert not list((paths.reports / "tables").glob("ablation_*"))
    diag = pd.read_csv(paths.reports / "tables" / "diag_virecax_test.csv")
    assert "ece_mean" not in diag.columns and "oracle_gap_mean" in diag.columns
    assert (paths.reports / report.UNLOCK_LOG).read_text(encoding="utf-8").count("dataset=virecax") == 1
    # mở lại không có --reason vẫn bị từ chối
    with pytest.raises(SystemExit, match="already unlocked"):
        report.generate(paths, unlock_dataset="virecax", n_boot=50)


def test_repro_table(lab):
    paths, labels = lab
    add_offline(paths, labels, "virecax")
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
    add_offline(paths, labels, "virecax")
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
    expected = ["s1_e1", "s2_e1"]  # replay/EMA (dù thật) không còn trong bảng Option 1
    for split in ("dev", "test"):
        main = pd.read_csv(tables / f"main_virecax_{split}.csv")
        assert main["config"].tolist() == ["offline20", "offline", *expected]
        assert pd.isna(main.loc[0, "oscillation_mean"])
        assert figure_names["virecax", split] == expected
    assert not list(tables.glob("ablation_*"))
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
    paths, labels = lab
    add_offline(paths, labels, "emscad")
    missing = next(paths.runs.glob('virecax-*/probs/dev_v2.npy'))
    missing.unlink()

    with pytest.raises(FileNotFoundError, match='dev_v2.npy'):
        report.generate(paths, unlock_dataset='emscad', n_boot=5)

    assert not list(paths.reports.rglob('*emscad_test*'))
    assert not (paths.reports / report.UNLOCK_LOG).exists()
    assert not (paths.reports / 'facts.yaml').exists()


def test_unlock_log_failure_keeps_test_outputs_private(lab, monkeypatch):
    paths, labels = lab
    add_offline(paths, labels, "emscad")

    def fail_log(*args):
        raise OSError('cannot write unlock log')

    monkeypatch.setattr(report, 'append_unlock_log', fail_log)
    with pytest.raises(OSError, match='cannot write unlock log'):
        report.generate(paths, unlock_dataset='emscad', n_boot=5)

    assert not list(paths.reports.rglob('*emscad_test*'))
    assert not (paths.reports / 'facts.yaml').exists()


def test_layout_labels_visobert_lstm_rows_and_keeps_distilbert_rows():
    from types import SimpleNamespace
    def runs(learner, strategy, e):
        return [SimpleNamespace(cfg={"learner": learner, "strategy": strategy, "batch_epochs": e})]
    by_name = {"s1_e1": runs("distilbert-cnn", "s1", 1), "visobert_s1_e1": runs("visobert-lstm", "s1", 1),
               "visobert_s2_e5": runs("visobert-lstm", "s2", 5)}
    assert final_tables.layout(by_name) == [("S1, E=1", "s1_e1"), ("S1, E=1 (ViSoBERT-LSTM)", "visobert_s1_e1"),
                                            ("S2, E=5 (ViSoBERT-LSTM)", "visobert_s2_e5")]


def _add_visobert(paths, labels, ds="virecax"):
    for strategy, e in (("s1", 1), ("s2", 1), ("s2", 5), ("s3", 1)):
        _add_runs(paths, labels, ds, strategy, {"learner": "visobert-lstm", "name": f"visobert_{strategy}_e{e}",
                                                "batch_epochs": e})


def test_visobert_rows_get_their_own_figure_and_leave_distilbert_selection_alone(lab):
    """#30: 12 đường không chồng lên một hình; E* và hàng offline 20% chỉ lấy từ DistilBERT-CNN."""
    paths, labels = lab
    report.generate(paths, n_boot=50)
    e_before = yaml.safe_load((paths.reports / "facts.yaml").read_text(encoding="utf-8"))["_meta"]["e_star"]
    _add_visobert(paths, labels)
    runs = report.load_runs(paths)
    by_name = {}
    for r in runs:
        by_name.setdefault(r.name, []).append(r)
    report.generate(paths, n_boot=50)
    figs = paths.reports / "figures"
    assert (figs / "main_virecax_dev_f1_seed0.png").exists()
    assert (figs / "main_virecax_dev_f1_seed0_visobert.png").exists()
    assert not (figs / "main_emscad_dev_f1_seed0_visobert.png").exists()
    # offline20 vẫn là v0 của S1 DistilBERT-CNN, E* không đổi khi thêm run ViSoBERT-LSTM
    off20 = report.offline20_group(by_name)
    assert {r.id for r in off20} == {r.id for r in by_name["s1_e1"]}
    facts = yaml.safe_load((paths.reports / "facts.yaml").read_text(encoding="utf-8"))
    assert facts["virecax.offline20.dev.macro_f1"]["runs"] == facts["virecax.s1_e1.dev.macro_f1"]["runs"]
    assert facts["_meta"]["e_star"] == e_before


def test_optional_visobert_repro_rows_are_dropped_until_runs_exist(lab):
    paths, labels = lab
    add_offline(paths, labels, "virecax")
    spec = [{"row": "S1, E=1", "config": "s1_e1", "version": 53, "paper": {"macro_f1": 0.5}},
            {"row": "S1, E=1 (ViSoBERT-LSTM)", "config": "visobert_s1_e1", "version": None, "optional": True,
             "paper": {"macro_f1": 0.5099}}]
    paths.reports.mkdir(exist_ok=True)
    (paths.reports / "paper_table16.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")
    report.generate(paths, unlock_dataset="virecax", n_boot=50)
    df = pd.read_csv(paths.reports / "tables" / "repro_virecax_test.csv")
    assert df["config"].tolist() == ["s1_e1"]
