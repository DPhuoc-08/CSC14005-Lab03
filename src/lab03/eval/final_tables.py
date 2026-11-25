"""Bảng và hình cuối của báo cáo §V-C (issue #16, L-X3 · Hiệp). Được `report.generate` gọi cho từng dataset và split.

Đầu ra trong reports/tables/ và reports/figures/:
- main_<ds>_<split>.{csv,md}     bảng chính theo bố cục của đề (xem LAYOUT)
- ablation_<ds>_dev.{csv,md}     replay theo cỡ buffer, EMA theo alpha (chỉ dev)
- diag_<ds>_<split>.{csv,md}     khoảng chênh oracle (#12) và ECE (#15)
- repro_<ds>_test.{csv,md}       Bảng 16 của paper đặt cạnh số của nhóm (#18), nếu có reports/paper_table16.yaml
- main_<ds>_<split>_f1_seed0.png đường F1 theo phiên bản của mô hình phục vụ và bản ứng viên, seed 0

Bảng hiệu số (paired bootstrap) do report.write_tables ghi từ reports/comparisons.yaml.

reports/final_choice.yaml (tùy chọn): chọn C* và alpha* sau ablation trên dev, theo dataset:
    virecax: {replay: [replay_e1_c512, replay_e5_c512], ema: [ema_e1_a07, ema_e5_a07]}
Không có file này mà một (replay|ema, batch_epochs) có nhiều cấu hình thì: split dev chỉ cảnh báo và hiện hết,
split test (lúc mở khóa) báo lỗi.

reports/paper_table16.yaml (tùy chọn), cho virecax:
    - {row: "S1, E=1", config: s1_e1, version: 53, paper: {macro_f1: 0.8, accuracy: 0.81, macro_precision: 0.8, macro_recall: 0.8}}
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OFFLINE20 = "offline20"  # v0 của lần chạy tham chiếu: huấn luyện trên 20% đầu, chưa nhận lô nào
MAIN_METRICS = ("macro_f1", "accuracy", "macro_precision", "macro_recall", "oscillation", "mean_f1",
                "sec_per_update")
REPRO_METRICS = ("macro_f1", "accuracy", "macro_precision", "macro_recall")
BINARY_METRICS = ("f1_fake", "pr_auc")
HEADER = {"macro_f1": "Macro F1", "accuracy": "Acc", "macro_precision": "P", "macro_recall": "R",
          "oscillation": "Oscillation", "mean_f1": "Mean F1 over time", "sec_per_update": "s/update",
          "f1_fake": "F1 FAKE", "pr_auc": "PR-AUC", "oracle_gap": "Oracle gap", "ece": "ECE"}


def _strategy_of(runs) -> str:
    return str(runs[0].cfg["strategy"])


def _epochs_of(runs):
    return runs[0].cfg.get("batch_epochs")


def experiment_groups(by_name: dict) -> dict:
    return {name: runs for name, runs in by_name.items() if runs[0].cfg.get("learner") != "dummy"}


def layout(by_name: dict, choice: dict | None, strict: bool = False) -> list[tuple[str, str]]:
    """Danh sách (nhãn hàng, tên cấu hình) theo thứ tự của bảng chính; hàng thiếu thì bỏ qua."""
    by_name = experiment_groups(by_name)
    rows: list[tuple[str, str]] = []
    if OFFLINE20 in by_name:
        rows.append(("Offline 20% (v0)", OFFLINE20))
    rows += [("Offline 100%", n) for n, r in sorted(by_name.items()) if n != OFFLINE20 and _strategy_of(r) == "offline"]
    for strat in ("s1", "s2", "s3"):
        for epochs in (1, 5):
            rows += [(f"{strat.upper()}, E={epochs}", n) for n, r in sorted(by_name.items())
                     if _strategy_of(r) == strat and _epochs_of(r) == epochs]
    for strat, label in (("replay", "Replay"), ("ema", "EMA")):
        for epochs in (1, 5):
            cands = [n for n, r in sorted(by_name.items()) if _strategy_of(r) == strat and _epochs_of(r) == epochs]
            if choice is not None:
                cands = [n for n in cands if n in set(choice.get(strat, []))]
            elif len(cands) > 1:
                msg = (f"{label} E={epochs} has several configurations {cands}; "
                       f"list the chosen ones in reports/final_choice.yaml")
                if strict:
                    raise SystemExit(msg)
                print(f"warning: {msg}; showing all", file=sys.stderr)
            rows += [(f"{label}, E={epochs} ({n})", n) for n in cands]
    return rows


def _fmt(entry: dict | None) -> str:
    return "–" if entry is None else f"{entry['mean']:.4f} ± {entry['std']:.4f}"


def _write(out: Path, stem: str, df: pd.DataFrame, md_header: list[str], md_rows: list[list[str]]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{stem}.csv", index=False)
    lines = ["| " + " | ".join(md_header) + " |", "|" + "---|" * len(md_header)]
    lines += ["| " + " | ".join(r) + " |" for r in md_rows]
    (out / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_main_table(out: Path, dataset: str, split: str, table: dict, by_name: dict, choice: dict | None) -> list[str]:
    rows = layout(by_name, choice, strict=split == "test")
    cols = list(MAIN_METRICS) + (list(BINARY_METRICS) if dataset == "emscad" else [])
    records, md = [], []
    for label, name in rows:
        agg = table[name]
        if _strategy_of(by_name[name]) == "offline":
            agg = {k: v for k, v in agg.items() if k != "oscillation"}
        rec = {"row": label, "config": name, "n_seeds": agg["macro_f1"]["n_seeds"]}
        for c in cols:
            rec[f"{c}_mean"] = agg[c]["mean"] if c in agg else None
            rec[f"{c}_std"] = agg[c]["std"] if c in agg else None
        records.append(rec)
        md.append([label, str(rec["n_seeds"])] + [_fmt(agg.get(c)) for c in cols])
    _write(out, f"main_{dataset}_{split}", pd.DataFrame(records), ["Row", "n_seeds"] + [HEADER[c] for c in cols], md)
    return [name for _, name in rows]


def write_ablation(out: Path, dataset: str, table: dict, by_name: dict) -> None:
    records, md = [], []
    for strat, param, label in (("replay", "replay_size", "buffer size C"), ("ema", "ema_decay", "alpha")):
        for name, runs in sorted(experiment_groups(by_name).items()):
            if _strategy_of(runs) != strat:
                continue
            agg = table[name]
            rec = {"strategy": strat, "config": name, "E": _epochs_of(runs), label: runs[0].cfg.get(param)}
            for c in ("macro_f1", "mean_f1", "oscillation"):
                rec[f"{c}_mean"], rec[f"{c}_std"] = agg[c]["mean"], agg[c]["std"]
            records.append(rec)
            md.append([strat, name, str(rec["E"]), f"{label}={rec[label]}"]
                      + [_fmt(agg[c]) for c in ("macro_f1", "mean_f1", "oscillation")])
    if records:
        _write(out, f"ablation_{dataset}_dev", pd.DataFrame(records),
               ["Strategy", "Config", "E", "Parameter", "Macro F1", "Mean F1 over time", "Oscillation"], md)


def write_diag(out: Path, dataset: str, split: str, table: dict, names: list[str]) -> None:
    records = [{"config": n, **{f"{c}_{s}": table[n][c][s] for c in ("oracle_gap", "ece") for s in ("mean", "std")}}
               for n in names]
    md = [[n, _fmt(table[n]["oracle_gap"]), _fmt(table[n]["ece"])] for n in names]
    _write(out, f"diag_{dataset}_{split}", pd.DataFrame(records), ["Config", "Oracle gap", "ECE"], md)


def load_repro_spec(reports: Path, dataset: str, split: str, by_name: dict) -> list | None:
    spec_file = reports / "paper_table16.yaml"
    if dataset != "virecax" or split != "test" or not spec_file.exists():
        return None
    spec = yaml.safe_load(spec_file.read_text(encoding="utf-8"))
    if not isinstance(spec, list):
        raise SystemExit("paper_table16.yaml: expected a list of rows")
    real_runs = experiment_groups(by_name)
    for i, item in enumerate(spec, start=1):
        if (not isinstance(item, dict) or not isinstance(item.get("row"), str)
                or not isinstance(item.get("config"), str) or not isinstance(item.get("paper"), dict)):
            raise SystemExit(f"paper_table16.yaml: invalid row {i}; expected row, config and paper")
        name = item["config"]
        if name not in real_runs:
            raise SystemExit(f"paper_table16.yaml: config {name!r} has no experimental runs")
        version = item.get("version")
        if version is not None and (type(version) is not int or version < 1):
            raise SystemExit(f"paper_table16.yaml: version in row {i} must be a positive integer")
        for key, value in item["paper"].items():
            if key not in REPRO_METRICS:
                raise SystemExit(f"paper_table16.yaml: unknown metric {key!r} in row {i}")
            if value is not None and (type(value) not in (int, float) or not 0 <= value <= 1):
                raise SystemExit(f"paper_table16.yaml: {key} in row {i} must be between 0 and 1")
    return spec


def write_repro(out: Path, dataset: str, split: str, table: dict, spec: list | None) -> None:
    if spec is None:
        return
    records, md = [], []
    for item in spec:
        agg = table[item["config"]]
        version = item.get("version")
        rec = {"row": item["row"], "config": item["config"], "paper_version": version}
        cells = []
        for k in REPRO_METRICS:
            ours, paper = agg[k]["mean"], item["paper"].get(k)
            rec[f"{k}_ours"], rec[f"{k}_paper"] = ours, paper
            rec[f"{k}_diff"] = None if paper is None else round(ours - paper, 4)
            cells.append(f"{_fmt(agg[k])} / {'–' if paper is None else f'{paper:.4f}'}")
        records.append(rec)
        md.append([item["row"], "–" if version is None else str(version)] + cells)
    table = pd.DataFrame(records)
    if records:
        table["paper_version"] = table["paper_version"].astype("Int64")
    _write(out, f"repro_{dataset}_{split}", table,
           ["Row", "Paper version"] + [f"{HEADER[k]} (ours / paper)" for k in REPRO_METRICS], md)


def write_f1_figure(out: Path, dataset: str, split: str, plots: dict, names: list[str], labels: dict) -> None:
    """Seed 0 của từng cấu hình trong bảng chính (trừ offline): bản ứng viên bên trái, mô hình phục vụ bên phải."""
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for name in names:
        series = next((s for s in plots[name] if s.get("seed") == 0), None)
        if series is None or len(series["versions"]) < 2:
            continue
        style = "--" if "_e5" in name else "-"
        for ax, key in zip(axes, ("f1_cand", "f1_serving")):
            ax.plot(series["versions"], series[key], style, label=labels[name], linewidth=1.3)
    for ax, title in zip(axes, ("Candidate version k", "Serving model at k")):
        ax.set_title(f"{dataset} {split}, seed 0: {title}")
        ax.set_xlabel("version")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("macro F1")
    if axes[1].lines:
        axes[1].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(out / f"main_{dataset}_{split}_f1_seed0.png", dpi=150)
    plt.close(fig)


def load_choice(reports: Path, dataset: str) -> dict | None:
    choice_file = reports / "final_choice.yaml"
    if not choice_file.exists():
        return None
    return (yaml.safe_load(choice_file.read_text(encoding="utf-8")) or {}).get(dataset)


def validate(reports: Path, dataset: str, split: str, by_name: dict) -> list | None:
    """Báo lỗi sớm (trước khi ghi log mở khóa) nếu bảng chính của split này không dựng được."""
    layout(by_name, load_choice(reports, dataset), strict=split == "test")
    return load_repro_spec(reports, dataset, split, by_name)


def write_all(reports: Path, dataset: str, split: str, table: dict, plots: dict, by_name: dict, repro_spec: list | None) -> None:
    choice = load_choice(reports, dataset)
    tables, figures = reports / "tables", reports / "figures"
    names = write_main_table(tables, dataset, split, table, by_name, choice)
    write_diag(tables, dataset, split, table, names)
    if split == "dev":
        write_ablation(tables, dataset, table, by_name)
    write_repro(tables, dataset, split, table, repro_spec)
    labels = {n: lab for lab, n in layout(by_name, choice)}
    write_f1_figure(figures, dataset, split, plots, [n for n in names if _strategy_of(by_name[n]) != "offline"], labels)
