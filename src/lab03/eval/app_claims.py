"""Bảng và hình C1, C2 cho báo cáo §V-C (issue #16 bước 8–9 và #69, L-X3/L-O5 · Hiệp). `report.generate` gọi cho từng dataset, split.

Cách đo đã đăng ký trước trong reports/registry.csv (dòng C1, C2):
- C1: `train_sec` trung bình mỗi lần cập nhật của S2 (E*) so với `train_sec` của offline 100%, cùng thiết bị;
  thời gian đọc từ cặp cấu hình `offline_timing` và `s2_e<E*>_timing` (chạy lại trong cùng một phiên, #69) nếu có đủ cả hai
  với cùng tập seed, không thì từ run gốc của #17-#19 (thường `not comparable` vì thiếu tên CPU);
  hiệu Macro F1 (S2 E* trừ offline 100%, mô hình phục vụ sau lô cuối) với KTC paired bootstrap.
- C2: recall bất thường ở top 10/20/30% theo rủi ro so với đối chứng mô phỏng thứ tự đến (thứ tự dòng của file split, không phải thứ tự đến thật).
E* chọn từ DEV (trung bình F1 mô hình phục vụ sau lô cuối qua S1, S2, S3 và các seed; hòa thì E=5), kể cả khi báo cáo test.

Đầu ra: reports/tables/c1_<ds>_<split>.{csv,md}, c2_<ds>_<split>.{csv,md}, reports/figures/c2_<ds>_<split>.png.
Khóa facts: `<ds>.c1_time.<split>.{train_sec_offline,train_sec_s2_update,speedup}`,
`<ds>.c1_s2_vs_offline.<split>.diff_macro_f1`, `<ds>.c1_s2_accepted.<split>.{n_accepted,last_version}`,
`<ds>.c2_top<k>.<split>.{recall_risk,recall_arrival,diff_recall}`.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

from lab03.eval import final_tables, metrics, triage

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KS = triage.DEFAULT_KS


def _registered_groups(by_name: dict) -> dict:
    """Return the unmodified DistilBERT-CNN baselines registered for C1 and C2."""
    groups = {}
    for name, runs in by_name.items():
        cfg = runs[0].cfg
        if cfg.get("learner") != "distilbert-cnn" or cfg.get("variant"):
            continue
        strategy = cfg.get("strategy")
        epochs = cfg.get("batch_epochs")
        if strategy == "offline" and epochs is None and name == "offline":
            groups[name] = runs
        if strategy in ("s1", "s2", "s3") and epochs in (1, 5) and name == f"{strategy}_e{epochs}":
            groups[name] = runs
    return groups


def choose_e_star(table_dev: dict, by_name: dict) -> int | None:
    """E* ∈ {1, 5}: E có trung bình F1 dev (mô hình phục vụ sau lô cuối) qua S1, S2, S3 cao hơn; hòa thì E=5."""
    registered = _registered_groups(by_name)
    means = {}
    for epochs in (1, 5):
        vals = [table_dev[name]["macro_f1"]["mean"] for name, runs in registered.items()
                if runs[0].cfg.get("batch_epochs") == epochs]
        if vals:
            means[epochs] = float(np.mean(vals))
    if not means:
        return None
    return max(means, key=lambda e: (round(means[e], 6), e))


def _find(by_name: dict, strategy: str, epochs: int | None = None) -> str | None:
    name = strategy if epochs is None else f"{strategy}_e{epochs}"
    return name if name in _registered_groups(by_name) else None


GENERIC_CPU = {"", "unknown", "generic", "x86_64", "amd64", "x64", "i386", "i686", "arm", "arm64", "aarch64"}


def _device_ids(runs) -> list[str | None]:
    """Mỗi run một mô tả thiết bị từ meta.yaml nếu có thông tin bộ xử lý cụ thể.

    Ưu tiên `machine.cpu_model` (tên CPU thật kèm số core) khi có; không thì dùng `processor` như #84.
    Giá trị chung chung (`x86_64`, `arm`, rỗng) không tính là thiết bị cụ thể.
    """
    out = []
    for r in runs:
        meta = r.dir / "meta.yaml"
        m = (yaml.safe_load(meta.read_text(encoding="utf-8")) or {}).get("machine", {}) if meta.exists() else {}
        system = str(m.get("system") or "").strip()
        machine = str(m.get("machine") or "").strip()
        processor = str(m.get("processor") or "").strip()
        cpu_model = str(m.get("cpu_model") or "").strip()  # run.py (#88): tên CPU thật, có cả trên Kaggle
        if cpu_model.casefold() not in GENERIC_CPU and cpu_model.casefold() != machine.casefold():
            cores = m.get("cpu_count")
            out.append(" ".join(part for part in (system, machine, cpu_model, f"x{cores}" if cores else "") if part))
            continue
        if processor.casefold() in GENERIC_CPU | {machine.casefold()}:
            out.append(None)
            continue
        out.append(" ".join(part for part in (system, machine, processor) if part))
    return out


def _same_device(ids: list[str | None]) -> tuple[bool, str]:
    """(True, "") nếu mọi run ghi cùng một thiết bị; ngược lại (False, lý do)."""
    if not ids or any(i is None for i in ids):
        return False, "specific device metadata missing for at least one run"
    if len(set(ids)) != 1:
        return False, "runs were measured on different devices"
    return True, ""


def timing_groups(by_name: dict, e_star: int, off: str, s2: str) -> tuple[str, str, str]:
    """(offline, s2, nguồn): cặp `*_timing` nếu đủ cả hai và cùng tập seed, không thì hai nhóm gốc."""
    off_t, s2_t = f"{off}{final_tables.TIMING_SUFFIX}", f"{s2}{final_tables.TIMING_SUFFIX}"
    if off_t in by_name and s2_t in by_name:
        seeds = lambda n: {r.seed for r in by_name[n]}  # noqa: E731
        common = seeds(off) & seeds(s2)
        # Cặp `_timing` phải phủ đúng các seed chung của hai nhóm gốc (không chạy dở) và đúng cấu hình E*.
        if common and seeds(off_t) == seeds(s2_t) == common and _timing_cfg_ok(by_name, off_t, s2_t, e_star):
            return off_t, s2_t, "timing runs"
    return off, s2, "original runs"


def _timing_cfg_ok(by_name: dict, off_t: str, s2_t: str, e_star: int) -> bool:
    cfg = lambda n: [r.cfg for r in by_name[n]]  # noqa: E731
    return (all(c.get("learner") == "distilbert-cnn" and c.get("strategy") == "offline" for c in cfg(off_t))
            and all(c.get("learner") == "distilbert-cnn" and c.get("strategy") == "s2"
                    and c.get("batch_epochs") == e_star for c in cfg(s2_t)))


def _sec_per_update(by_name: dict, table: dict, name: str) -> dict:
    """Giây mỗi lần cập nhật. Run `_timing` không có trong `table` (tránh xuất F1), nên đọc thẳng `versions.csv`."""
    if name in table:
        return table[name]["sec_per_update"]
    runs = by_name[name]
    per_run = np.array([float(r.versions.query("version > 0")["train_sec"].mean()) for r in runs])
    return {"mean": round(float(per_run.mean()), 4), "std": round(float(per_run.std(ddof=0)), 4),
            "n_seeds": len(per_run), "runs": [r.id for r in runs]}


def require_inputs(dataset: str, by_name: dict, e_star: int | None, seeds=(0, 1, 2)) -> None:
    """Kiểm trước khi mở nhãn test: đủ offline 100% và S2 ở E* với các seed, nếu không thì dừng (không ghi log mở khóa)."""
    problems = []
    if e_star is None:
        problems.append("no S1-S3 runs to choose E* on dev")
    for label, name in (("offline 100%", _find(by_name, "offline")),
                        ("S2 at E*" if e_star is None else f"S2 at E*={e_star}", _find(by_name, "s2", e_star))):
        if name is None:
            problems.append(f"missing config: {label}")
            continue
        missing = sorted(set(seeds) - {r.seed for r in by_name[name]})
        if missing:
            problems.append(f"{label} ({name}) lacks seeds {missing}")
    if problems:
        raise SystemExit(f"Cannot unlock the test labels of {dataset}: " + "; ".join(problems)
                         + ". Nothing was read or logged.")


def _seed_probs(plots: dict, name: str) -> dict[int, np.ndarray]:
    return {s["seed"]: s["final_probs"] for s in plots[name]}


def s2_acceptance(runs) -> tuple[dict, dict]:
    """(số bản S2 được nhận, bản cuối được nhận) theo seed, từ cột `accepted` của `versions.csv` (#23, R3.5).

    Chỉ đếm các lần cập nhật (version > 0); v0 là mô hình khởi tạo, luôn được nhận nên không tính.
    Bản cuối được nhận là mô hình phục vụ sau lô cuối (`metrics.serving_versions`), 0 nếu không bản nào qua cổng.
    S2 chọn bản bằng dev, nên hai khóa này giống nhau ở dev và test.
    """
    runs = sorted(runs, key=lambda r: r.seed)
    counts, n_updates, last = [], [], []
    for r in runs:
        v = r.versions.sort_values("version")
        updates = v[v["version"] > 0]
        counts.append(int(updates["accepted"].astype(int).sum()))
        n_updates.append(len(updates))
        last.append(int(metrics.serving_versions(v, "s2")[-1]))
    seeds, ids = [r.seed for r in runs], [r.id for r in runs]
    accepted = {"mean": round(float(np.mean(counts)), 4), "std": round(float(np.std(counts, ddof=0)), 4),
                "per_seed": counts, "n_updates": n_updates, "seeds": seeds, "runs": ids}
    return accepted, {"per_seed": last, "seeds": seeds, "runs": ids}


def compute(dataset: str, split: str, y: np.ndarray, by_name: dict, table: dict, plots: dict,
            e_star: int | None, n_boot: int = 10_000) -> tuple[dict, dict | None]:
    """Trả (facts, bảng để ghi). Không có S2 ở E* hoặc offline 100% thì không có C1, C2 cho dataset này."""
    if e_star is None:
        return {}, None
    s2, off = _find(by_name, "s2", e_star), _find(by_name, "offline")
    if s2 is None or off is None:
        return {}, None
    facts, out = {}, {"e_star": e_star, "s2": s2, "offline": off, "split": split, "dataset": dataset}

    # C1: thời gian (cặp `_timing` nếu có, không thì run gốc)
    off_t, s2_t, time_source = timing_groups(by_name, e_star, off, s2)
    off_sec = [float(r.versions.sort_values("version")["train_sec"].iloc[0]) for r in by_name[off_t]]
    s2_sec = _sec_per_update(by_name, table, s2_t)
    facts[f"{dataset}.c1_time.{split}.train_sec_offline"] = {
        "mean": round(float(np.mean(off_sec)), 4), "std": round(float(np.std(off_sec)), 4), "n_seeds": len(off_sec),
        "runs": [r.id for r in by_name[off_t]]}
    facts[f"{dataset}.c1_time.{split}.train_sec_s2_update"] = s2_sec
    # Tỷ lệ chỉ ghi khi metadata xác nhận hai nhóm run cùng thiết bị; không thì giữ thời gian gốc.
    devices = _device_ids(by_name[off_t] + by_name[s2_t])
    comparable, why = _same_device(devices)
    if comparable and time_source != "timing runs":
        # Run gốc của #17-#19 chạy ở các kernel Kaggle riêng: trùng tên CPU chưa chứng minh cùng một phiên/máy.
        comparable, why = False, "original runs come from separate sessions; speed ratio needs the `*_timing` pair"
    if comparable and s2_sec["mean"] > 0:
        facts[f"{dataset}.c1_time.{split}.speedup"] = {"mean": round(float(np.mean(off_sec)) / s2_sec["mean"], 4)}
    out["device"] = "; ".join(sorted({identity or "unknown" for identity in devices})) or "unknown"
    out["time_status"] = "same device" if comparable else f"not comparable: {why}"
    out["time_source"] = f"{time_source} ({off_t}, {s2_t})"

    # C1: hiệu Macro F1
    pa, pb = _seed_probs(plots, s2), _seed_probs(plots, off)
    seeds = sorted(set(pa) & set(pb))
    if seeds:
        res = metrics.paired_bootstrap(y, [pa[s] for s in seeds], [pb[s] for s in seeds], n_boot=n_boot, seed=0)
        facts[f"{dataset}.c1_s2_vs_offline.{split}.diff_macro_f1"] = {
            "mean": round(res["mean"], 4), "ci_low": round(res["ci_low"], 4), "ci_high": round(res["ci_high"], 4),
            "B": res["B"], "runs_a": [r.id for r in by_name[s2] if r.seed in seeds],
            "runs_b": [r.id for r in by_name[off] if r.seed in seeds]}
        out["c1_seeds"] = seeds

    # C1: số bản S2 được nhận, để giải thích bằng số vì sao S2 thấp hơn offline 100% (#23)
    accepted, last = s2_acceptance(by_name[s2])
    facts[f"{dataset}.c1_s2_accepted.{split}.n_accepted"] = accepted
    facts[f"{dataset}.c1_s2_accepted.{split}.last_version"] = last

    # C2: triage trên mô hình phục vụ sau lô cuối của S2 ở E*
    abnormal = triage.abnormal_mask(y, dataset)
    seeds2 = sorted(pa)
    res2 = triage.triage_compare(abnormal, [triage.risk_score(pa[s], dataset) for s in seeds2], KS, n_boot=n_boot, seed=0)
    for k in KS:
        tag = f"{dataset}.c2_top{int(round(k * 100))}.{split}"
        for key, fact in (("risk", "recall_risk"), ("arrival", "recall_arrival"), ("diff", "diff_recall")):
            e = res2[k][key]
            facts[f"{tag}.{fact}"] = {"mean": round(e["mean"], 4), "ci_low": round(e["ci_low"], 4),
                                      "ci_high": round(e["ci_high"], 4), "B": res2["B"],
                                      "runs": [r.id for r in by_name[s2] if r.seed in seeds2]}
    out["c2"] = res2
    out["c2_seeds"] = seeds2
    return facts, out


def _cell(e: dict, digits: int = 4) -> str:
    return f"{e['mean']:.{digits}f} ± {e['std']:.{digits}f}"


def write(reports: Path, facts: dict, out: dict | None) -> None:
    if out is None:
        return
    ds, split = out["dataset"], out["split"]
    tables, figures = reports / "tables", reports / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    f = lambda key: facts.get(f"{ds}.{key}")  # noqa: E731

    off, upd, spd = f(f"c1_time.{split}.train_sec_offline"), f(f"c1_time.{split}.train_sec_s2_update"), f(f"c1_time.{split}.speedup")
    diff = f(f"c1_s2_vs_offline.{split}.diff_macro_f1")
    acc, last = f(f"c1_s2_accepted.{split}.n_accepted"), f(f"c1_s2_accepted.{split}.last_version")
    slash = lambda xs: "/".join(str(x) for x in xs)  # noqa: E731
    rec = {"dataset": ds, "split": split, "E_star": out["e_star"], "s2_config": out["s2"], "offline_config": out["offline"],
           "device": out["device"], "time_status": out["time_status"], "time_source": out["time_source"],
           "train_sec_offline_mean": off["mean"], "train_sec_offline_std": off["std"],
           "train_sec_s2_update_mean": upd["mean"], "train_sec_s2_update_std": upd["std"],
           "speedup": None if spd is None else spd["mean"],
           "diff_macro_f1": None if diff is None else diff["mean"],
           "ci_low": None if diff is None else diff["ci_low"], "ci_high": None if diff is None else diff["ci_high"],
           "B": None if diff is None else diff["B"],
           "s2_accepted_mean": acc["mean"], "s2_accepted_std": acc["std"], "s2_accepted_per_seed": slash(acc["per_seed"]),
           "s2_n_updates_per_seed": slash(acc["n_updates"]), "s2_last_accepted_per_seed": slash(last["per_seed"]),
           "seeds": slash(acc["seeds"])}
    pd.DataFrame([rec]).to_csv(tables / f"c1_{ds}_{split}.csv", index=False)
    n_upd = slash(sorted(set(acc["n_updates"])))
    accepted_cell = (f"{_cell(acc, 2)} of {n_upd} (seeds {', '.join(map(str, acc['seeds']))}: {slash(acc['per_seed'])}; "
                     f"last v{'/v'.join(map(str, last['per_seed']))})")
    head = ["Dataset", "Split", "E*", "Device", "Time source", "Time comparison", "Offline 100% train_sec", "S2 train_sec/update", "Speed-up",
            "Macro F1 diff (S2 − offline)", "95% CI", "S2 accepted updates"]
    row = [ds, split, str(out["e_star"]), out["device"], out["time_source"], out["time_status"], _cell(off), _cell(upd),
           "–" if spd is None else f"{spd['mean']:.2f}×",
           "–" if diff is None else f"{diff['mean']:.4f}",
           "–" if diff is None else f"[{diff['ci_low']:.4f}, {diff['ci_high']:.4f}]", accepted_cell]
    (tables / f"c1_{ds}_{split}.md").write_text(
        "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n| " + " | ".join(row) + " |\n", encoding="utf-8")

    records, md = [], []
    for k in KS:
        tag = f"c2_top{int(round(k * 100))}.{split}"
        r, a, d = f(f"{tag}.recall_risk"), f(f"{tag}.recall_arrival"), f(f"{tag}.diff_recall")
        records.append({"dataset": ds, "split": split, "k_percent": int(round(k * 100)), "E_star": out["e_star"],
                        "recall_risk": r["mean"], "recall_risk_ci_low": r["ci_low"], "recall_risk_ci_high": r["ci_high"],
                        "recall_arrival": a["mean"], "recall_arrival_ci_low": a["ci_low"], "recall_arrival_ci_high": a["ci_high"],
                        "diff": d["mean"], "diff_ci_low": d["ci_low"], "diff_ci_high": d["ci_high"], "B": d["B"],
                        "excludes_zero": not (d["ci_low"] <= 0 <= d["ci_high"])})
        md.append([f"{int(round(k * 100))}%", f"{r['mean']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}]",
                   f"{a['mean']:.4f} [{a['ci_low']:.4f}, {a['ci_high']:.4f}]",
                   f"{d['mean']:.4f} [{d['ci_low']:.4f}, {d['ci_high']:.4f}]", "yes" if d["ci_low"] > 0 else "no"])
    pd.DataFrame(records).to_csv(tables / f"c2_{ds}_{split}.csv", index=False)
    head = ["Top k", "Recall, risk order [95% CI]", "Recall, simulated arrival order [95% CI]", "Difference [95% CI]", "CI above 0"]
    (tables / f"c2_{ds}_{split}.md").write_text(
        "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "\n".join("| " + " | ".join(m) + " |" for m in md) + "\n",
        encoding="utf-8")

    fig, ax = plt.subplots(figsize=(5, 3.6))
    x = np.arange(len(KS))
    risk = [f(f"c2_top{int(round(k * 100))}.{split}.recall_risk") for k in KS]
    arr = [f(f"c2_top{int(round(k * 100))}.{split}.recall_arrival") for k in KS]
    for off_x, series, label in ((-0.2, risk, "risk order"), (0.2, arr, "simulated arrival order")):
        means = [e["mean"] for e in series]
        err = [[e["mean"] - e["ci_low"] for e in series], [e["ci_high"] - e["mean"] for e in series]]
        ax.bar(x + off_x, means, 0.4, yerr=err, capsize=3, label=label)
    ax.plot(x, [k for k in KS], "k:", linewidth=1, label="random order (= k)")
    ax.set_xticks(x, [f"{int(round(k * 100))}%" for k in KS])
    ax.set_xlabel("top k of the queue")
    ax.set_ylabel("recall of abnormal posts")
    ax.set_title(f"{ds} {split}: S2 (E={out['e_star']})")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(figures / f"c2_{ds}_{split}.png", dpi=150)
    plt.close(fig)
