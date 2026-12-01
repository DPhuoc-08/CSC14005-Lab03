"""Sinh bảng, hình và reports/facts.yaml từ runs/ (issue #5, L-I3 · Hiệp).

    python -m lab03.eval.report                                   # chỉ dev; không mở test_labels.parquet
    python -m lab03.eval.report --unlock-test --dataset emscad    # đọc nhãn test của đúng dataset đó
    python -m lab03.eval.report --unlock-test --dataset emscad --reason "rerun after fix"   # mở khóa lần hai

Quy ước:
- Tên cấu hình (khóa trong facts) = `name` trong config.yaml nếu có, không thì
  `<strategy>[_e<batch_epochs>][_<variant>][_dummy]`, ví dụ `s2_e1`, `ema_e5_a0.7`, `s2_e1_dummy`.
  Hậu tố `_dummy` có khi `learner: dummy`, để lần chạy giả không trùng tên với lần chạy thật cùng chiến lược.
  Tên có thể chứa dấu chấm; khóa facts là `<ds>.<tên>.<split>.<chỉ số>` và được tách từ hai đầu
  (xem `split_key`), không tách theo mọi dấu chấm.
- Mô hình phục vụ ở phiên bản k: xem metrics.serving_versions. Số "cuối" là mô hình phục vụ sau lô cuối.
- Lần chạy có `manifest_sha256` (trong config.yaml) khác SHA-256 của `manifests/<ds>.json` hiện hành,
  hoặc thiếu khóa này, thì cả báo cáo dừng với lỗi (không âm thầm bỏ lần chạy đó).
- std qua seed dùng ddof=0 (cùng quy ước độ dao động).
- `mean` của hiệu bootstrap là hiệu quan sát trên toàn bộ tập đánh giá.
- Cặp so sánh: `reports/comparisons.yaml` (`<ds>: [[a, b], ...]`) nếu có; không thì mọi cặp cấu hình
  cùng dataset và cùng `batch_epochs`.
- Lần chạy learner: dummy bị bỏ khỏi bảng, hình và facts (trừ khi có --include-dummy).
- Chạy không có --unlock-test thì số test đã có trong facts.yaml (của dataset đã mở khóa) được giữ nguyên.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import itertools
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from lab03 import contracts  # noqa: E402
from lab03.eval import app_claims, final_tables, metrics  # noqa: E402

UNLOCK_LOG = "test_unlock.log"
SCALAR_METRICS = ("accuracy", "macro_precision", "macro_recall", "macro_f1", "ece", "oscillation",
                  "mean_f1", "oracle_gap")


@dataclass
class Paths:
    runs: Path = contracts.RUNS_DIR
    data: Path = contracts.DATA_DIR
    manifests: Path = contracts.ROOT / "manifests"
    reports: Path = contracts.ROOT / "reports"


@dataclass
class Run:
    id: str
    dir: Path
    cfg: dict
    versions: pd.DataFrame

    @property
    def dataset(self) -> str:
        return self.cfg["dataset"]

    @property
    def seed(self) -> int:
        return int(self.cfg["seed"])

    @property
    def name(self) -> str:
        return config_name(self.cfg)


def config_name(cfg: dict) -> str:
    if cfg.get("name"):
        return str(cfg["name"])
    name = str(cfg["strategy"])
    if cfg.get("batch_epochs") is not None:
        name += f"_e{cfg['batch_epochs']}"
    if cfg.get("variant"):
        name += f"_{cfg['variant']}"
    if cfg.get("learner") == "dummy":
        name += "_dummy"
    return name


def split_key(key: str) -> tuple[str, str, str]:
    """Khóa facts `<ds>.<tên>.<split>.<chỉ số>` -> (ds, tên, split); tên cấu hình được phép có dấu chấm."""
    ds, rest = key.split(".", 1)
    name, split, _metric = rest.rsplit(".", 2)
    return ds, name, split


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=contracts.ROOT, check=True,
                              capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001 - không có git thì ghi unknown
        return "unknown"


# ---------------------------------------------------------------- đọc runs/
def load_runs(paths: Paths) -> list[Run]:
    runs = []
    for cfg_path in sorted(Path(paths.runs).glob("*/config.yaml")):
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        versions = pd.read_csv(cfg_path.parent / "versions.csv")
        if list(versions.columns) != list(contracts.VERSIONS_COLUMNS):
            raise ValueError(f"{cfg_path.parent.name}: bad versions.csv columns {list(versions.columns)}")
        runs.append(Run(cfg_path.parent.name, cfg_path.parent, cfg, versions))
    return runs


def check_manifests(runs: list[Run], paths: Paths) -> None:
    bad = []
    for run in runs:
        manifest = Path(paths.manifests) / f"{run.dataset}.json"
        if not manifest.exists():
            bad.append(f"{run.id}: manifest {manifest.name} not found")
        elif run.cfg.get("manifest_sha256") != _sha256(manifest):
            bad.append(f"{run.id}: manifest_sha256 {run.cfg.get('manifest_sha256')!r} does not match "
                       f"current manifests/{run.dataset}.json")
    if bad:
        raise SystemExit("Refusing runs with a stale or missing manifest:\n  " + "\n  ".join(bad))


def group_runs(runs: list[Run]) -> dict[str, dict[str, list[Run]]]:
    """dataset -> tên cấu hình -> các run (theo seed). Cùng tên mà khác cấu hình thì lỗi."""
    groups: dict[str, dict[str, list[Run]]] = {}
    for run in runs:
        groups.setdefault(run.dataset, {}).setdefault(run.name, []).append(run)
    for ds, by_name in groups.items():
        for name, members in by_name.items():
            members.sort(key=lambda r: r.seed)
            base = {k: v for k, v in members[0].cfg.items() if k != "seed"}
            for other in members[1:]:
                if {k: v for k, v in other.cfg.items() if k != "seed"} != base:
                    raise SystemExit(f"{ds}/{name}: runs {members[0].id} and {other.id} have different configs")
            seeds = [r.seed for r in members]
            if len(set(seeds)) != len(seeds):
                raise SystemExit(f"{ds}/{name}: duplicated seeds {seeds}")
    return groups


# ---------------------------------------------------------------- nhãn
def load_dev_labels(paths: Paths, dataset: str) -> np.ndarray:
    return pd.read_parquet(Path(paths.data) / dataset / "dev.parquet")["label"].to_numpy()


def read_test_labels(paths: Paths, dataset: str) -> tuple[np.ndarray, str]:
    """Nơi DUY NHẤT mở test_labels.parquet. Trả nhãn xếp theo thứ tự id của test.parquet và SHA-256 của file."""
    labels_file = Path(paths.data) / dataset / contracts.TEST_LABELS_FILE
    sha = _sha256(labels_file)
    labels = pd.read_parquet(labels_file)
    ids = pd.read_parquet(Path(paths.data) / dataset / "test.parquet", columns=["id"])["id"]
    mapping = dict(zip(labels["id"], labels["label"]))
    missing = [i for i in ids if i not in mapping]
    if missing:
        raise ValueError(f"{dataset}: {len(missing)} test ids have no label")
    return np.array([mapping[i] for i in ids]), sha


# ---------------------------------------------------------------- tính độ đo
def _load_probs(run: Run, split: str, version: int) -> np.ndarray:
    path = run.dir / "probs" / f"{split}_v{version}.npy"
    if not path.exists():
        raise FileNotFoundError(f"{run.id}: missing {path.name}")
    return np.load(path)


def run_metrics(run: Run, split: str, y: np.ndarray) -> tuple[dict, dict]:
    """Độ đo của một run trên một split. Trả (số liệu, chuỗi để vẽ/bootstrap)."""
    versions = run.versions.sort_values("version")["version"].to_numpy(dtype=int)
    serving = metrics.serving_versions(run.versions, str(run.cfg["strategy"]))
    f1_cand, probs_cache = [], {}
    for v in versions:
        probs_cache[int(v)] = _load_probs(run, split, int(v))
        f1_cand.append(metrics.scores(y, probs_cache[int(v)])["macro_f1"])
    f1_cand = np.array(f1_cand)
    pos = {int(v): i for i, v in enumerate(versions)}
    f1_serving = np.array([f1_cand[pos[int(s)]] for s in serving])
    final_probs = probs_cache[int(serving[-1])]

    s = metrics.scores(y, final_probs)
    out = {k: s[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")}
    for i, v in enumerate(s["f1_per_class"]):
        out[f"f1_class{i}"] = v
    if final_probs.shape[1] == 2:
        out.update(metrics.binary_extra(y, final_probs))
    out["ece"] = metrics.ece(y, final_probs)
    out["oscillation"] = metrics.oscillation(f1_serving)
    out["mean_f1"] = float(f1_serving.mean())
    updates = run.versions.sort_values("version").query("version > 0")["train_sec"]
    if len(updates):  # giây mỗi lần cập nhật; không có cập nhật (offline, v0) thì bỏ khóa này
        out["sec_per_update"] = float(updates.mean())
    out["oracle_gap"] = float(f1_cand.max() - f1_serving[-1])
    series = {"seed": run.seed, "versions": versions, "f1_cand": f1_cand, "f1_serving": f1_serving, "final_probs": final_probs}
    return out, series


def aggregate(per_run: list[dict], runs: list[Run]) -> dict[str, dict]:
    result = {}
    for key in per_run[0]:
        vals = np.array([m[key] for m in per_run], dtype=np.float64)
        result[key] = {"mean": round(float(vals.mean()), 4), "std": round(float(vals.std(ddof=0)), 4),
                       "n_seeds": len(vals), "runs": [r.id for r in runs]}
    return result


def offline20_group(by_name: dict[str, list[Run]]) -> list[Run]:
    """Hàng "offline 20% (v0)": v0 của các run S1 (E=1 nếu có), tức mô hình huấn luyện trên 20% đầu.

    Mọi chiến lược online dùng chung bước huấn luyện v0, nên lấy từ S1 là đủ. Trả [] nếu chưa có run S1.
    """
    s1 = [(n, rs) for n, rs in sorted(final_tables.experiment_groups(by_name).items()) if rs[0].cfg.get("strategy") == "s1"
          and rs[0].cfg.get("learner") != "visobert-lstm"]  # v0 tham chiếu là của DistilBERT-CNN
    if not s1:
        return []
    _, members = next(((n, rs) for n, rs in s1 if rs[0].cfg.get("batch_epochs") == 1), s1[0])
    out = []
    for r in members:
        cfg = {**r.cfg, "name": final_tables.OFFLINE20, "strategy": "offline", "batch_epochs": None}
        out.append(Run(r.id, r.dir, cfg, r.versions[r.versions["version"] == 0]))
    return out


def comparison_pairs(paths: Paths, dataset: str, by_name: dict[str, list[Run]]) -> list[tuple[str, str]]:
    cfg_file = Path(paths.reports) / "comparisons.yaml"
    if cfg_file.exists():
        spec = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
        return [(a, b) for a, b in spec.get(dataset, []) if a in by_name and b in by_name
                and not final_tables.is_timing(a) and not final_tables.is_timing(b)]  # run `*_timing` không có F1 để so
    pairs = []
    for a, b in itertools.combinations(sorted(n for n in by_name if not final_tables.is_timing(n)), 2):
        if by_name[a][0].cfg.get("batch_epochs") == by_name[b][0].cfg.get("batch_epochs"):
            pairs.append((a, b))
    return pairs


def compute_split(paths: Paths, dataset: str, split: str, y: np.ndarray, by_name: dict[str, list[Run]],
                  pairs: list[tuple[str, str]], n_boot: int = 10_000) -> tuple[dict, dict, dict]:
    """Trả (facts, bảng theo cấu hình, series để vẽ) cho một dataset và split."""
    facts, table, plots, finals = {}, {}, {}, {}
    for name, members in sorted(by_name.items()):
        if final_tables.is_timing(name):  # run đo thời gian C1 (#69): không xuất F1 vào facts, bảng, hình
            continue
        results = [run_metrics(r, split, y) for r in members]
        agg = aggregate([m for m, _ in results], members)
        for key, val in agg.items():
            facts[f"{dataset}.{name}.{split}.{key}"] = val
        table[name] = agg
        plots[name] = [s for _, s in results]
        finals[name] = {r.seed: s["final_probs"] for r, (_, s) in zip(members, results)}
    for a, b in pairs:
        seeds = sorted(set(finals[a]) & set(finals[b]))
        if not seeds:
            continue
        res = metrics.paired_bootstrap(y, [finals[a][s] for s in seeds], [finals[b][s] for s in seeds],
                                       n_boot=n_boot, seed=0)
        runs_a = [r.id for r in by_name[a] if r.seed in seeds]
        runs_b = [r.id for r in by_name[b] if r.seed in seeds]
        facts[f"{dataset}.{a}_vs_{b}.{split}.diff_macro_f1"] = {
            "mean": round(res["mean"], 4), "ci_low": round(res["ci_low"], 4),
            "ci_high": round(res["ci_high"], 4), "B": res["B"], "runs_a": runs_a, "runs_b": runs_b}
    return facts, table, plots


# ---------------------------------------------------------------- xuất bảng, hình
def _cell(entry: dict, digits: int = 4) -> str:
    return f"{entry['mean']:.{digits}f} ± {entry['std']:.{digits}f}"


def write_tables(out_dir: Path, dataset: str, split: str, table: dict, facts: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    metric_cols = [k for k in next(iter(table.values())) if k in SCALAR_METRICS or k.startswith("f1_")
                   or k == "pr_auc"]
    rows = []
    for name, agg in table.items():
        row = {"config": name, "n_seeds": agg["macro_f1"]["n_seeds"]}
        for k in metric_cols:
            row[f"{k}_mean"], row[f"{k}_std"] = agg[k]["mean"], agg[k]["std"]
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"{dataset}_{split}.csv", index=False)
    md = ["| config | n_seeds | " + " | ".join(metric_cols) + " |", "|" + "---|" * (len(metric_cols) + 2)]
    for name, agg in table.items():
        md.append(f"| {name} | {agg['macro_f1']['n_seeds']} | " + " | ".join(_cell(agg[k]) for k in metric_cols) + " |")
    (out_dir / f"{dataset}_{split}.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    prefix = f"{dataset}."
    comp = [(k, v) for k, v in facts.items() if k.startswith(prefix) and k.endswith(f".{split}.diff_macro_f1")]
    if comp:
        crows = [{"comparison": split_key(k)[1], "diff_macro_f1": v["mean"], "ci_low": v["ci_low"],
                  "ci_high": v["ci_high"], "B": v["B"],
                  "excludes_zero": not (v["ci_low"] <= 0 <= v["ci_high"])} for k, v in comp]
        cdf = pd.DataFrame(crows)
        cdf.to_csv(out_dir / f"{dataset}_{split}_comparisons.csv", index=False)
        lines = ["| comparison | diff macro F1 | 95% CI | B | CI excludes 0 |", "|---|---|---|---|---|"]
        for r in crows:
            lines.append(f"| {r['comparison']} | {r['diff_macro_f1']:.4f} | [{r['ci_low']:.4f}, {r['ci_high']:.4f}] "
                         f"| {r['B']} | {'yes' if r['excludes_zero'] else 'no'} |")
        (out_dir / f"{dataset}_{split}_comparisons.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_figure(out_dir: Path, dataset: str, split: str, plots: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, key, title in ((axes[0], "f1_cand", "Candidate version k"), (axes[1], "f1_serving", "Serving model at k")):
        for name, series in plots.items():
            versions = series[0]["versions"]
            mean = np.mean([s[key] for s in series], axis=0)
            ax.plot(versions, mean, label=name, linewidth=1.4)
        ax.set_title(f"{dataset} {split}: {title}")
        ax.set_xlabel("version")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("macro F1 (mean over seeds)")
    axes[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / f"{dataset}_{split}_f1_by_version.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- khóa test
def check_unlock_allowed(log_path: Path, dataset: str, reason: str | None) -> None:
    if reason is None and log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if f" dataset={dataset} " in line:
                raise SystemExit(f"Test labels of {dataset} were already unlocked; rerun with --reason \"<text>\"")


def append_unlock_log(log_path: Path, dataset: str, labels_sha: str, run_ids: list[str], reason: str | None) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    line = (f"ts={ts} dataset={dataset} commit={_git_commit()} labels_sha256={labels_sha} "
            f"runs={','.join(run_ids)} reason={reason or '-'}")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------- điều phối
def generate(paths: Paths, unlock_dataset: str | None = None, reason: str | None = None,
             n_boot: int = 10_000, include_dummy: bool = False) -> dict:
    reports = Path(paths.reports)
    log_path = reports / UNLOCK_LOG
    facts_path = reports / "facts.yaml"
    if unlock_dataset is not None:
        check_unlock_allowed(log_path, unlock_dataset, reason)

    runs = load_runs(paths)
    if not include_dummy:  # lần chạy giả (learner: dummy) không vào bảng, facts hay mở khóa
        runs = [r for r in runs if r.cfg.get("learner") != "dummy"]
    check_manifests(runs, paths)
    groups = group_runs(runs)
    if unlock_dataset is not None and unlock_dataset not in groups:
        # Không có run hợp lệ thì không được báo thành công: không mở nhãn test, không ghi log.
        raise SystemExit(f"No valid runs for {unlock_dataset}; refusing to unlock test labels "
                         f"(dummy runs are excluded unless --include-dummy)")

    old = yaml.safe_load(facts_path.read_text(encoding="utf-8")) if facts_path.exists() else {}
    old = old or {}
    unlocked = {ds: bool(old.get("_meta", {}).get("unlocked", {}).get(ds, False)) for ds in contracts.DATASETS}

    facts: dict = {}
    computed = []
    unlock_receipt = None
    e_stars: dict[str, int] = {}
    for ds, by_name in sorted(groups.items()):
        pairs = comparison_pairs(paths, ds, by_name)
        by_name_all = dict(by_name)
        v0 = offline20_group(by_name)
        if v0:
            by_name_all[final_tables.OFFLINE20] = v0
        e_star = None
        steps = ["dev"] + (["test"] if ds == unlock_dataset else [])
        for split in steps:
            repro_spec = None
            if split == "dev":
                y = load_dev_labels(paths, ds)
            else:
                # Mọi kiểm tra đầu vào chạy trước khi mở nhãn test: thiếu run hoặc seed thì không mở khóa.
                repro_spec = final_tables.validate(reports, ds, "test", by_name_all)
                app_claims.require_inputs(ds, by_name_all, e_star)
                y, labels_sha = read_test_labels(paths, ds)
            f, table, plots = compute_split(paths, ds, split, y, by_name_all, pairs, n_boot)
            if split == "dev":  # E* chỉ chọn từ dev, cả khi báo cáo C1, C2 trên test
                e_star = app_claims.choose_e_star(table, by_name_all)
                if e_star is not None:
                    e_stars[ds] = e_star
            cf, claims = app_claims.compute(ds, split, y, by_name_all, table, plots, e_stars.get(ds), n_boot)
            f.update(cf)
            facts.update(f)
            computed.append((ds, split, f, table, plots, by_name_all, repro_spec, claims))
        if ds == unlock_dataset:
            unlock_receipt = (ds, labels_sha, [r.id for rs in by_name.values() for r in rs])
            unlocked[ds] = True

    # Record the unlock before exposing any test tables, figures, or facts.
    if unlock_receipt is not None:
        ds, labels_sha, run_ids = unlock_receipt
        append_unlock_log(log_path, ds, labels_sha, run_ids, reason)
    for ds, split, f, table, plots, by_name_all, repro_spec, claims in computed:
        write_tables(reports / "tables", ds, split, table, f)
        write_figure(reports / "figures", ds, split, plots)
        final_tables.write_all(reports, ds, split, table, plots, by_name_all, repro_spec)
        app_claims.write(reports, f, claims)

    # giữ số test đã có của dataset đã mở khóa mà lần này không tính lại
    for key, val in old.items():
        if key == "_meta":
            continue
        ds, _, split = split_key(key)
        if not include_dummy and "dummy" in key:  # facts cũ của lần chạy giả (kể cả cặp có vế dummy)
            continue
        if split == "test" and unlocked.get(ds) and ds != unlock_dataset and key not in facts:
            facts[key] = val

    out = {"_meta": {"generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                     "commit": _git_commit(), "unlocked": unlocked, "e_star": e_stars}}
    out.update(facts)
    reports.mkdir(parents=True, exist_ok=True)
    facts_path.write_text("# Generated by lab03.eval.report. Do not edit by hand.\n"
                          + yaml.safe_dump(out, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build report tables, figures and reports/facts.yaml from runs/")
    ap.add_argument("--unlock-test", action="store_true", help="read test labels of --dataset (logged)")
    ap.add_argument("--dataset", choices=contracts.DATASETS)
    ap.add_argument("--reason", help="required when the dataset was already unlocked")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--include-dummy", action="store_true", help="also report runs with learner: dummy")
    args = ap.parse_args(argv)
    if args.unlock_test and not args.dataset:
        ap.error("--unlock-test requires --dataset")
    if args.dataset and not args.unlock_test:
        ap.error("--dataset is only used with --unlock-test")
    generate(Paths(), args.dataset if args.unlock_test else None, args.reason, args.n_boot, args.include_dummy)
    print(f"Wrote {Paths().reports / 'facts.yaml'}", file=sys.stderr)


if __name__ == "__main__":
    main()
