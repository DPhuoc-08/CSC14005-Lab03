"""Figure for section V-A (issue #18): served-model dev Macro F1 per version, mean over seeds 0-2.

Reads the ViReCAX DistilBERT-CNN runs of S1-S3, takes `f1_dev` of the served model at each version
(`eval.metrics.serving_versions`), and writes docs/report_drafts/v_a_f1_curve.pdf. Dev only; no test file is read.
Timing reruns (`*_timing`, #87) and other learners are skipped; every configuration must then have exactly
one run per seed.
First written by Nguyen Dai Phuc (PR #113).
Usage: python docs/report_drafts/v_a_f1_curve.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lab03.eval import final_tables, metrics  # noqa: E402

SEEDS = (0, 1, 2)
CONFIGS = [(s, e) for s in ("s1", "s2", "s3") for e in (1, 5)]

curves: dict[tuple[str, int], dict[int, np.ndarray]] = {}
for d in sorted((ROOT / "runs").glob("virecax-s[123]-*")):
    cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
    if cfg.get("learner") != "distilbert-cnn" or final_tables.is_timing(str(cfg.get("name", ""))):
        continue
    key, seed = (cfg["strategy"], cfg["batch_epochs"]), cfg["seed"]
    if seed in curves.setdefault(key, {}):
        raise SystemExit(f"{d.name}: a second run for {key}, seed {seed}")
    versions = pd.read_csv(d / "versions.csv").sort_values("version")
    served = metrics.serving_versions(versions, cfg["strategy"])
    curves[key][seed] = versions.set_index("version").loc[served, "f1_dev"].to_numpy()
    print(f"{key[0]} E={key[1]} seed {seed}: {d.name}")

found = {key: sorted(by_seed) for key, by_seed in curves.items()}
if found != {key: list(SEEDS) for key in CONFIGS}:
    raise SystemExit(f"expected one run per configuration and seed, found {found}")

plt.rcParams["pdf.fonttype"] = 42
fig, ax = plt.subplots(figsize=(3.4, 2.4))
style = {"s1": "tab:gray", "s2": "tab:blue", "s3": "tab:orange"}
for strat, e in CONFIGS:
    mean = np.mean([curves[(strat, e)][s] for s in SEEDS], axis=0) * 100
    ax.plot(range(len(mean)), mean, color=style[strat], ls="-" if e == 5 else "--", lw=1.1,
            label=f"{strat.upper()}, E={e}")
ax.set_xlabel("Version (one per 128 postings)", fontsize=7)
ax.set_ylabel("Dev Macro F1 (%)", fontsize=7)
ax.tick_params(labelsize=7)
ax.set_ylim(bottom=28)  # chừa chỗ cho chú giải, không đè lên đường
ax.yaxis.set_major_locator(MaxNLocator(integer=True))  # nhãn trục là số nguyên, không phải số liệu cần nguồn
ax.legend(loc="lower center", fontsize=6, ncol=3, frameon=False)
ax.grid(alpha=0.3, lw=0.4)
fig.tight_layout()
out = ROOT / "docs" / "report_drafts" / "v_a_f1_curve.pdf"
fig.savefig(out, metadata={"CreationDate": None})
print("wrote", out.relative_to(ROOT))
