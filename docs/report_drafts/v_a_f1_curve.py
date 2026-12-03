"""Figure for section V-A (issue #18): served-model dev Macro F1 per version, mean over seeds 0-2.

Reads runs/virecax-s{1,2,3}-* (DistilBERT-CNN only), takes `f1_dev` of the last accepted version at each step
(the model the service would serve), and writes docs/report_drafts/v_a_f1_curve.pdf. Dev labels only.
Usage: python docs/report_drafts/v_a_f1_curve.py   (from the repository root)
"""
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

curves: dict[tuple[str, int], dict[int, np.ndarray]] = {}
for d in sorted(glob.glob("runs/virecax-s[123]-*")):
    cfg = yaml.safe_load(open(f"{d}/config.yaml"))
    if cfg.get("learner") != "distilbert-cnn" or cfg["dataset"] != "virecax":
        continue
    v = pd.read_csv(f"{d}/versions.csv")
    served = v["f1_dev"].where(v["accepted"] == 1).ffill().to_numpy()
    curves.setdefault((cfg["strategy"], cfg["batch_epochs"]), {})[cfg["seed"]] = served

fig, ax = plt.subplots(figsize=(3.4, 2.4))
style = {"s1": "tab:gray", "s2": "tab:blue", "s3": "tab:orange"}
for (strat, e), by_seed in sorted(curves.items()):
    assert sorted(by_seed) == [0, 1, 2], (strat, e, sorted(by_seed))
    mean = np.mean([by_seed[s] for s in (0, 1, 2)], axis=0) * 100
    ax.plot(range(len(mean)), mean, color=style[strat], ls="-" if e == 5 else "--", lw=1.1,
            label=f"{strat.upper()}, E={e}")
ax.set_xlabel("Version (one per 128 postings)", fontsize=7)
ax.set_ylabel("Dev Macro F1 (%)", fontsize=7)
ax.tick_params(labelsize=7)
ax.legend(fontsize=6, ncol=2, frameon=False)
ax.grid(alpha=0.3, lw=0.4)
fig.tight_layout()
out = Path("docs/report_drafts/v_a_f1_curve.pdf")
fig.savefig(out)
print("wrote", out)
