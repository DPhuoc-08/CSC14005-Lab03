"""Reproduce the evidence for Tables 16 and 17 from public ViReCAX logs (#29)."""
from __future__ import annotations

import argparse
import csv
import io
import itertools
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

REVISION = "223137a6b13872888dac335bd8d2611be48fdeb6"
SOURCE = f"https://github.com/quocnguyenx43/ViReCAX/tree/{REVISION}"
RAW = f"https://raw.githubusercontent.com/quocnguyenx43/ViReCAX/{REVISION}"
LOGS = Path("system/experiments/results/1")
# Paper p. 20, DistilBERT-CNN online rows. Each pair is (version, Macro F1 in %).
PAPER_TASK_1 = {
    (1, 1): (53, 44.67),
    (1, 5): (53, 46.57),
    (2, 1): (33, 50.67),
    (2, 5): (41, 49.97),
    (3, 1): (32, 52.62),
    (3, 5): (50, 50.11),
}
# Table 17 prints the six Table 16 rows again for this model.
LogKey = tuple[int, int, int, str]


def log_path(task: int, strategy: int, epochs: int, split: str) -> Path:
    index = strategy - 1
    suffix = "_n" if task == 2 and strategy < 3 else ""
    return LOGS / f"strat{index}" / f"task{task}_distil_cnn_20_80_{epochs}epoch_s{index}_eval{split}{suffix}.csv"


def load_log(key: LogKey, checkout: Path | None) -> tuple[LogKey, list[dict]]:
    path = log_path(*key)
    try:
        if checkout is not None:
            content = (checkout / path).read_text(encoding="utf-8-sig")
        elif shutil.which("curl"):
            content = subprocess.check_output(
                ["curl", "--fail", "--silent", "--show-error", "--max-time", "30", f"{RAW}/{path.as_posix()}"],
                encoding="utf-8-sig",
            )
        else:
            with urlopen(f"{RAW}/{path.as_posix()}", timeout=30) as response:
                content = response.read().decode("utf-8-sig")
        rows = list(csv.DictReader(io.StringIO(content)))
        if not rows:
            raise ValueError("empty results file")
        return key, [
            {"version": int(row["version"]), "acc": float(row["acc"]), "f1": float(row["avg_f1"])}
            for row in rows
        ]
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"{path}: {exc}") from exc


def denominator(rows: list[dict]) -> int | None:
    """Return the smallest common accuracy denominator in the requested range."""
    return next((n for n in range(10, 3001)
                 if all(abs(row["acc"] * n - round(row["acc"] * n)) < 1e-6 for row in rows)), None)


def print_evidence(logs: dict[LogKey, list[dict]]) -> None:
    print("# Evidence from the original ViReCAX repository\n")
    print(f"The [public code and logs at `{REVISION[:7]}`]({SOURCE}) accompany "
          "[Nguyen et al. (2026)](https://doi.org/10.1007/s00521-026-12153-5). "
          "Run `python scripts/upstream_evidence.py` to check Tables 12, 16 and 17.\n")
    print("## Versions and accuracy denominators\n")
    print("Dev lists the version with the highest logged Macro F1. Test lists every evaluated version."
          " The denominator is the smallest compatible integer in 10–3,000."
          " A single accuracy can also fit a fraction with a smaller denominator.\n")
    print("| Task | Strategy | Epochs | Split | Version | Macro F1 | Minimum N | Source |")
    print("|---|---|---|---|---|---|---|---|")
    for (task, strategy, epochs, split), rows in logs.items():
        chosen = [max(rows, key=lambda row: row["f1"])] if split == "dev" else rows
        path = log_path(task, strategy, epochs, split)
        for row in chosen:
            print(f"| {task} | S{strategy} | {epochs} | {split} | {row['version']} | "
                  f"{row['f1']:.6f} | {denominator(rows)} | [{path.name}]({SOURCE}/{path.as_posix()}) |")

    print("\nPooled minimum denominators by task and split:\n")
    print("| Task | Dev | Test |")
    print("|---|---|---|")
    for task in (1, 2):
        values = []
        for split in ("dev", "test"):
            rows = [row for key, log in logs.items() if key[0] == task and key[3] == split for row in log]
            values.append(denominator(rows))
        print(f"| {task} | {values[0]} | {values[1]} |")

    print("\n## DistilBERT-CNN comparison with Tables 16 and 17\n")
    print("F1 is shown as a percentage. The paper reports the same online rows for this model in both tables.\n")
    print("| Paper table | Strategy | Epochs | Paper version | Paper F1 | Log version | Log F1 |")
    print("|---|---|---|---|---|---|---|")
    for task in (1, 2):
        for (strategy, epochs), (version, score) in PAPER_TASK_1.items():
            rows = logs.get((task, strategy, epochs, "test"))
            observed = ("no log in repository | –" if rows is None else
                        " | ".join([", ".join(str(row["version"]) for row in rows),
                                    ", ".join(f"{row['f1'] * 100:.2f}" for row in rows)]))
            print(f"| {15 + task} | S{strategy} | {epochs} | {version} | {score:.2f} | {observed} |")

    print("\n## Reading the evidence\n")
    print("- D10. In Task 1, S2 evaluates the dev-best v33 and v41. S1 evaluates v53 at both epoch counts. "
          "The logged S1 E=5 and S2 E=5 F1 values round to 46.58 and 49.98, "
          "one hundredth of a point above the printed values.")
    first = {e: next(row["f1"] for row in logs[1, 1, e, "dev"] if row["version"] == 1) for e in (1, 5)}
    print("- D11. The initial baseline serializes fields by position in `baseline/utils.py:18–28`. "
          "The stream renames, reorders and serializes fields in `system/experiments/utils.py:31–87` "
          "and `system/experiments/train_to_mongo.py:18–34`. "
          f"S1 v1 dev F1 is {first[1]:.3f} at E=1 and {first[5]:.3f} at E=5. "
          "The logs alone cannot isolate the effect of the template change.")
    print("- D12. The S3 query in `system/processor/online_training_3.py:53–58` uses "
          "`_id > last_processed_id_1` when a stored offset exists and an empty filter when the offset is 0. "
          "A fresh stream starts with an empty filter and reads from its first record.")
    print("- D13. In `system/processor/model_2n.py:665–710`, the ACSA loop replaces predictions and ground truth "
          "at each batch, then averages accuracy across four aspects. The pooled minimum N of 56 "
          "is consistent with 14 posts across four aspects.")
    print("- D14. In `baseline/models.py:75–82,103–113`, the LSTM receives a two-dimensional embedding tensor. "
          "Run `python scripts/upstream_evidence.py --lstm-check` with PyTorch installed to check batch coupling.")
    print("- D15. Table 16 reports both E=1 and E=5. The paper emphasizes the Task 1 result of 52.62 "
          "at E=1 on p. 19. The logged S2 test versions agree with the dev-best versions.")
    print("- D16. The Task 1 offline rows in Tables 12 and 16 share accuracy, precision and recall "
          "(56.14, 58.98, 53.90). Their Macro F1 values are 56.32 and 53.64, respectively.")


def check_lstm() -> None:
    import torch

    torch.manual_seed(0)
    layer = torch.nn.LSTM(768, 128, batch_first=True).eval()
    inputs = torch.randn(3, 768)
    changed = inputs.clone()
    changed[0].add_(1)
    with torch.inference_mode():
        before, after = layer(inputs)[0], layer(changed)[0]
        batched_before, batched_after = layer(inputs[:, None, :])[0], layer(changed[:, None, :])[0]
    mixes = not torch.allclose(before[1], after[1])
    batched_mixes = not torch.allclose(batched_before[1], batched_after[1])
    print(f"\nD14 check (PyTorch {torch.__version__}, CPU, seed 0): "
          f"changing post 0 changes post 1 with shape `(B, 768)`: **{mixes}**. "
          f"With shape `(B, 1, 768)`: **{batched_mixes}**.")
    if not mixes or batched_mixes:
        raise SystemExit("D14 check returned an unexpected result")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, help="read a local checkout at the pinned revision")
    parser.add_argument("--lstm-check", action="store_true", help="also run the D14 check with PyTorch")
    args = parser.parse_args()
    if args.checkout:
        found = subprocess.check_output(["git", "-C", str(args.checkout), "rev-parse", "HEAD"], text=True).strip()
        if found != REVISION:
            parser.error(f"the checkout must be at {REVISION}")
    keys = [
        (task, strategy, epochs, split)
        for task, strategy, epochs, split in itertools.product((1, 2), (1, 2, 3), (1, 5), ("dev", "test"))
        if (task, strategy) != (1, 3)
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        logs = dict(pool.map(lambda key: load_log(key, args.checkout), keys))
    print_evidence(logs)
    if args.lstm_check:
        check_lstm()


if __name__ == "__main__":
    main()
