# Code walkthrough (assignment section 3.3.2)

Each module is explained by the person who wrote it: execution flow, inputs/outputs, key parameters, how intermediate outputs and predictions are produced. Written in English so it can go straight into the report. Tracked in issue #21.

## Overall flow (Phước)

## Interface contracts: `contracts.py` (Phước)

## ViReCAX data and stream split: `data/virecax.py`, `data/stream.py` (Đạt)

## EMSCAD: `data/emscad.py` (Đạt)

## Dummy learner: `learners/dummy.py` (Phúc)

## Transformer learner: `learners/transformer.py` (Khang)

## Strategies S1–S3: `strategies/s1_s3.py` (Phúc)

## Replay buffer: `strategies/replay.py` (Phúc)

## EMA: `strategies/ema.py` (Phước)

## Evaluation and reporting: `eval/` (Hiệp)

**Flow.** `eval/report.py` reads every `runs/<run_id>/` (`config.yaml`, `versions.csv`, `probs/{dev,test}_v<k>.npy`) and never trains anything. It first refuses the whole report if a run's `manifest_sha256` differs from the SHA-256 of the current `manifests/<ds>.json`. Runs are grouped by dataset and configuration name (`name` in the config, otherwise `<strategy>[_e<batch_epochs>][_<variant>]`, plus `_dummy` when `learner: dummy` so a dummy run never shares a name with a real run of the same strategy; names may contain dots, e.g. `ema_e5_a0.7`, and fact keys are split from both ends) and then by seed. For each group and split it computes the metrics of the *serving model*, aggregates over seeds (mean and std with `ddof=0`), runs the paired bootstrap for each pair of configurations, and writes `reports/tables/*.csv|md`, `reports/figures/*.png` and `reports/facts.yaml`.

**Serving model** (`metrics.serving_versions`). At version k, S1 and EMA serve candidate k. S2, S3 and replay serve the latest version with `accepted=1` that is `<= k`; v0 is always accepted. The figure shows both the candidate F1 and the serving F1 per version. Because the serving F1 is the candidate F1 looked up at the serving index, no probabilities are loaded twice.

**Metrics** (`eval/metrics.py`). `scores` gives accuracy, macro precision/recall/F1 (`sklearn` `average="macro"`, as in the paper) and per-class F1. `binary_extra` (2-class EMSCAD only) adds F1 of class 1 (FAKE) and PR-AUC. `ece` uses 15 equal-width bins on the confidence of the predicted class, weighted by bin size (Guo et al. 2017). `oscillation` is `np.std(np.diff(f1_serving), ddof=0)` over v0..v52. Mean F1 over time is the mean serving F1. The oracle gap is the best candidate test F1 over all versions minus the final serving model's test F1.

**Paired bootstrap** (`paired_bootstrap`). B = 10,000, resampling evaluation indices with replacement. The same indices are used for both systems and for all three seeds; the statistic is the mean over seeds of `F1_A - F1_B`; the interval is the 2.5–97.5 percentile with `default_rng(0)`. `mean` in `facts.yaml` is the observed difference on the full set. A CI that contains 0 must be reported as "no evidence of a difference".

**Test lock.** Without `--unlock-test` the code never opens `test_labels.parquet` (a test monkeypatches file access to fail if it is). `read_test_labels` is the only place that opens it. `--unlock-test --dataset <ds>` appends `ts, dataset, commit, labels_sha256, runs, reason` to `reports/test_unlock.log`. A second unlock of the same dataset without `--reason` exits with an error. A plain run afterwards keeps the existing test entries of unlocked datasets in `facts.yaml`.

**`facts.yaml` schema.** `_meta: {generated_at, commit, unlocked}`; `<ds>.<config>.<split>.<metric>: {mean, std, n_seeds, runs}`; `<ds>.<A>_vs_<B>.<split>.diff_macro_f1: {mean, ci_low, ci_high, B, runs_a, runs_b}`. It is generated, never edited by hand. Numbers from outside `runs/` go to `reports/facts_manual.yaml`, each with a `source`.

**`eval/check_numbers.py`.** Extracts text with `pypdf`, finds every decimal number, and compares it with the values in `facts.yaml` and `facts_manual.yaml`: a number matches, sign included, if it equals `round(value*100, 2)`, `round(value, 4)` or `round(value, 2)` (so `0.0123` does not match `-0.0123`). Everything else goes to `unsourced` in the JSON output (exit code 1). Section/figure/table numbers, DOIs and version strings are ignored.

**Final tables and figures (`eval/final_tables.py`, issue #16).** `report.generate` calls it for every dataset and split. It writes `reports/tables/main_<ds>_<split>.{csv,md}` (rows: offline 20% (v0), offline 100%, S1/S2/S3 × E ∈ {1, 5}, replay, EMA; columns: Macro F1, Acc, P, R, oscillation, mean F1 over time, seconds per update; EMSCAD adds F1 FAKE and PR-AUC), `diag_<ds>_<split>` (oracle gap, ECE), `ablation_<ds>_dev` (replay buffer size, EMA alpha; dev only), `repro_virecax_test` (Table 16 of the paper next to our numbers, from `reports/paper_table16.yaml`) and `main_<ds>_<split>_f1_seed0.png` (serving-model and candidate F1 per version, seed 0). The "offline 20%" row is version 0 of the S1 runs (every online strategy shares the same initial training), stored as the pseudo-configuration `offline20`. "Seconds per update" is the mean `train_sec` over versions ≥ 1; rows without updates show "–". The chosen replay size and alpha are listed per dataset in `reports/final_choice.yaml`; without it, the dev tables show every candidate with a warning, and `--unlock-test` stops with an error before logging the unlock. The paired-bootstrap difference table comes from the registered pairs in `reports/comparisons.yaml`.
