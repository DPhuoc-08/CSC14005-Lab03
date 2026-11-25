# CSC14005 Lab 03: Online learning on ViReCAX

Reproduction and improvement of the online-learning strategies (S1, S2, S3) from:

> V.-Q. H. Nguyen, B.-K. P. Truong, A. H. Tran, D. T. Pham, S. T. Luu, T.-H. Do. *Abnormal job postings detection with explanation on Vietnamese job hunter platforms.* Neural Computing and Applications 38:445, 2026. DOI: [10.1007/s00521-026-12153-5](https://doi.org/10.1007/s00521-026-12153-5). Original code: <https://github.com/quocnguyenx43/ViReCAX>

Direction: **Option 2, model improvement.** We rewrite the stream simulation in plain Python (the original runs on Kafka/MongoDB), reproduce S1–S3 with DistilBERT-CNN, evaluate on a second dataset (EMSCAD), and compare two improvements (replay buffer, EMA weight averaging) under the same splits and seeds.

> Status: in progress. Sections marked *TODO* are filled in as the tasks land.

## Setup

Run these commands from the repository root. Set `PYTHONPATH` in each new shell before running the module commands below (PowerShell: `$env:PYTHONPATH = "src"`).

```bash
uv venv --python 3.12 && source .venv/bin/activate      # or: python3.12 -m venv .venv
pip install -r requirements.txt                          # CPU: tests, dummy learner, evaluation
pip install -r requirements-gpu.txt                      # GPU runs (Kaggle already ships torch)
export PYTHONPATH=src
pytest -q
```

## Data

| Dataset | Access | Location after preparation |
|---|---|---|
| ViReCAX | Not redistributable. Request it from the authors (User Agreement in the original repo). For grading, a copy is shared privately with the teaching assistant: *TODO link* | `data/virecax/` |
| EMSCAD | Public (CC0): [Kaggle, Real / Fake Job Posting Prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction), file `fake_job_postings.csv` | `data/emscad/` |

Test labels are stored separately in `data/<ds>/test_labels.parquet` and are read only by `python -m lab03.eval.report --unlock-test`.

## Layout

```
src/lab03/
  contracts.py        data format, Stream, Learner protocol, RunLogger (shared interfaces)
  data/               virecax.py, emscad.py, stream.py (20% init + 80% stream)
  learners/           dummy.py (TF-IDF + SGD, CPU), transformer.py (DistilBERT-CNN)
  strategies/         s1_s3.py, replay.py, ema.py; run_strategy() registry
  eval/               metrics.py, report.py (tables, figures, reports/facts.yaml)
  run.py              python -m lab03.run configs/<file>.yaml --seed <k>
configs/              one YAML per experiment, committed before running
streams/              stream splits (ids only)
runs/<run_id>/        config.yaml, versions.csv, probs/{dev,test}_v<k>.npy
reports/registry.csv  hypotheses registered before each run
docs/code_walkthrough.md
```

## Data preparation and embedding cache

```bash
# ViReCAX: put the authors' original train.csv, dev.csv, test.csv in a private directory.
python -m lab03.data.virecax --raw-dir /path/to/authorized-original-splits
python -m lab03.data.emscad  --raw-path data/raw_emscad/fake_job_postings.csv
# 20% initial set + 52 batches of 128, seeds 0, 1, 2 (writes streams/<ds>_seed<k>.json):
python -m lab03.data.stream --dataset virecax --batch-size 128 --seeds 0 1 2
python -m lab03.data.stream --dataset emscad  --batch-size 128 --seeds 0 1 2
# Embedding cache for the frozen encoder (GPU; Kaggle notebook: notebooks/embed_gpu.ipynb):
python -m lab03.embed --dataset virecax --backbone distilbert-base-multilingual-cased --out cache/
python -m lab03.embed --dataset emscad  --backbone distilbert-base-multilingual-cased --out cache/
```

The cache is large and is not in the repository or the submission zip. Either download the private Kaggle Dataset (*TODO link*) into `cache/`, or recompute it with the commands above (`requirements-gpu.txt`).

## Run one experiment

```bash
python -m lab03.run configs/virecax/s1_e1_dummy.yaml --seed 0     # writes runs/<run_id>/
```

One YAML per experiment in `configs/`, committed before the run (see `configs/example.yaml` for every key). Every run directory holds `config.yaml`, `versions.csv`, `meta.yaml` and `probs/`. Configurations, one file per `configs/<dataset>/<name>.yaml`:

| Name pattern | Strategy | Feeds |
|---|---|---|
| `offline` | offline 100% | main table |
| `s1_e{1,5}`, `s2_e{1,5}`, `s3_e{1,5}` | S1, S2, S3 with E epochs per batch | main table, Table 16 reproduction |
| `replay_e{1,5}_c<C>` | S2 with a replay buffer of C examples | main table, ablation |
| `ema_e{1,5}_a<alpha>` | EMA of weights as the serving model | main table, ablation |

The `*_dummy` variants use the TF-IDF + SGD stand-in model for CPU smoke tests only. The "Offline 20%" row of the main table is version 0 of the S1 runs and needs no separate run.

## Reproducing the results

Tables and figures are generated from `runs/` only; nothing here trains a model.

```bash
python -m lab03.eval.report                                    # dev tables, figures, reports/facts.yaml
python -m lab03.eval.report --unlock-test --dataset emscad     # test numbers; logged in reports/test_unlock.log
python -m lab03.eval.report --unlock-test --dataset virecax    # run once, at the final freeze (#16)
python -m lab03.eval.check_numbers --pdf report.pdf --facts reports/facts.yaml --out numbers.json
python scripts/check_submission.py --zip "[GroupNN].zip" --pdf report.pdf --video demo.mp4 --group-id NN --out check.json
```

| Report item | Command | Output |
|---|---|---|
| Main table (offline 20%, offline 100%, S1-S3 x E, replay, EMA) | `python -m lab03.eval.report` | `reports/tables/main_<ds>_<split>.{csv,md}` |
| Paired-bootstrap differences | same command; pairs from `reports/comparisons.yaml` | `reports/tables/<ds>_<split>_comparisons.{csv,md}` |
| Ablation (buffer size C, alpha), dev only | same command | `reports/tables/ablation_<ds>_dev.{csv,md}` |
| Oracle gap and ECE | same command | `reports/tables/diag_<ds>_<split>.{csv,md}` |
| Table 16 reproduction | same command after the ViReCAX unlock; paper numbers from `reports/paper_table16.yaml` | `reports/tables/repro_virecax_test.{csv,md}` |
| F1-by-version figure (seed 0) | same command | `reports/figures/main_<ds>_<split>_f1_seed0.png` |
| Every number quoted in the report | `reports/facts.yaml` (generated, never edited) | `reports/facts.yaml` |

The one-command rows assume the base evaluation from #5, the final-table code from #16, and the runs of #14, #15, #17, #18, #19 are in the repository. Test-split tables appear only after the unlock.

The test labels of each dataset may be unlocked once; a second unlock needs `--reason` and is recorded in `reports/test_unlock.log`.

### Seeds, hardware, run time

Seeds 0, 1, 2 for every configuration. *TODO: hardware (GPU model, CPU, RAM) and wall-clock time per configuration, taken from `runs/*/meta.yaml` after the final runs.*

## Team

Lê Nho Duy Phước, Hiệp, Khang, Phúc, Đạt (CSC14005, HCMUS, 2026).
