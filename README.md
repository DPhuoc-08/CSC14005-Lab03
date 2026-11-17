# CSC14005 Lab 03: Online learning on ViReCAX

Reproduction and improvement of the online-learning strategies (S1, S2, S3) from:

> V.-Q. H. Nguyen, B.-K. P. Truong, A. H. Tran, D. T. Pham, S. T. Luu, T.-H. Do. *Abnormal job postings detection with explanation on Vietnamese job hunter platforms.* Neural Computing and Applications 38:445, 2026. DOI: [10.1007/s00521-026-12153-5](https://doi.org/10.1007/s00521-026-12153-5). Original code: <https://github.com/quocnguyenx43/ViReCAX>

Direction: **Option 2, model improvement.** We rewrite the stream simulation in plain Python (the original runs on Kafka/MongoDB), reproduce S1–S3 with DistilBERT-CNN, evaluate on a second dataset (EMSCAD), and compare two improvements (replay buffer, EMA weight averaging) under the same splits and seeds.

> Status: scaffold. Sections marked *TODO* are filled in as the tasks land.

## Setup

```bash
uv venv --python 3.12 && source .venv/bin/activate      # or: python3.12 -m venv .venv
pip install -r requirements.txt                          # CPU: tests, dummy learner, evaluation
pip install -r requirements-gpu.txt                      # GPU runs (Kaggle already ships torch)
pytest -q
```

## Data

| Dataset | Access | Location after preparation |
|---|---|---|
| ViReCAX | Not redistributable. Request it from the authors (User Agreement in the original repo). For grading, a copy is shared privately with the teaching assistant: *TODO link* | `data/virecax/` |
| EMSCAD | Public: *TODO link* | `data/emscad/` |

Preparation commands: *TODO (L-I1, L-I2).* Test labels are stored separately in `data/<ds>/test_labels.parquet` and are read only by `python -m lab03.eval.report --unlock-test`.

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

## Reproducing the results

*TODO (L-R3):* one command per table and figure, seeds, hardware, and run time.

## Team

Lê Nho Duy Phước, Hiệp, Khang, Phúc, Đạt (CSC14005, HCMUS, 2026).
