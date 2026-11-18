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

ViReCAX preparation is implemented below; EMSCAD preparation remains TODO (L-I2).
Test labels are stored separately in `data/<ds>/test_labels.parquet`; training and
stream generation never read this file. Evaluation must use the unlock gate in issue #1.

### ViReCAX original splits (issue #3)

Run from the repository root with Python 3.12:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest -q tests/test_virecax.py tests/test_stream.py
.venv/bin/python -m pytest -q
```

Obtain the **original** train/dev/test splits through the authors' authorized
access process. Put those CSV files in a private directory as `train.csv`,
`dev.csv`, `test.csv` (UTF-8, header row). These filenames are our adapter's input
convention, not a verified claim about the restricted distribution's filenames.
Do not create new splits, combine them, or treat the public ten-row sample as the
full dataset. Quoted multiline CSV values are supported. No downloader is included.

```bash
PYTHONPATH=src .venv/bin/python -m lab03.data.virecax --raw-dir '/path/to/authorized-original-splits'
```

The reader accepts the public sample's English headers, or the corresponding
Vietnamese captions below, independently of input column order. Supplying both
aliases for one field is rejected. Field order follows `baseline/utils.py`:

| Caption | CSV header |
|---|---|
| tiêu đề | title |
| ngành nghề | job_type |
| mô tả | body |
| kinh nghiệm | experience |
| học vấn | education |
| bằng cấp | certification |
| quyền lợi | benefit |
| tên công ty | company_name |
| địa chỉ | location |
| số điện thoại | phone |
| người liên hệ | contact_name |
| số lượng tuyển | vacancy |
| hình thức hợp đồng | contact_type |
| hình thức trả lương | salary_type |
| lương tối thiểu | min_salary |
| lương tối đa | max_salary |
| giới tính | gender |
| năm sinh | birth_year (local alias) |
| tuổi | age (local alias) |
| tuổi thấp nhất | min_age |
| tuổi cao nhất | max_age |

`năm sinh` and `tuổi` do not occur in the public raw sample header; if absent,
their values are empty. Other feature columns and `label` are required. Empty
cells become empty strings, while literal `NA` is retained. Feature values are
lowercased, entities decoded, HTML and emoji removed, and whitespace collapsed.
Block HTML tags introduce spaces; inline tags preserve adjoining punctuation.
Script/style contents are removed. Emoji sequences (including skin tones, ZWJ,
flags and keycaps) are replaced with spaces using `emoji`, rather than deleting
whole Unicode ranges. Vietnamese accents, numbers, slashes, percent signs and
other punctuation remain, including `20h/1 tuần`. The classification text is
`[CLS] tiêu đề: … [SEP] … tuổi cao nhất: … [SEP]`. Captions and special tokens
are fixed; only values are lowercased. Labels, aspects, explanations, `pre_tasks`,
IDs and other metadata never enter the text.

String labels `clean/warning/seeding` are case-insensitive. Our output mapping
is `["CLEAN", "WARNING", "SEEDING"]` (indices 0,1,2). **The authors' numeric
label order has not been verified.** For numeric input labels 0/1/2, provide
`<raw-dir>/labels.json`: a list containing each of these three class names once,
in the source's numeric order, verified against the authorized distribution.
The reader converts that explicit mapping into our output order; it never guesses
numeric semantics or fits an encoder on test labels.

`recruitment_id` (public raw header), or `id`, is retained verbatim as a string,
including leading zeroes. Without either column, IDs are
`virecax:<split>:<zero-based-row-position>`, stable for unchanged input row order.
Empty, padded, duplicate or cross-split overlapping IDs, empty splits, invalid
labels, missing features and ambiguous/duplicate headers are rejected before
export starts. Generated positional IDs cannot detect source postings duplicated
across files; source membership still requires the authorized original splits.
No rows are dropped or reordered. The export writes:

- `data/virecax/{train,dev}.parquet`: `id,text,label`.
- `data/virecax/test.parquet`: `id,text` only.
- `data/virecax/test_labels.parquet`: `id,label`, in exactly test row order.
- `data/virecax/labels.json`: the output class-name list by index.

`Splits.load("virecax")` loads the exported splits without opening test labels.
Generation uses only training IDs and labels:

```bash
# Set N_BATCHES explicitly to the agreed positive integer before running.
PYTHONPATH=src .venv/bin/python -m lab03.data.stream --dataset virecax --n-batches "${N_BATCHES:?Set N_BATCHES explicitly; paper reproduction value is pending issue 7}" --seeds 0 1 2
```

This produces `streams/virecax_seed0.json`, `virecax_seed1.json`,
`virecax_seed2.json` via `Stream.save()`. `--n-batches` has no default: issue #7
has not supplied the reproduction value. Do not substitute a trigger batch size
or an arbitrary paper default. The initialization size is `floor(0.2 * N)`;
scikit-learn selects it with label stratification and integer `random_state=seed`.
NumPy's local `default_rng(seed)` shuffles the remainder, then `array_split`
creates exactly `n_batches` nonempty batches, with sizes differing by at most one
(larger batches first). There is no stratification within individual batches.
Every training ID appears exactly once across initialization and batches.
At least two examples per class and room for each class on both sides are
required; allocation that rounds out a rare class is rejected explicitly.
Seeds must be integers in `[0, 2**32)`; invalid fractions and batch counts fail.
Reproducibility requires the same input row order and dependency versions;
record the resolved versions with each real experiment.

### Provenance and limits

Upstream was checked on **2026-11-18**, default branch **master**:

- [baseline/utils.py](https://github.com/quocnguyenx43/ViReCAX/blob/master/baseline/utils.py):
  21 captions, classification token layout and exclusion of annotation fields.
- [Public sample header](https://github.com/quocnguyenx43/ViReCAX/blob/master/data-sample/train_sample_10.csv):
  English raw feature names, `recruitment_id` and textual labels. No sample posting
  text is copied into this repository or its tests.
- [system/client_handler/preprocess.py](https://github.com/quocnguyenx43/ViReCAX/blob/master/system/client_handler/preprocess.py):
  HTML stripping and entity decoding. Lowercasing and emoji removal follow issue
  #3; these inspected functions do not establish every offline preprocessing step.
- [Upstream README](https://github.com/quocnguyenx43/ViReCAX/blob/master/README.md):
  signed User Agreement required for full-data access. The code's MIT license
  does not establish permission to redistribute the dataset.

An immutable upstream commit, the public loader and the restricted distribution's
schema could not be retrieved in this environment. The supported adapter layout above is
explicit; check it against the authorized delivery before claiming reproduction.
Compared with upstream, we select features by names instead of dataframe order,
use empty values for missing cells/absent optional age fields, and use a standard
library HTML parser with block spacing and script/style removal. These are local
normalization choices, not claims of byte-identical upstream preprocessing.

Issue #3 explicitly establishes that this paper-specific pipeline differs from
project P0 and must not import ViJobGuard code; this implementation is independent.
Other P0 details are unavailable, so no further differences are asserted.
Tests use only invented data in temporary directories. **No real ViReCAX parquet
or stream files have been generated, and Table 16 has not been reproduced.**
Real export is blocked on authorized original files; reproduction streams also
depend on the agreed `n_batches` from #7. These are data/experiment dependencies,
not blockers for implementing and synthetically verifying the adapter.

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
