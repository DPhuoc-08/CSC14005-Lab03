# CSC14005 Lab 03: Online learning on ViReCAX

Reproduction and improvement of the online-learning strategies (S1, S2, S3) from:

> V.-Q. H. Nguyen, B.-K. P. Truong, A. H. Tran, D. T. Pham, S. T. Luu, T.-H. Do. *Abnormal job postings detection with explanation on Vietnamese job hunter platforms.* Neural Computing and Applications 38:445, 2026. DOI: [10.1007/s00521-026-12153-5](https://doi.org/10.1007/s00521-026-12153-5). Original code: <https://github.com/quocnguyenx43/ViReCAX>

Direction: **Option 1, practical application.** We rewrite the stream simulation in plain Python (the original runs on Kafka/MongoDB), reproduce S1–S3 with DistilBERT-CNN, evaluate on a second dataset (EMSCAD), and build a moderation-queue application that ranks incoming posts by risk, takes moderator labels, and updates the model online with S2.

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
| EMSCAD | Public: [Kaggle (Real / Fake Job Posting Prediction)](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) · CC0: Public Domain (University of the Aegean, Vidros et al., 2017) | `data/emscad/` |

Both ViReCAX and EMSCAD preparation pipelines are implemented below.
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
cells become empty strings, while literal `NA` is retained. Feature values pass
through NFC → entity decoding and HTML removal → emoji removal → lowercasing
→ whitespace collapse, in that order.
Block HTML tags introduce spaces; inline tags preserve adjoining punctuation.
Script/style contents are removed, and HTML stripping also removes
angle-bracketed masked name placeholders such as `<XXX>` (matching BeautifulSoup
in upstream `system/client_handler/preprocess.py`). Emoji sequences (including skin tones, ZWJ,
flags and keycaps) are replaced with spaces using `emoji`, rather than deleting
whole Unicode ranges. Vietnamese accents, numbers, slashes, percent signs and
other punctuation remain, including `20h/1 tuần`. The classification text is
`[CLS] tiêu đề: … [SEP] … tuổi cao nhất: … [SEP]`. Captions and special tokens
are fixed; only values are lowercased. Labels, aspects, explanations, `pre_tasks`,
IDs and other metadata never enter the text.

String labels `clean/warning/seeding` are case-insensitive. Our output mapping
is `["CLEAN", "WARNING", "SEEDING"]` (indices 0, 1, 2), matching upstream
`baseline/functions.py:174` (`class_names = ['clean', 'warning', 'seeding']`).
The original CSVs use textual labels; if numeric input labels `0/1/2` are ever
supplied, the reader requires an explicit `<raw-dir>/labels.json` list containing
each of these three class names once in the source's numeric order and converts
that mapping into our canonical output order without guessing or fitting an
encoder on test labels.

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
PYTHONPATH=src .venv/bin/python -m lab03.data.stream --dataset virecax --batch-size 128 --seeds 0 1 2
```

This produces `streams/virecax_seed{0,1,2}.json` via `Stream.save()`.
`--batch-size` defaults to 128. The initialization size is `floor(0.2 * N)`;
scikit-learn selects it with label stratification and integer `random_state=seed`.
NumPy's local `default_rng(seed)` shuffles the remainder. The first
`floor(n_stream / batch_size)` complete batches are retained and the remaining
IDs discarded. There is no stratification within individual batches. Retained
IDs are unique and disjoint from initialization; zero complete batches are valid.
For 8,437 training rows this gives 1,687 init IDs, 52 batches of 128, and 94
discarded IDs, for each seed 0/1/2.
At least two examples per class and room for each class on both sides are
required; allocation that rounds out a rare class is rejected explicitly.
Seeds must be integers in `[0, 2**32)`; invalid fractions and batch sizes fail.
Reproducibility requires the same input row order and dependency versions;
record the resolved versions with each real experiment.

Both build and stream write `manifests/virecax.json`. It records `dataset`,
`upstream_commit` (`223137a`, supplied by issue #3), `lab_commit` (the current Git
HEAD, which does not include uncommitted changes, or `"unknown"` outside a Git
repository), `files`, `label_counts`, and
`stream` (`init`, `batch_size`, `n_batches`, `dropped`, `seeds`). Counts come from
the inputs. Build records all split label counts with string numeric label keys,
source CSV hashes, optional source label mapping, and exported file hashes.
File keys use `raw/<filename>` for private inputs and repository-relative names
for outputs. Each file has SHA-256 and `rows`: CSV/parquet records, label-name
entries for labels.json, or retained IDs (init plus batches) for stream JSON.

Build records default stream dimensions with `seeds: []`; it does not generate
streams. Stream preserves build provenance without opening test labels and adds
actual generated seeds and stream file metadata. Repeated runs accumulate seeds
for the same dimensions; changing batch size resets the recorded stream files
and seeds. Older files on disk are not claimed by that manifest. Rebuilding
resets provenance and generated-seed metadata. A train-only stream invocation
without a build manifest records only training provenance; use build first for
all split/source metadata. Changed training hashes require rebuilding first.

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

Issue #3 supplies upstream commit `223137a`; the restricted distribution's
schema and public loader have not been verified in this environment. The supported adapter layout above is
explicit; check it against the authorized delivery before claiming reproduction.
Upstream `baseline/utils.py:21-23` assigns field captions **by column position**,
so with 19 raw feature columns, `min_age` and `max_age` receive the `"năm sinh"`
and `"tuổi"` captions; selecting features **by column name** and leaving absent
`"năm sinh"`/`"tuổi"` empty is our deliberate deviation (**K2**). We also use
empty values for missing cells and a standard-library HTML parser with block
spacing and script/style removal. These are local normalization choices, not
claims of byte-identical upstream preprocessing.

Issue #3 explicitly establishes that this paper-specific pipeline differs from
project P0 and must not import ViJobGuard code; this implementation is independent.
Other P0 details are unavailable, so no further differences are asserted.
Tests use only invented data in temporary directories. Steps 4–5 of issue #3
require building from the authorized original CSVs and committing
`streams/virecax_seed{0,1,2}.json` and `manifests/virecax.json` (never parquet);
synthetic tests verify the pipeline before real CSV delivery and artifact
commits are added on this PR.

### EMSCAD preparation (issue #4)

- **Source:** [Kaggle — Real / Fake Job Posting Prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) (`fake_job_postings.csv`, originally University of the Aegean, Vidros et al., *Future Internet* 9(1):6, 2017).
- **License:** CC0: Public Domain (on Kaggle; original Aegean host `emscad.samos.aegean.gr` is offline, paper distributed under CC BY 4.0).

Place `fake_job_postings.csv` locally (ignored by Git) and run:

```bash
PYTHONPATH=src .venv/bin/python -m lab03.data.emscad --raw-path data/raw_emscad/fake_job_postings.csv
PYTHONPATH=src .venv/bin/python -m lab03.data.stream --dataset emscad --batch-size 128 --seeds 0 1 2
```

Preparation follows the ViReCAX contract:
1. Concatenate the 16 feature columns (`title`, `location`, `department`, `salary_range`, `company_profile`, `description`, `requirements`, `benefits`, `employment_type`, `required_experience`, `required_education`, `industry`, `function`, `telecommuting`, `has_company_logo`, `has_questions`) using lowercase space-separated captions (`[CLS] title: … [SEP] … has questions: … [SEP]`).
2. Normalize each cell with `virecax.preprocess_value`, preserving pre-masked `#URL_…#`, `#EMAIL_…#`, and `#PHONE_…#` tokens (they are not removed or stripped, and are lowercased to `#url_…#`, `#email_…#`, and `#phone_…#` along with all other text during `preprocess_value`). Empty binary cells stay `""`.
3. Deduplicate on exact preprocessed `text`: keep the first row of consistent-label groups and drop all rows of conflicting-label groups (`17,880` → `17,550` rows, `330` dropped, `0` conflicting groups).
4. Split 70/10/20 stratified (`seed=0`), then subsample `train` stratified to `8,437` rows (`seed=0`) to match ViReCAX training and stream dimensions (`1,687` init + `52 × 128` batches, `94` remainder dropped). IDs use `emscad:<job_id>`; labels map `REAL=0`, `FAKE=1` (`labels.json = ["REAL", "FAKE"]`).
5. Record provenance in `manifests/emscad.json` (including `source_url`, `license`, `dedup_dropped`) and streams in `streams/emscad_seed{0,1,2}.json`.

**Model adaptation (3 classes → 2 classes):** This PR provides `Splits.load("emscad").n_classes == 2` (`labels.json = ["REAL", "FAKE"]`) instead of ViReCAX's 3 classes (`["CLEAN", "WARNING", "SEEDING"]`). Per plan section 3 ("Riêng EMSCAD"), downstream learners (issue #8) will instantiate a 2-class output head (`C = 2`) with the same hyperparameters and stream dimensions as ViReCAX, and downstream evaluation (issue #5) will add binary `FAKE` F1 and PR-AUC alongside Macro F1.

## Moderation app (issue #68)

A local Gradio app for moderators: score a posting typed into the ViReCAX field form (or a CSV of postings),
confirm or correct labels in risk order, and let every batch of 128 new labels trigger an S2 update that is
served only if its dev Macro F1 is strictly higher. The Versions tab lists versions and rolls back manually.

```bash
pip install -r requirements.txt -r requirements-app.txt
python -m lab03.app.ui --fake --threshold 4          # fake backend (#66), every page says FAKE BACKEND
python -m lab03.app.ui --checkpoint PATH             # real backend (#67) with the v0 checkpoint (#73)
```

Open <http://127.0.0.1:7860>. `--threshold` exists only for the fake so a demo reaches an update after a few
labels; the real backend always uses batches of 128. Real mode stops with an error if the checkpoint is missing
or the backend is not installed; it never falls back to the fake. Fake scores and F1 values are synthetic and
never go into the report. A CSV for "Score many postings" uses the raw field names of ViReCAX (`title`, `body`,
…; `title` and `body` required) and an optional `post_id`. The 8 demo postings are invented, not taken from
ViReCAX. Every posting goes through `virecax.build_text`, the template used to build the training data (K5).

## Layout

```
src/lab03/
  contracts.py        data format, Stream, Learner protocol, RunLogger (shared interfaces)
  data/               virecax.py, emscad.py, stream.py (20% init + 80% stream)
  learners/           dummy.py (TF-IDF + SGD, CPU), transformer.py (DistilBERT-CNN)
  strategies/         offline.py, s1_s3.py; run_strategy() registry
  eval/               metrics.py, report.py (tables, figures, reports/facts.yaml)
  app/                service.py (AppService contract), fake.py, moderation.py + ui.py (Gradio app)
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
