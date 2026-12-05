# CSC14005 Lab 03: Online learning on ViReCAX

Reproduction and improvement of the online-learning strategies (S1, S2, S3) from:

> V.-Q. H. Nguyen, B.-K. P. Truong, A. H. Tran, D. T. Pham, S. T. Luu, T.-H. Do. *Abnormal job postings detection with explanation on Vietnamese job hunter platforms.* Neural Computing and Applications 38:445, 2026. DOI: [10.1007/s00521-026-12153-5](https://doi.org/10.1007/s00521-026-12153-5). Original code: <https://github.com/quocnguyenx43/ViReCAX>

Direction: **Option 1, practical application.** We rewrite the stream simulation in plain Python (the original runs on Kafka/MongoDB), reproduce S1–S3 with DistilBERT-CNN, evaluate on a second dataset (EMSCAD), and build a moderation-queue application that ranks incoming posts by risk, takes moderator labels, and updates the model online with S2.

> Status: submission version. Private download links are not in this repository; they are in `links.txt` of the submission zip.

## Setup

Run these commands from the repository root. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first (for example `pip install uv`). Set `PYTHONPATH` in each new shell before running the module commands below (PowerShell: `$env:PYTHONPATH = "src"`).

Command blocks are written for Bash. In PowerShell, activate the venv and set `PYTHONPATH` once, then run `python ...` wherever a block says `.venv/bin/python` or `PYTHONPATH=src .venv/bin/python`. Blocks with a loop or a heredoc (`<<'PY'`) need Bash (on Windows: Git Bash).

On Windows, a clone made before `.gitattributes` pinned `manifests/*.json` to LF may still hold CRLF copies, which the report refuses. Restore them once with `rm manifests/*.json` followed by `git checkout -- manifests`.

```bash
uv venv --python 3.12
source .venv/bin/activate   # Windows (PowerShell): .venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
export PYTHONPATH=src
python -m pytest -q
```

To compute embeddings locally, also install the GPU dependencies with `uv pip install -r requirements-gpu.txt`.

## Data

| Dataset | Access | Location after preparation |
|---|---|---|
| ViReCAX | Not redistributable. Request it from the authors (User Agreement in the original repo). For grading, a copy is shared privately with the teaching assistant; the link is in `links.txt` of the submission zip. | `data/virecax/` |
| EMSCAD | Public: [Kaggle (Real / Fake Job Posting Prediction)](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) · CC0: Public Domain (University of the Aegean, Vidros et al., 2017) | `data/emscad/` |

Test labels are stored separately in `data/<ds>/test_labels.parquet` and are read only by `python -m lab03.eval.report --unlock-test`.

Both ViReCAX and EMSCAD preparation pipelines are implemented below.

### ViReCAX original splits (issue #3)

Run from the repository root with Python 3.12. Skip the first two commands if you already did **Setup** (`uv venv` fails when `.venv` exists):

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

## Layout

```
src/lab03/
  contracts.py        data format, Stream, Learner protocol, RunLogger (shared interfaces)
  embed.py            embedding cache for the frozen encoder (GPU)
  data/               virecax.py, emscad.py, stream.py (20% init + 80% stream), manifest.py
  learners/           dummy.py (TF-IDF + SGD, CPU), transformer.py (DistilBERT-CNN),
                      encoder.py (posts outside the cache)
  strategies/         offline.py, s1_s3.py; run_strategy() registry
  eval/               metrics.py, report.py (tables, figures, reports/facts.yaml),
                      final_tables.py (final tables, test unlock), app_claims.py (C1, C2 tables),
                      triage.py (C2), check_numbers.py, errors.py (error analysis)
  app/                service.py (AppService contract), fake.py (deterministic fake service),
                      moderation.py + ui.py (Gradio app), checkpoint.py (v0 checkpoint loader)
  run.py              python -m lab03.run configs/<file>.yaml --seed <k>
configs/              one YAML per experiment, committed before running
streams/              stream splits (ids only)
runs/<run_id>/        config.yaml, versions.csv, probs/{dev,test}_v<k>.npy
reports/registry.csv  hypotheses registered before each run
scripts/              check_submission.py, upstream_evidence.py
docs/code_walkthrough.md
```

## Data preparation and embedding cache

Prepare the splits as described in the **Data** section above (ViReCAX: `python -m lab03.data.virecax --raw-dir <authorized copy>`; EMSCAD: `python -m lab03.data.emscad --raw-path data/raw_emscad/fake_job_postings.csv`), then build the streams and the embedding cache. These commands overwrite `manifests/<ds>.json`. If you work from the submission zip (`code/` has no `.git`), copy the two original manifests aside first, from inside `code/`; you need them to run the report (see **Reproducing the results**):

```bash
mkdir -p ../manifests-orig
cp manifests/virecax.json manifests/emscad.json ../manifests-orig/
```


```bash
# 20% initial set + 52 batches of 128, seeds 0, 1, 2 (writes streams/<ds>_seed<k>.json):
python -m lab03.data.stream --dataset virecax --batch-size 128 --seeds 0 1 2
python -m lab03.data.stream --dataset emscad  --batch-size 128 --seeds 0 1 2
# Embedding cache for the frozen encoder (GPU; Kaggle notebook: notebooks/embed_gpu.ipynb):
python -m lab03.embed --dataset virecax --backbone distilbert-base-multilingual-cased --out cache/
python -m lab03.embed --dataset emscad  --backbone distilbert-base-multilingual-cased --out cache/
```

The cache is large and is not in the repository or the submission zip. Either download `cache/` from the team's private Kaggle Dataset [`dphuoc08/lab03-data`](https://www.kaggle.com/datasets/dphuoc08/lab03-data) (access is granted by the team; it also holds the prepared `data/` without test labels), or recompute it with the commands above (`requirements-gpu.txt`). With the [Kaggle CLI](https://github.com/Kaggle/kaggle-api) and an API token, run this from the repository root (inside `code/` for the zip) so that `data/` and `cache/` land there:

```bash
kaggle datasets download dphuoc08/lab03-data -p . --unzip
```

A downloaded cache must match `npy_sha256` in `manifests/cache_<ds>_<backbone>.json`.

## Run one experiment

```bash
python -m lab03.run configs/virecax/s1_e1_dummy.yaml --seed 0     # writes runs/<run_id>/
```

One YAML per experiment in `configs/`, committed before the run (see `configs/example.yaml` for every key). Every run directory holds `config.yaml`, `versions.csv`, `meta.yaml` and `probs/`. Configurations, one file per `configs/<dataset>/<name>.yaml`:

| Name pattern | Strategy | Feeds |
|---|---|---|
| `offline` | offline 100% | main table |
| `s1_e{1,5}`, `s2_e{1,5}`, `s3_e{1,5}` | S1, S2, S3 with E epochs per batch | main table, Table 16 reproduction, claims C1 and C2 (S2 at E*) |

The `*_dummy` variants use the TF-IDF + SGD stand-in model for CPU smoke tests only. The "Offline 20%" row of the main table is version 0 of the S1 runs and needs no separate run.

## Reproducing the results

Tables and figures are generated from `runs/` and the inputs below; nothing here trains a model. The default command recomputes the **dev** numbers and keeps the published **test** numbers already in `reports/facts.yaml`; it does not recompute them. The submission zip does **not** contain `runs/` (the checker forbids `*.csv` outside `reports/registry.csv` and `reports/tables/errors_*.csv`).

**What the zip contains (#26, step 2).** Export `code/` from the submission tag. Keep `reports/registry.csv` and the aggregate error-analysis tables `reports/tables/errors_*.csv`. Exclude `runs/`, all PDFs in the code tree, and all other CSVs. The figure sources stay in `code/`.

```bash
ref=v1.0-submit
excludes=(':(top,exclude)runs/' ':(top,exclude,glob)**/*.pdf')
while IFS= read -r -d '' path; do
  if [[ "$path" == *.csv && "$path" != reports/registry.csv &&
        ! "$path" =~ ^reports/tables/errors_[^/]+\.csv$ ]]; then
    excludes+=(":(top,exclude,literal)$path")
  fi
done < <(git ls-tree -rz --name-only "$ref")
git archive --format=tar --prefix=code/ "$ref" -- . "${excludes[@]}"
```

Run this block with Bash. The 16 error-analysis CSVs (8 dev, 8 test) contain aggregate counts cited in Section V-D. Run `scripts/check_submission.py` on the final zip. The other dev tables are regenerated with `lab03.eval.report` and `lab03.eval.errors`. The tag `v1.0-submit` is created at the code freeze; to try the block before that, set `ref=HEAD`.

**Where to get `runs/`.** A clone of the GitHub repository already contains `runs/`. For the submission zip, the final `runs/` directory is one compressed file in the Drive folder shared with the teaching assistant (ViReCAX folder). The link and the SHA-256 of the file are in `links.txt`. Unpack the compressed `runs/` file at the repository root so that `runs/<run_id>/` exists, and compare the SHA-256 before use. The Kaggle Dataset `lab03-data` holds `data/` and `cache/` only, not `runs/`.

**Other inputs of `lab03.eval.report`.**

- `manifests/virecax.json` and `manifests/emscad.json`: the report refuses a run whose manifest hash differs from the current one.
- Dev labels: `data/<ds>/dev.parquet` of **both** datasets (the report processes every dataset that has runs, so one alone is not enough). They come from the data preparation in the **Data** section (ViReCAX needs the authorized copy) or from `lab03-data`.
- `streams/<ds>_seed{0,1,2}.json` plus `reports/comparisons.yaml` and `reports/paper_table16.yaml` once #16 adds them (committed, not generated).
- Test labels `data/<ds>/test_labels.parquet` are not needed: they are read only by the team's unlock step below, and `lab03-data` does not contain them.

**If you prepared the data yourself, restore the committed manifests.** The preparation commands rewrite `manifests/<ds>.json` (at least `lab_commit`), so its hash no longer matches the one recorded in the runs and the report refuses them. Restore the original manifests in one of two ways.

In a clone of the GitHub repository:

```bash
git restore manifests/virecax.json manifests/emscad.json
```

In `code/` from the submission zip (`git restore` does not work there, there is no `.git`), from inside `code/`, copy back the files you saved before preparing the data:

```bash
cp ../manifests-orig/virecax.json ../manifests-orig/emscad.json manifests/
```

If you did not save them, extract `code/manifests/virecax.json` and `code/manifests/emscad.json` from the submission zip again and put them in `code/manifests/`.

Then check your files against the restored manifests:

```bash
python - <<'PY'
import hashlib, json, pathlib
for ds in ("virecax", "emscad"):
    files = json.loads(pathlib.Path(f"manifests/{ds}.json").read_text(encoding="utf-8"))["files"]
    for name, meta in files.items():
        if not name.startswith(("data/", "streams/")) or "test_labels" in name:
            continue
        path = pathlib.Path(name)
        if not path.exists():
            print("MISSING", name)
            continue
        same = hashlib.sha256(path.read_bytes()).hexdigest() == meta["sha256"]
        print("OK     " if same else "DIFF   ", name)
PY
```

Every line of a dataset you report on must say `OK`. `DIFF` means your file is not the one the runs used (another source file, row order or library version): do not report from it.

**Default command (dev only, no test labels):**

```bash
python -m lab03.eval.report                                    # dev tables, figures, reports/facts.yaml
python -m lab03.eval.check_numbers --pdf report.pdf --facts reports/facts.yaml --manual reports/facts_manual.yaml --out numbers.json
python scripts/check_submission.py --zip "[GroupNN].zip" --pdf report.pdf --video demo.mp4 --group-id NN --out check.json
```

### Test unlock (internal team procedure, already run)

Reproducing from the submission does **not** include this step. The team ran it once per dataset (EMSCAD in PR #125 for #19, ViReCAX in PR #129 for #16); `reports/test_unlock.log` records both, and the published test results come from those runs. Because the log already has a line for each dataset, the commands below are refused without `--reason`, and every new unlock is appended to the log. They are listed for the record. On current `main` the ViReCAX command would also score the 18 ViSoBERT-LSTM runs added by #128; the published test tables correspond to the runs listed in `reports/test_unlock.log`.

```bash
python -m lab03.eval.report --unlock-test --dataset emscad     # run once, PR #125 (#19)
python -m lab03.eval.report --unlock-test --dataset virecax    # run once, PR #129 (#16)
```
| Report item | Command | Output |
|---|---|---|
| Main table (offline 20%, offline 100%, S1-S3 x E) | `python -m lab03.eval.report` | `reports/tables/main_<ds>_<split>.{csv,md}` |
| Paired-bootstrap differences | same command; pairs from `reports/comparisons.yaml` | `reports/tables/<ds>_<split>_comparisons.{csv,md}` |
| Oracle gap | same command | `reports/tables/diag_<ds>_<split>.{csv,md}` |
| Table 16 reproduction | published test table from the ViReCAX unlock in PR #129 (the default command does not rewrite it); paper numbers from `reports/paper_table16.yaml` | `reports/tables/repro_virecax_test.md` (the CSV copy is in a clone of the repository) |
| F1-by-version figure (seed 0) | same command | `reports/figures/main_<ds>_<split>_f1_seed0.png` |
| Claim C1: update time and Macro F1, S2 at E* vs offline 100% | same command (E* chosen on dev; needs the S2 and offline 100% runs) | `reports/tables/c1_<ds>_<split>.{csv,md}` |
| Claim C2: recall of abnormal posts in the top 10/20/30% of the queue, risk order vs simulated arrival order | same command | `reports/tables/c2_<ds>_<split>.{csv,md}`, `reports/figures/c2_<ds>_<split>.png` |
| Error analysis: confusion matrices, error types, length groups, masked examples | `python -m lab03.eval.errors --dataset <ds> --config s2@E* --split dev` | `reports/tables/errors_*`, `reports/figures/errors_cm_*.png`; examples stay in `reports/examples_local/` (not packaged) |
| Claim C3: services, startup time, peak RAM, latency of the app | measured by hand with the real backend on 2026-12-03 (#69); method and tables in section 3 of `docs/app_e2e_test.md` | `reports/app_e2e_c3.json`, section 3 of `docs/app_e2e_test.md` |
| Every number quoted in the report | `reports/facts.yaml` (generated, never edited) | `reports/facts.yaml` |

The one-command rows assume the base evaluation from #5, the final-table code from #16, and the runs of #17, #18, #19 are in the repository. Test-split tables are written only by the unlock step: the default command does not write or recompute them (a clone already has the committed ones; the zip keeps their Markdown copies, the error-analysis CSVs and the numbers in `reports/facts.yaml`).


### Seeds, hardware, run time

Seeds 0, 1, 2 for every configuration.

**Hardware.** All 75 non-dummy runs trained on CPU on Linux x86_64 with Python 3.13.18 and torch 2.11.0+cpu (`runs/*/meta.yaml`). Where `meta.yaml` records the processor, it is an Intel Xeon @ 2.20GHz with 4 CPUs; the other runs do not record it. RAM is not recorded. These times do not include computing the embedding cache (the GPU step in **Data preparation and embedding cache**).

**Training time per run**, in minutes: the sum of `train_sec` over all rows of `versions.csv`, mean over the 3 seeds (evaluation and data loading are not included).

| Configuration (`runs/`) | ViReCAX E=1 | ViReCAX E=5 | EMSCAD E=1 | EMSCAD E=5 |
|---|---|---|---|---|
| S1, DistilBERT-CNN | 5.6 | 9.3 | 5.2 | 8.0 |
| S2, DistilBERT-CNN | 5.5 | 9.0 | 5.4 | 8.4 |
| S3, DistilBERT-CNN | 6.3 | 12.8 | 7.4 | 13.8 |
| S1, ViSoBERT-LSTM | 0.3 | 0.4 | - | - |
| S2, ViSoBERT-LSTM | 0.2 | 0.4 | - | - |
| S3, ViSoBERT-LSTM | 0.3 | 0.6 | - | - |

Offline 100% (one training run, no E column): 17.4 (ViReCAX) and 15.3 (EMSCAD). The separate timing runs used for claim C1 are listed in the C1 tables, not here.

## Run the app

A local Gradio app for moderators: score a posting typed into the ViReCAX field form (or a CSV of postings),
confirm or correct labels in risk order, and let every batch of 128 new labels trigger an S2 update that is
served only if its dev Macro F1 is strictly higher. The Versions tab lists versions and rolls back manually.

```bash
uv pip install -r requirements.txt -r requirements-app.txt
python -m lab03.app.ui --fake --threshold 4          # fake backend (#66), every page says FAKE BACKEND
python -m lab03.app.ui --checkpoint PATH             # real backend (#67) with the v0 checkpoint (#73)
```

Open <http://127.0.0.1:7860>. `--threshold` exists only for the fake so a demo reaches an update after a few
labels; the real backend always uses batches of 128. Real mode stops with an error if the checkpoint is missing
or the backend is not installed; it never falls back to the fake. Fake scores and F1 values are synthetic and
never go into the report. A CSV for "Score many postings" uses the raw field names of ViReCAX (`title`, `body`,
…; `title` and `body` required) and an optional `post_id`. The 8 demo postings are invented, not taken from
ViReCAX. Every posting goes through `virecax.build_text`, the template used to build the training data (K5).

- **Serving configuration:** S2 with the E chosen on dev (`_meta.e_star` in `reports/facts.yaml`).
- **Requirements:** measured in #69 on a 4-CPU Kaggle kernel (`docs/app_e2e_test.md`, section 3): peak RAM of the backend process 1780.5 MB including one update, app start about 9 to 10 s once the model is downloaded.
- **Local only:** the app runs on the user's machine; nothing is uploaded.
- **Data:** ViReCAX works only with a copy obtained from the authors. The public demo uses synthetic posts in the app's schema; EMSCAD only if the UI and backend support its labels and format.
- **Test labels:** the app never reads `test_labels.parquet`.

### Initial model (version 0)

The app starts from a CNN head trained on the 20% initial set. The weights are not in the repository or the zip (they are learned from restricted data): anyone with an authorized ViReCAX copy builds them locally. Needed first: `requirements-gpu.txt`, `data/virecax/`, and `cache/virecax_distilbert.npy` with its `.ids.json` (see **Data preparation and embedding cache**). CPU is enough for this step.

```bash
python -m lab03.app.checkpoint --config configs/virecax/app_v0.yaml --seed 0 --out checkpoints/virecax-distilbert-cnn-s0
python -m lab03.app.checkpoint --check checkpoints/virecax-distilbert-cnn-s0   # synthetic posting, prints PASS
```

The cache must match `npy_sha256` in `manifests/cache_virecax_distilbert.json`, otherwise nothing is created (`lab03.embed` writes both together). The checkpoint records the SHA-256 of the cache files and loads only with those same files; after recomputing the cache, create it again.

Pass the directory to the launcher as `--checkpoint checkpoints/virecax-distilbert-cnn-s0`. Scoring a new posting downloads the DistilBERT weights from Hugging Face the first time, so that run needs network access.

## Team

Lê Nho Duy Phước, Hiệp, Khang, Phúc, Đạt (CSC14005, HCMUS, 2026).
