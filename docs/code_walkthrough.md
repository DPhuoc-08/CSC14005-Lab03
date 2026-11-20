# Code walkthrough (assignment section 3.3.2)

Each module is explained by the person who wrote it: execution flow, inputs/outputs, key parameters, how intermediate outputs and predictions are produced. Written in English so it can go straight into the report. Tracked in issue #21.

## Overall flow (Phước)

## Interface contracts: `contracts.py` (Phước)

## ViReCAX data and stream split: `data/virecax.py`, `data/stream.py` (Đạt)

`virecax.build(raw_dir)` (CLI: `python -m lab03.data.virecax --raw-dir`) reads
`train.csv`, `dev.csv`, and `test.csv` from an authorized local delivery as
strings, preserving row order and leading zeroes in phone numbers and IDs.
Explicit English/Vietnamese column aliases select the 21 fields in the author's
`baseline/utils.py` order; optional birth-year/age fields are empty when absent,
and annotation fields or IDs never enter model text. `preprocess_value` applies
Unicode NFC, decodes entities, strips HTML, removes emoji sequences, lowercases
values, and collapses whitespace while preserving punctuation and Vietnamese
accents before adding fixed captions and `[CLS]`/`[SEP]` tokens. Output labels
use `CLEAN`/`WARNING`/`SEEDING` (`0`/`1`/`2`), requiring an explicit source
`labels.json` for numeric inputs. After validating schemas, labels, and
cross-split ID uniqueness, `build` exports train/dev (`id,text,label`),
unlabeled test (`id,text`), separated `test_labels.parquet`, and `labels.json`.
No model training or inference runs here; `Splits.load("virecax")` never opens
test labels.

`make_stream` (CLI: `python -m lab03.data.stream --dataset --batch-size --seeds`)
validates IDs, labels, seed, `init_frac`, and `batch_size` (default `128`).
Using scikit-learn stratified splitting (`random_state=seed`), it puts
`floor(init_frac * N)` rows into `init`, shuffles the rest with a local NumPy
`default_rng(seed)`, keeps `floor(n_stream / batch_size)` complete batches, and
drops the remainder (`8,437` train rows yield `1,687` init, `52 × 128` batches,
`94` dropped). `Stream.validate()` checks disjointness before saving
`streams/<dataset>_seed{0,1,2}.json`.

`data/manifest.py` records SHA-256 hashes, row counts, split label counts,
upstream commit `223137a` (for ViReCAX), `lab_commit` (current Git HEAD, falling
back to `"unknown"` outside a Git repository), and stream dimensions/seeds into
`manifests/<dataset>.json` without reopening test labels.

## EMSCAD: `data/emscad.py` (Đạt)

`emscad.build(raw_path, train_size=8437)` (invoked via `emscad.main` CLI with
`--raw-path` and `--train-size`) prepares the English EMSCAD benchmark using the
same `contracts.py` parquet layout as ViReCAX. `_read_raw` reads
`fake_job_postings.csv` as UTF-8 strings (handling multiline quoted descriptions
and preserving empty cells) and checks required headers (`job_id`, `fraudulent`,
and 16 feature columns). `_format_and_deduplicate` maps `job_id` to
`emscad:<job_id>`, parses binary labels (`REAL=0`, `FAKE=1`), and formats the 16
fields in fixed order using lowercase space-separated captions (`[CLS] title: …
[SEP] … has questions: … [SEP]`). Each cell is normalized with
`virecax.preprocess_value`, preserving pre-masked `#URL_…#`, `#EMAIL_…#`, and
`#PHONE_…#` tokens (they are not removed, and are lowercased to `#url_…#`,
`#email_…#`, and `#phone_…#` along with all other text during
`preprocess_value`) and leaving empty binary cells (`telecommuting`,
`has_company_logo`, `has_questions`) as empty strings. Exact-text duplicates
with identical labels keep the first occurrence, whereas any duplicate group
with conflicting labels is dropped completely.

Using `SPLIT_SEED=0`, `build` performs a stratified 70/10/20 split into
train/dev/test and then stratified-subsamples `train` to `8,437` rows so the
downstream stream size matches ViReCAX (`1,687` init, `52 × 128` batches, `94`
dropped via `data/stream.py`). No model training or inference occurs in this
module; downstream learners (issue #8) will adapt from 3 to 2 output classes via
`Splits.load("emscad").n_classes == 2`. Intermediate deduplicated and split
DataFrames are validated via `Splits.validate()`, test labels are separated into
`test_labels.parquet`, and `manifest.for_emscad_build` writes
`manifests/emscad.json` with `source_url`, `license`, `dedup_dropped`, label
counts, `lab_commit` (`"unknown"` outside Git), and file SHA-256 hashes.

## Dummy learner: `learners/dummy.py` (Phúc)

## Transformer learner: `learners/transformer.py` (Khang)

## Strategies S1–S3: `strategies/s1_s3.py` (Phúc)

## Replay buffer: `strategies/replay.py` (Phúc)

## EMA: `strategies/ema.py` (Phước)

## Evaluation and reporting: `eval/` (Hiệp)
