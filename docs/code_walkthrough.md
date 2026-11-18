# Code walkthrough (assignment section 3.3.2)

Each module is explained by the person who wrote it: execution flow, inputs/outputs, key parameters, how intermediate outputs and predictions are produced. Written in English so it can go straight into the report. Tracked in issue #21.

## Overall flow (Phước)

## Interface contracts: `contracts.py` (Phước)

## ViReCAX data and stream split: `data/virecax.py`, `data/stream.py` (Đạt)

`virecax.build(raw_dir)` reads `train.csv`, `dev.csv`, and `test.csv` from an
authorized local delivery, preserving membership and row order. It reads values
as strings so phone numbers and source IDs retain leading zeroes. Explicit
English/Vietnamese column aliases select the 21 fields in the author's
`baseline/utils.py` order. The optional birth-year/age fields are empty when
absent from the raw schema. Annotation fields and IDs never enter model text.
`preprocess_value` applies Unicode NFC first, then decodes entities, strips HTML, removes emoji sequences,
lowercases values and collapses whitespace while preserving punctuation and
Vietnamese accents. The fixed captions and `[CLS]`/`[SEP]` tokens are added after
normalization. See README for the full field mapping and differences from upstream.

Output labels use CLEAN/WARNING/SEEDING at indices 0/1/2. Numeric source labels
require an explicit source `labels.json` to avoid guessing their semantics.
Before writing, the reader validates schemas, nonempty splits, labels and ID
uniqueness across splits. It exports train/dev with labels, test without labels,
and the aligned test labels separately, following the unchanged `contracts.py`.
`Splits.load("virecax")` never opens the test-label file.

`make_stream` validates IDs, labels, seed, fraction and `batch_size` (default 128).
It selects `floor(init_frac * N)` rows using scikit-learn's stratified split,
shuffles the remaining indices with a local NumPy generator, and keeps only
complete batches. The tail of `n_stream % batch_size` IDs is discarded.
`Stream.validate()` checks overlap; retained-ID checks ensure uniqueness,
membership and the expected count. Zero complete batches are valid. Inputs and
global random state are unchanged. The CLI reads only training IDs/labels and
saves seed 0/1/2 streams by default, accepting `--batch-size` instead of a batch
count. With 8,437 train rows it yields 1,687 init IDs, 52 × 128 rows and 94 omitted
IDs per seed.

`data/manifest.py` writes `manifests/virecax.json` during build and stream. Build
records source and output SHA-256/row metadata, all split label counts, upstream
commit `223137a`, and current lab Git HEAD. Stream dimensions are derived from
training size: build starts with default 128 and no generated seeds. Stream adds
actual seeds/file hashes while preserving build provenance and never opening
test labels. Changing batch size resets recorded stream entries; rebuilding
resets generated-seed metadata. See README for filename/row-count conventions
and train-only manifest behavior.

Synthetic fixtures cover NFC, floor rounding, imbalanced stratification, full
batch sizes, discarded remainders, the 8,437-row case for three seeds,
nonoverlap, determinism, invalid inputs, original split preservation, exports,
separated test labels, manifest hashes/counts and both CLIs. Artifacts stay in
temporary directories. Real CSV delivery and artifact production are outside
this scoped implementation and do not block its review.
Only the paper-specific pipeline and independence from ViJobGuard are established
differences from P0; other P0 details are unknown. AI assisted this implementation,
synthetic tests and documentation; the module owner must review and explain them.

## EMSCAD: `data/emscad.py` (Đạt)

## Dummy learner: `learners/dummy.py` (Phúc)

## Transformer learner: `learners/transformer.py` (Khang)

## Strategies S1–S3: `strategies/s1_s3.py` (Phúc)

## Replay buffer: `strategies/replay.py` (Phúc)

## EMA: `strategies/ema.py` (Phước)

## Evaluation and reporting: `eval/` (Hiệp)
