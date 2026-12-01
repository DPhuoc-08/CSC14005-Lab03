# Code walkthrough (assignment section 3.3.2)

Each module is explained by the person who wrote it: execution flow, inputs/outputs, key parameters, how intermediate outputs and predictions are produced. Written in English so it can go straight into the report. Tracked in issue #21.

## Overall flow (Phước)

**Flow.** Five commands, connected only by files on disk:
1. `data/virecax.py` and `data/emscad.py` turn the authorized raw CSVs into `data/<ds>/` and `manifests/<ds>.json`; `data/stream.py` splits train into a 20% initial set and 128-post batches for seeds 0–2 (`streams/`, ids only).
2. `embed.py` runs the frozen encoder once on a Kaggle GPU and stores one vector per post in `cache/` (private Kaggle Dataset).
3. `run.py` runs one configuration and seed (offline, S1, S2 or S3) on a CPU and writes `runs/<run_id>/`.
4. `eval/report.py` reads every run and writes tables, figures and `reports/facts.yaml`.
5. `eval/check_numbers.py` checks every standalone decimal number in the text of the exported PDF against `facts.yaml` and `facts_manual.yaml`. Integers and numbers inside images are not checked and must be proofread by hand.

The app reuses steps 1–3: a posting typed into the UI is joined with the same field template as step 1 (K5) and scored through the `AppService` contract (`app/service.py`). The UI is tested on the deterministic fake; scoring through the real backend needs #67 and the v0 checkpoint of #73.

**Inputs and outputs.** Inputs are the raw CSVs, Hugging Face weights and `configs/`. Committed outputs are `manifests/`, `streams/`, `runs/` (no checkpoints) and `reports/`, including `registry.csv`, where hypotheses are registered before runs.

**Design.** `contracts.py` fixes the formats between steps, so they were written in parallel. One learner protocol let a TF-IDF dummy stand in for DistilBERT-CNN before the cache existed.

**Training and inference.** Only step 3 trains, and only the CNN head on cached vectors. The application trains only when a full batch of 128 labels triggers an S2 update.

**Intermediate outputs and predictions.** Each run keeps dev and test probabilities of every version, so metrics are recomputed without retraining. Test labels stay in `test_labels.parquet`, read only by `eval/report.py --unlock-test`, which logs each unlock.

## Interface contracts: `contracts.py` (Phước)

**Flow and main objects.** The module has no side effects at import. It defines paths (`DATA_DIR`, `STREAMS_DIR`, `RUNS_DIR`), the dataset and split names, and five objects: `Splits`, `Stream`, `Learner`, `run_id` and `RunLogger`. Changing any of them needs an issue labelled `change`.

**Inputs and outputs.**
- `Splits.load(ds)` reads `data/<ds>/{train,dev}.parquet` (`id, text, label`, label an integer index into `labels.json`) and `test.parquet` (`id, text`). `validate()` rejects missing leading columns, duplicated ids and any `label` column in test.
- Test labels live only in `test_labels.parquet`, which this module never opens.
- `Stream` holds `init` and `batches` as id lists; `save`/`load` write `streams/<ds>_seed<k>.json`, and `validate()` rejects empty batches and any id seen twice.

**Design and parameters.**
- `Learner` is a `typing.Protocol`, so the dummy and the transformer learner need no common base class.
- `run_id(config, seed)` is `<dataset>-<strategy>-s<seed>-` plus the first 8 hex digits of SHA-1 of the sorted-JSON config without `seed`. Because `run.py` adds `manifest_sha256` before calling it, rebuilt data gives a new id.

**Training and inference** (semantics only, no code runs here).
- `fit(texts, labels, epochs)` continues from the current state and never reinitialises.
- `predict_proba` returns an `(n, n_classes)` array whose rows sum to 1.
- `snapshot()`/`restore()` copy and reload the weights, which S2 and S3 use to keep the best version.

**Intermediate outputs.** `RunLogger` creates `runs/<run_id>/` and refuses an existing one unless `overwrite=True`. It writes:
- `config.yaml` (the config plus seed);
- `versions.csv` with columns `version, n_seen, accepted, f1_dev, train_sec`, one row per version;
- `probs/{dev,test}_v<k>.npy` (float32). Train probabilities are refused. Every metric is computed later from these files.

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

## Dummy learner: `learners/dummy.py` (Phước, for L-I4)

`DummyLearner(n_classes, seed)` is a cheap CPU stand-in for the transformer learner. It follows the same `contracts.Learner` interface, so the strategies, the evaluation code and the figures can be built and tested before the embedding cache exists. It is not compared with the paper.

- **Features.** The first call to `fit` (the 20% initial set) fits a `TfidfVectorizer` (`ngram_range=(1,2)`, `min_df=2`, `max_features=50000`, `sublinear_tf=True`). Later calls only `transform`, so the vocabulary never learns from the stream, in the same way the frozen encoder never changes.
- **Classifier.** `SGDClassifier(loss="log_loss", alpha=1e-4, random_state=seed)`. Each epoch is one `partial_fit` pass over the batch, shuffled by the learner's own `numpy` generator seeded with `seed`. All classes `0..n_classes-1` are declared on the first call, so `predict_proba` always returns `n_classes` columns, even if a batch misses a class.
- **State.** `snapshot()` deep-copies the classifier (`coef_`, `intercept_` and the step counter `t_` that drives the learning-rate schedule). `restore()` loads such a copy back. The vectorizer and the shuffling generator are not part of the snapshot, just as the optimizer state is kept when S2 restores the best version (plan 3b-C).
- **Inputs and outputs.** `fit(texts, labels, epochs)` continues from the current state; `predict_proba(texts)` returns an `(n, n_classes)` array whose rows sum to 1. Calling `predict_proba` before any `fit` raises an error.

## Embedding cache: `embed.py` (Phước)

The encoder is frozen in the original code (`baseline/models.py:55-71`), so its output for a post never changes during training. `embed.py` therefore computes one vector per post once, on a GPU, and every later run (offline, S1–S3) trains only the CNN head on these cached vectors on a CPU.

Flow of `python -m lab03.embed --dataset <ds> --backbone <hf_id> --out cache/`:

1. `Splits.load(ds)` reads `text` of train, dev and test. Labels are not read; test has none by contract.
2. `prepare_text` applies the original string transform: remove `[CLS]`, replace `[SEP]` with `</s>` (`baseline/my_datasets.py:28`). For DistilBERT, `</s>` is not a special token and is split into sub-word pieces, as in the original code.
3. `count_tokens` counts tokens before truncation (stored as `n_tokens`, used to report the share of posts longer than 512 tokens).
4. `embed_texts` tokenizes with `add_special_tokens=True, max_length=512, truncation=True, padding="max_length"`, runs the encoder in `eval()` mode under `torch.no_grad()` in fp32, and pools: DistilBERT takes the mean of `last_hidden_state` over all 512 positions, padding included (`models.py:106`); other backbones (ViSoBERT) take `pooler_output` (`models.py:107-108`).
5. Outputs: `cache/<ds>_<bb>.npy` (float32, N × 768, order train → dev → test), `cache/<ds>_<bb>.ids.json` (`id`, SHA1 of `text`, `n_tokens` per row) and `manifests/cache_<ds>_<bb>.json` (model revision, library versions, N, SHA256 of the `.npy`, SHA256 of the dataset manifest, minutes, truncated share per split).

**Weights missing from the checkpoint (K9).** `uitnlp/visobert` has no pooler weights (`pooler.dense.weight`, `pooler.dense.bias`), so `transformers` initialises them at random. The original code uses this random, frozen pooler for ViSoBERT and sets no seed. `load_encoder` initialises it with the fixed seed `INIT_SEED = 0` inside `torch.random.fork_rng` (the global RNG is not changed), accepts only missing `pooler.*` keys, and the cache manifest records `missing_keys`, `random_init_seed` and `random_init_sha256`. DistilBERT has no missing keys.

`load_cache(ds, bb, cache_dir)` returns the matrix and an `id → row` map for the learner. Deviation from the original code: K3. The original keeps the encoder in `train()` mode, so DistilBERT's dropout (0.1) stays active even though its weights are frozen; the cache removes this noise.

## Transformer learner: `learners/transformer.py` (Khang)

**Flow.** `TransformerLearner` implements the `Learner` protocol. The frozen DistilBERT encoder is not run here: `lab03.embed` has already turned every text into a 768-d vector and stored it in `cache/<ds>_<bb>.npy` with a row-aligned `.ids.json`. The constructor loads both and builds a dict `SHA1(text) -> row`. `fit`, `predict_proba`, `snapshot`, `restore` and `reset_optimizer` then work only on the small classification head.

**Inputs and outputs.** `fit(texts, labels, epochs)` and `predict_proba(texts)` take raw texts; each is looked up by SHA1 of its UTF-8 bytes (a missing text raises `KeyError` without printing the text). `predict_proba` returns an `(n, n_classes)` array equal to `exp(log_softmax)`, so each row sums to 1.

**Architecture.** The 768-d vector is treated as a one-channel sequence: `Conv1d(1,64,k=64,pad=64)` - ReLU - `Conv1d(64,32,k=32,pad=32)` - ReLU - global max pool - `Linear(32,512)` - Dropout 0.4 - ReLU - `Linear(512,256)` - Dropout 0.4 - ReLU - `Linear(256,C)` - `log_softmax`, as in the original `baseline/models.py`. Heads are created through a name-to-builder table, so the LSTM head of L-E5 (#30) only needs one more builder.

**Training and inference.** `fit` runs in `train()` mode with Adam (lr 1e-3) and minibatch 32, using `CrossEntropyLoss` on the log-probabilities (equivalent to NLL). Minibatch order comes from a `torch.Generator(seed)`; dropout masks come from a private RNG stream, so the same seed gives the same result and the global torch RNG is untouched. `predict_proba` runs in `eval()` under `no_grad`.

**Intermediate outputs and predictions.** `snapshot()` returns a CPU copy of the head's `state_dict` (no optimizer), which S2/S3 use to roll back. `restore()` loads it back. `reset_optimizer()` creates a fresh Adam, which the strategies call after the initial training, as the original code does. Predictions are the class probabilities that `RunLogger` saves for dev and test.

## Strategies S1–S3: `strategies/{common,offline,s1_s3}.py` and `run.py` (Phước, for L-M2)

The original code simulates the stream with Kafka and MongoDB. We rewrite the same loop in plain Python, so that one command runs a whole stream on a CPU.

**Entry point.** `python -m lab03.run configs/<ds>/<strategy>_e<E>_<learner>.yaml --seed <k>` loads the splits (`Splits.load`, test without labels), the stream `streams/<ds>_seed<k>.json`, and the learner named by `learner:` (`dummy`, `distilbert-cnn`, `visobert-lstm`). It sets the seed of `random`, `numpy` and `torch` (K4), and creates `runs/<run_id>/`. The run's `config.yaml` is the experiment config plus `manifest_sha256`, the SHA-256 of `manifests/<ds>.json`, which `eval/report.py` checks. `meta.yaml` stores the commit, the Python and library versions and the machine type. These change with the environment, so they stay out of `config.yaml`, and the same config and seed always give the same `run_id`. An existing run is never overwritten unless `--overwrite` is given.

**Initial and offline training** (`common.train_initial`). As in `baseline/functions.py:81-157`: up to 20 epochs, one `fit(epochs=1)` call per epoch, the dev loss (mean `-log p(y)` from `predict_proba`) after each epoch, a `snapshot()` of the best epoch, and a stop after 5 epochs without improvement. The best snapshot is restored at the end. If the learner has `reset_optimizer()`, it is called, so the online phase starts with a fresh Adam as in `model_2n.py:319`. `offline` trains this way on the whole stream (initial set + 52 batches) and writes a single version v0.

**Online loop** (`s1_s3._online`). Version v0 is `train_initial` on `stream.init`. For each batch k = 1..52 the learner continues from the current model for E epochs (E = 1 or 5). The candidate's dev Macro F1 is computed (sklearn `average="macro"`), and `record_version` saves the candidate's dev and test probabilities and one row of `versions.csv` (`version, n_seen, accepted, f1_dev, train_sec`). The serving model is then decided:
- **S1** always accepts the candidate (`online_training_1.py:45-48`).
- **S2** accepts only if the candidate's dev F1 is strictly higher than the best so far, v0 included; a tie keeps the old model (K6). Otherwise it `restore()`s the best weights. The optimizer state is not restored (`model_2n.py:531-542`).
- **S3** trains on the 4 most recent batches merged (512 posts) instead of batch k when k is a multiple of M = 4, and on batch k otherwise. After every update it selects on dev like S2 (`online_training_3.py:51, 69-89`, D3). The original code also skips the first post of the stream (D12); we do not reproduce that (K7).

Probabilities are always those of the **candidate** k, saved before any restore, so the evaluation can rebuild the serving model at every version from `accepted` (`eval/metrics.serving_versions`). No strategy reads `test_labels.parquet`; a test runs `run.py` end to end with file access to it set to fail.

## Evaluation and reporting: `eval/` (Hiệp)

**Flow.** `eval/report.py` reads every `runs/<run_id>/` (`config.yaml`, `versions.csv`, `probs/{dev,test}_v<k>.npy`) and never trains anything. It first refuses the whole report if a run's `manifest_sha256` differs from the SHA-256 of the current `manifests/<ds>.json`. Runs are grouped by dataset and configuration name (`name` in the config, otherwise `<strategy>[_e<batch_epochs>][_<variant>]`, plus `_dummy` when `learner: dummy` so a dummy run never shares a name with a real run of the same strategy; names may contain dots, e.g. `ema_e5_a0.7`, and fact keys are split from both ends) and then by seed. For each group and split it computes the metrics of the *serving model*, aggregates over seeds (mean and std with `ddof=0`), runs the paired bootstrap for each pair of configurations, and writes `reports/tables/*.csv|md`, `reports/figures/*.png` and `reports/facts.yaml`.

**Serving model** (`metrics.serving_versions`). At version k, S1 and EMA serve candidate k. S2, S3 and replay serve the latest version with `accepted=1` that is `<= k`; v0 is always accepted. The figure shows both the candidate F1 and the serving F1 per version. Because the serving F1 is the candidate F1 looked up at the serving index, no probabilities are loaded twice.

**Metrics** (`eval/metrics.py`). `scores` gives accuracy, macro precision/recall/F1 (`sklearn` `average="macro"`, as in the paper) and per-class F1. `binary_extra` (2-class EMSCAD only) adds F1 of class 1 (FAKE) and PR-AUC. `ece` uses 15 equal-width bins on the confidence of the predicted class, weighted by bin size (Guo et al. 2017). `oscillation` is `np.std(np.diff(f1_serving), ddof=0)` over v0..v52. Mean F1 over time is the mean serving F1. The oracle gap is the best candidate test F1 over all versions minus the final serving model's test F1.

**Paired bootstrap** (`paired_bootstrap`). B = 10,000, resampling evaluation indices with replacement. The same indices are used for both systems and for all three seeds; the statistic is the mean over seeds of `F1_A - F1_B`; the interval is the 2.5–97.5 percentile with `default_rng(0)`. `mean` in `facts.yaml` is the observed difference on the full set. A CI that contains 0 must be reported as "no evidence of a difference".

**Test lock.** Without `--unlock-test` the code never opens `test_labels.parquet` (a test monkeypatches file access to fail if it is). `read_test_labels` is the only place that opens it. `--unlock-test --dataset <ds>` appends `ts, dataset, commit, labels_sha256, runs, reason` to `reports/test_unlock.log`. A second unlock of the same dataset without `--reason` exits with an error. A plain run afterwards keeps the existing test entries of unlocked datasets in `facts.yaml`.

**`facts.yaml` schema.** `_meta: {generated_at, commit, unlocked}`; `<ds>.<config>.<split>.<metric>: {mean, std, n_seeds, runs}`; `<ds>.<A>_vs_<B>.<split>.diff_macro_f1: {mean, ci_low, ci_high, B, runs_a, runs_b}`. It is generated, never edited by hand. Numbers from outside `runs/` go to `reports/facts_manual.yaml`, each with a `source`.

**`eval/check_numbers.py`.** Extracts text with `pypdf`, finds every decimal number, and compares it with the values in `facts.yaml` and `facts_manual.yaml`: a number matches, sign included, if it equals `round(value*100, 2)`, `round(value, 4)` or `round(value, 2)` (so `0.0123` does not match `-0.0123`). Everything else goes to `unsourced` in the JSON output (exit code 1). Section/figure/table numbers, DOIs and version strings are ignored.

## Upstream evidence script (Đạt)

`scripts/upstream_evidence.py` reads the original ViReCAX results at commit `223137a` and prints a Markdown report. It downloads public CSV logs and version-1 JSON records or reads them from `--checkout`, which must point to the pinned revision. It reads the local ViSoBERT cache manifest for the pooler seed and checksum.

For each dev CSV, the script selects the version with the highest logged Macro F1. For test CSVs, it prints every evaluated version. It searches denominators from 10 to 3,000 for the smallest N that makes every accuracy multiplied by N integer within 1e-6. It displays denominators per file and pools them by task and split, then compares the logged scores with Tables 16 and 17. Missing Task 1 S3 rows are shown explicitly.

The script reads no local test labels and trains no model. With `--lstm-check`, it runs a seeded CPU forward pass to show how changing one synthetic input affects another with a two-dimensional LSTM input. The generated report, including this check, is saved in `reports/upstream_evidence.md`.
