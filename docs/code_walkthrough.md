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

The encoder is frozen in the original code (`baseline/models.py:55-71`), so `embed.py` computes one vector per post once, on a GPU; every later run trains only the CNN head on these cached vectors on a CPU.

Flow of `python -m lab03.embed --dataset <ds> --backbone <hf_id> --out cache/`:

1. `Splits.load(ds)` reads `text` of train, dev and test. Labels are not read; test has none by contract.
2. `prepare_text` applies the original string transform: remove `[CLS]`, replace `[SEP]` with `</s>` (`baseline/my_datasets.py:28`). For DistilBERT, `</s>` is split into sub-word pieces, as in the original.
3. `count_tokens` counts tokens before truncation (`n_tokens`, for the share of posts longer than 512 tokens).
4. `embed_texts` tokenizes with `add_special_tokens=True, max_length=512, truncation=True, padding="max_length"`, runs the encoder in `eval()` mode under `torch.no_grad()` in fp32, and pools: DistilBERT takes the mean of `last_hidden_state` over all 512 positions, padding included (`models.py:106`); other backbones (ViSoBERT) take `pooler_output` (`models.py:107-108`).
5. Outputs: `cache/<ds>_<bb>.npy` (float32, N × 768, order train → dev → test), `cache/<ds>_<bb>.ids.json` (`id`, SHA1 of `text`, `n_tokens` per row) and `manifests/cache_<ds>_<bb>.json` (model revision, library versions, N, SHA-256 of the `.npy` and of the dataset manifest, minutes, truncated share per split).

**Weights missing from the checkpoint (K9).** `uitnlp/visobert` has no pooler weights (`pooler.dense.weight`, `pooler.dense.bias`), so `transformers` initialises them at random. The original code uses this random, frozen pooler for ViSoBERT and sets no seed. `load_encoder` initialises it with the fixed seed `INIT_SEED = 0` inside `torch.random.fork_rng` (the global RNG is not changed), accepts only missing `pooler.*` keys, and the cache manifest records `missing_keys`, `random_init_seed` and `random_init_sha256`. DistilBERT has no missing keys.

`load_cache(ds, bb, cache_dir)` returns the matrix and an `id → row` map for the learner. Deviation K3: the original keeps the encoder in `train()` mode, so DistilBERT's dropout (0.1) stays active although its weights are frozen; the cache removes this noise.

## Transformer learner: `learners/transformer.py` (Khang)

**Flow.** `TransformerLearner` implements the `Learner` protocol. The frozen encoder is not run here: `lab03.embed` already stored one 768-d vector per text in `cache/<ds>_<bb>.npy` with a row-aligned `.ids.json`. The constructor loads both and builds a dict `SHA1(text) -> row`. Every method works only on the small classification head.

**Inputs and outputs.** `fit(texts, labels, epochs)` and `predict_proba(texts)` take raw texts, looked up by the SHA1 of their UTF-8 bytes (a missing text raises `KeyError` without printing it). `predict_proba` returns `(n, n_classes)` probabilities, rows summing to 1.

**Architecture.** CNN head (`head="cnn"`, DistilBERT-CNN): `Conv1d(1,64,k=64)` - ReLU - `Conv1d(64,32,k=32)` - ReLU - global max pool - `Linear(32,512)` - Dropout 0.4 - ReLU - `Linear(512,256)` - Dropout 0.4 - ReLU - `Linear(256,C)` - `log_softmax`. LSTM head (`head="lstm"`, ViSoBERT-LSTM, #30): `LSTM(768→128)` - `LSTM(128→128)`, then the same dense layers. As in the original code (D14) the input is a `(B, 768)` tensor, so `nn.LSTM` reads a whole minibatch as one sequence and a post's probability depends on the posts before it. Hence this head's `predict_proba` slices posts in dataset order, minibatch 32, no shuffle (`COUPLED_HEADS`, like `functions.py:evaluate`). `tests/test_transformer.py` checks the coupling against the CNN head.

**Training and inference.** `fit` uses Adam (lr 1e-3), minibatch 32 and `CrossEntropyLoss` on the log-probabilities. Minibatch order comes from a `torch.Generator(seed)` and dropout from a private RNG, so a seed gives one result and the global RNG is untouched. `predict_proba` runs in `eval()` under `no_grad`.

**Intermediate outputs and predictions.** `snapshot()` returns a CPU copy of the head's `state_dict` for the S2/S3 rollback; `restore()` loads it; `reset_optimizer()` makes a fresh Adam after the initial training. Predictions are the probabilities `RunLogger` saves for dev and test. The `visobert_*.yaml` configs carry an explicit `name` so their rows do not collide with `s1_e1` etc.

**ViSoBERT-LSTM runs (#30, L-E5).** The 18 runs (`configs/virecax/visobert_{s1,s2,s3}_e{1,5}.yaml`, seeds 0-2) were made on Kaggle CPU at commit `8ff4b53` with `python -m lab03.run`, from `cache/virecax_visobert.npy` (checked against `npy_sha256` in `manifests/cache_virecax_visobert.json`). `learner: visobert-lstm` in the config maps to `head="lstm"` (`run.py:make_learner`). These runs are not part of the claims C1/C2 or of the choice of E*: `app_claims._registered_groups` keeps DistilBERT-CNN only. Only dev numbers exist until test labels are applied to these runs by the team's unlock procedure.

## Posts outside the cache: `learners/encoder.py` (Khang, for L-O2a)

The application must score posts that were never embedded. `TransformerLearner(..., encoder=FrozenEncoder.from_manifest())` adds this path; without `encoder` the learner behaves as before and a missing text raises `KeyError`, so experiment runs cannot silently encode on the fly.

**Flow.** `fit` and `predict_proba` take the same raw strings. If any is missing from the cache, `gather_vectors` looks each one up by SHA1: first in the cache, then among vectors encoded earlier in this process, and only the rest go to the encoder, once each. The result keeps the input order.

**Encoder.** `FrozenEncoder` loads the backbone and Hugging Face revision recorded in `manifests/cache_virecax_distilbert.json` on first use, then reuses `embed.prepare_text` and `embed.embed_texts`: 512 tokens, mean over all positions (padding included), 768 float32 values. Output shape, type and finiteness are checked.

**Input rules.** The string must already follow the 21-field template of `data/virecax.py` (K5), with non-empty title and body. Otherwise `InvalidPostError` rejects the whole batch, names positions and reasons but never the text, and nothing is stored. Longer posts are truncated as in training. Only uncached posts are checked.

**Check.** `python -m lab03.learners.encoder --split dev -n 20` re-encodes cached posts and compares them with the cache (absolute tolerance 1e-4); it needs the local data, cache and torch.

## Initial app model: `app/checkpoint.py` (Khang, for L-O2b)

Experiment runs save probabilities, not weights, so the app needs a saved version 0.

**Create.** `python -m lab03.app.checkpoint --config configs/virecax/app_v0.yaml --seed 0 --out checkpoints/virecax-distilbert-cnn-s0` loads the ViReCAX splits, the seed-0 stream and the embedding cache. It first requires the cache to match the SHA-256 in the cache manifest, because the encoder revision comes from that manifest. It trains the CNN head on `stream.init` with `train_initial`, the same code as version 0 of S1-S3 (at most 20 epochs, patience 5 on dev loss). Dev is used only for early stopping and Macro F1; test is not predicted. It then reloads the saved files and requires identical dev probabilities.

**Output.** `head.pt` holds the head's `state_dict`. `meta.json` records the schema version, label order, encoder and revision, pooling, 512 tokens, 768 dimensions, training settings, seed, dev Macro F1, `batch_epochs` (E for app updates), commit, library versions and SHA-256 of the dataset manifest, cache and weights. Both stay outside Git and the zip.

**Load.** `load_checkpoint(path)` returns `(learner, meta)`: it checks `meta.json` against the committed cache manifest and the weights against their hash, needs a 768-dimension cache whose `.npy` and `.ids.json` files match the recorded SHA-256, and attaches the frozen encoder for posts outside the cache. `CheckpointError` names what is missing or wrong. Adam starts fresh, as after initial training in the runner; dropout and shuffling restart from the seed, so later updates are not bit-identical to an experiment run.

**Check.** `python -m lab03.app.checkpoint --check checkpoints/virecax-distilbert-cnn-s0` loads twice, scores an invented posting and requires identical probabilities. The first run downloads DistilBERT.

## Strategies S1–S3: `strategies/{common,offline,s1_s3}.py` and `run.py` (Phước, for L-M2)

The original code simulates the stream with Kafka and MongoDB. We rewrite the same loop in plain Python, so that one command runs a whole stream on a CPU.

**Entry point.** `python -m lab03.run configs/<ds>/<strategy>_e<E>.yaml --seed <k>` (suffix `_dummy` for the dummy learner; `offline.yaml` has no `_e<E>`; e.g. `configs/virecax/s2_e5.yaml`) loads the splits (`Splits.load`, test without labels), the stream `streams/<ds>_seed<k>.json`, and the learner named by `learner:` (`dummy`, `distilbert-cnn`, `visobert-lstm`). It sets the seed of `random`, `numpy` and `torch` (K4), and creates `runs/<run_id>/`. The run's `config.yaml` is the experiment config plus `manifest_sha256`, the SHA-256 of `manifests/<ds>.json`, which `eval/report.py` checks. `meta.yaml` stores the commit, the Python and library versions and the machine type. These change with the environment, so they stay out of `config.yaml`, and the same config and seed always give the same `run_id`. An existing run is never overwritten unless `--overwrite` is given.

**Initial and offline training** (`common.train_initial`). As in `baseline/functions.py:81-157`: up to 20 epochs, one `fit(epochs=1)` call per epoch, the dev loss (mean `-log p(y)` from `predict_proba`) after each epoch, a `snapshot()` of the best epoch, and a stop after 5 epochs without improvement. The best snapshot is restored at the end. If the learner has `reset_optimizer()`, it is called, so the online phase starts with a fresh Adam as in `model_2n.py:319`. `offline` trains this way on the whole stream (initial set + 52 batches) and writes a single version v0.

**Online loop** (`s1_s3._online`). Version v0 is `train_initial` on `stream.init`. For each batch k = 1..52 the learner continues from the current model for E epochs (E = 1 or 5). The candidate's dev Macro F1 is computed (sklearn `average="macro"`), and `record_version` saves the candidate's dev and test probabilities and one row of `versions.csv` (`version, n_seen, accepted, f1_dev, train_sec`). The serving model is then decided:
- **S1** always accepts the candidate (`online_training_1.py:45-48`).
- **S2** accepts only if the candidate's dev F1 is strictly higher than the best so far, v0 included; a tie keeps the old model (K6). Otherwise the Lab `restore()`s the best weights and keeps the optimizer state (K10). The original code does not restore: it reloads a checkpoint only when the best version changes, so a rejected candidate stays in memory and the next batch trains from it (`model_2n.py:531-542`, D18).
- **S3** trains on the 4 most recent batches merged (512 posts) instead of batch k when k is a multiple of M = 4, and on batch k otherwise. After every update it selects on dev like S2 (`online_training_3.py:51, 69-89`, D3). The original code also skips the first post of the stream (D12); we do not reproduce that (K7).

Probabilities are always those of the **candidate** k, saved before any restore, so the evaluation can rebuild the serving model at every version from `accepted` (`eval/metrics.serving_versions`). No strategy reads `test_labels.parquet`; a test runs `run.py` end to end with file access to it set to fail.

## Evaluation and reporting: `eval/` (Hiệp)

**Flow.** `eval/report.py` reads every `runs/<run_id>/` (`config.yaml`, `versions.csv`, `probs/{dev,test}_v<k>.npy`) and never trains anything. It first refuses the whole report if a run's `manifest_sha256` differs from the SHA-256 of the current `manifests/<ds>.json`. Runs are grouped by dataset and configuration name (`name` in the config, otherwise `<strategy>[_e<batch_epochs>][_<variant>]`, plus `_dummy` when `learner: dummy` so a dummy run never shares a name with a real run of the same strategy; names may contain dots, and fact keys are split from both ends) and then by seed. For each group and split it computes the metrics of the *serving model*, aggregates over seeds (mean and std with `ddof=0`), runs the paired bootstrap for each pair of configurations, and writes `reports/tables/*.csv|md`, `reports/figures/*.png` and `reports/facts.yaml`.

**Serving model** (`metrics.serving_versions`). At version k, S1 serves candidate k. S2 and S3 serve the latest version with `accepted=1` that is `<= k`; v0 is always accepted. The figure shows both the candidate F1 and the serving F1 per version. Because the serving F1 is the candidate F1 looked up at the serving index, no probabilities are loaded twice.

**Metrics** (`eval/metrics.py`). `scores` gives accuracy, macro precision/recall/F1 (`sklearn` `average="macro"`, as in the paper) and per-class F1. `binary_extra` (2-class EMSCAD only) adds F1 of class 1 (FAKE) and PR-AUC. `ece` uses 15 equal-width bins on the confidence of the predicted class, weighted by bin size (Guo et al. 2017). `oscillation` is `np.std(np.diff(f1_serving), ddof=0)` over v0..v52. Mean F1 over time is the mean serving F1. The oracle gap is the best candidate test F1 over all versions minus the final serving model's test F1.

**Paired bootstrap** (`paired_bootstrap`). B = 10,000, resampling evaluation indices with replacement. The same indices are used for both systems and for all three seeds; the statistic is the mean over seeds of `F1_A - F1_B`; the interval is the 2.5–97.5 percentile with `default_rng(0)`. `mean` in `facts.yaml` is the observed difference on the full set. A CI that contains 0 must be reported as "no evidence of a difference".

**Test lock.** Without `--unlock-test` the code never opens `test_labels.parquet` (a test monkeypatches file access to fail if it is). `read_test_labels` is the only place that opens it. `--unlock-test --dataset <ds>` appends `ts, dataset, commit, labels_sha256, runs, reason` to `reports/test_unlock.log`. A second unlock of the same dataset without `--reason` exits with an error. A plain run afterwards keeps the existing test entries of unlocked datasets in `facts.yaml`.

**`facts.yaml` schema.** `_meta: {generated_at, commit, unlocked, e_star}`; `<ds>.<config>.<split>.<metric>: {mean, std, n_seeds, runs}`; `<ds>.<A>_vs_<B>.<split>.diff_macro_f1: {mean, ci_low, ci_high, B, runs_a, runs_b}`. It is generated, never edited by hand. Numbers from outside `runs/` go to `reports/facts_manual.yaml`, each with a `source`.

**`eval/check_numbers.py`.** Extracts text with `pypdf`, finds every decimal number, and compares it with the values in `facts.yaml` and `facts_manual.yaml`: a number matches, sign included, if it equals `round(value*100, 2)`, `round(value, 4)` or `round(value, 2)` (so `0.0123` does not match `-0.0123`). Everything else goes to `unsourced` in the JSON output (exit code 1). Section/figure/table numbers, DOIs and version strings are ignored.

**Final tables and figures (`eval/final_tables.py`, issue #16).** `report.generate` calls it for every dataset and split. It writes `reports/tables/main_<ds>_<split>.{csv,md}` (rows: offline 20% (v0), offline 100%, S1/S2/S3 × E ∈ {1, 5}; columns: Macro F1, Acc, P, R, oscillation, mean F1 over time, seconds per update; EMSCAD adds F1 FAKE and PR-AUC), `diag_<ds>_<split>` (oracle gap), `repro_virecax_test` (Table 16 of the paper next to our numbers, from `reports/paper_table16.yaml`) and `main_<ds>_<split>_f1_seed0.png` (serving-model and candidate F1 per version, seed 0; ViSoBERT-LSTM rows of #30 go to a separate `..._f1_seed0_visobert.png`). Rows of `paper_table16.yaml` marked `optional: true` (the ViSoBERT-LSTM ones, Macro F1 only) are dropped until their runs exist. The "offline 20%" row is version 0 of the S1 runs (every online strategy shares the same initial training), stored as the pseudo-configuration `offline20`. "Seconds per update" is the mean `train_sec` over versions ≥ 1; rows without updates show "–". The paired-bootstrap difference table comes from the registered pairs in `reports/comparisons.yaml`. `--unlock-test` needs only the baseline runs (offline and S1–S3).

**App claims C1 and C2: `eval/app_claims.py`** (issue #16 steps 8–9, #69). Registered beforehand as rows `C1`, `C2` of `reports/registry.csv`. `choose_e_star` picks E* ∈ {1, 5} on **dev** (mean F1 of the served model after the last batch over the registered DistilBERT-CNN S1, S2, S3 configurations and seeds; a tie goes to 5), also when the table is for test. C1 (`c1_<ds>_<split>`): `train_sec` of offline 100% (its only version) against the mean `train_sec` per S2 update at E*, and the Macro F1 difference S2 at E* minus offline 100% (served model after the last batch) with a paired-bootstrap CI. Timing comes from the `offline_timing` and `s2_e<E*>_timing` runs (#69) only if both exist for exactly the seeds shared by the original offline and S2 groups and their configs are DistilBERT-CNN offline and S2 at E*; otherwise from the original runs. Column `time_source` says which. Timing runs are read straight from `versions.csv`, so none of their F1 reaches `facts.yaml`, tables or figures. The speedup is written only for the timing pair (original runs come from separate Kaggle sessions, so a shared CPU name proves nothing) and only if `meta.yaml` shows one device: `machine.cpu_model` with `cpu_count` first, else `processor`; generic values (`x86_64`, `arm`, empty) do not count. C2 (`c2_<ds>_<split>` and figure): recall of abnormal posts at the top 10/20/30% by risk order against simulated arrival order, using `eval/triage.py` on the final probabilities of S2 at E*. Datasets without an S2 run at E* or without an offline 100% run get no C1/C2. Facts: `<ds>.c1_time.<split>.{train_sec_offline,train_sec_s2_update,speedup}`, `<ds>.c1_s2_vs_offline.<split>.diff_macro_f1`, `<ds>.c2_top<k>.<split>.{recall_risk,recall_arrival,diff_recall}`; `_meta.e_star` lists E* per dataset. Like every test table, they are computed before the unlock is logged and written after it.

**Triage claim C2: `eval/triage.py`** (Hiệp, #69). The review queue is read from the top; the claim is that reading by predicted risk finds abnormal posts earlier than reading in simulated arrival order (the row order of the split). The risk score is P(WARNING)+P(SEEDING) on ViReCAX and P(FAKE) on EMSCAD (`ABNORMAL_CLASSES`). `recall_at_k` sorts by descending score (ties keep simulated arrival order) and counts abnormal posts in the first `ceil(k·n)` rows; `arrival_recall_at_k` does the same on the file order, which is only a proxy because the data has no timestamps. `triage_compare` returns both recalls and their difference at k = 10/20/30% with a 95% paired-bootstrap interval: each resample of indices is shared by the risk order (all seeds) and the simulated arrival order (indices sorted ascending to keep arrival order), and the statistic is the mean over seeds. The module reads no files and never opens test labels; `report.generate` passes the labels only after the unlock.

## Error analysis: `eval/errors.py` (Khang, for L-A1)

`python -m lab03.eval.errors --dataset <ds> --config <name> --split {dev,test} [--examples N] [--cache DIR]` analyses the errors of one configuration. It reads saved runs and split labels, and optionally reads cached token counts. It trains nothing.

**Flow.** It loads the runs of the dataset (same manifest check as `report.py`) and, for each seed, takes the served model after the last batch (`metrics.serving_versions`, as in the §V-C tables). `--config` is a name in `runs/` or `'<strategy>@E*'` (quote it), with E* chosen on dev by `app_claims.choose_e_star`, never on test. A prediction is the argmax of the saved probabilities; confusion matrices of the seeds are summed. Dummy runs are refused.

**Test labels.** `--split dev` reads only `dev.parquet`. `--split test` stops unless `reports/test_unlock.log` has an entry for the dataset, then reads labels through `report.read_test_labels`. It never unlocks by itself. `--examples` works on dev only.

**Outputs** (`<stem>` = `<ds>_<config>_<split>`): `reports/tables/errors_cm_<stem>.csv` (counts; rows are true labels), `errors_cm_norm_<stem>.csv` (rows sum to 1), `errors_types_<stem>.csv`, `errors_length_<stem>.csv` and `reports/figures/errors_cm_<stem>.png`.

**Error types.** Each off-diagonal cell is a type (`WARNING->CLEAN`, `FAKE->REAL`, ...) with its count, share of all errors and rate within the true class. ViReCAX adds `SEEDING<->WARNING` and `abnormal->CLEAN` (the common error of the paper, p. 21).

**Length groups.** A post is truncated if its `n_tokens` in `cache/<ds>_<bb>.ids.json` exceeds 512; the backbone follows the learner. The table gives posts, predictions, errors and error rate per group, and is skipped, with a message, without the cache.

**Examples.** `pick_examples` is deterministic: round-robin over error types, largest first; inside a type, posts wrong in more seeds, then higher confidence in the wrong class. `mask_text` hides the ViReCAX contact fields, emails, URLs, phone numbers and long digit strings, then cuts to 300 characters. It cannot hide names or addresses in free text, so read each excerpt before quoting it. The file goes to `reports/examples_local/` (in `.gitignore`).

## Submission check: `scripts/check_submission.py` (Hiệp)

**Flow.** `python scripts/check_submission.py --zip "[GroupNN].zip" --pdf <pdf> --video <file> --group-id NN --out <json>` runs six checks (`run_checks`, `check_*`, `find_pii`) and writes `{zip, group_id, summary, checks: [{id, status, detail}]}`. `status` is `PASS`, `FAIL` or `UNVERIFIED`, and `UNVERIFIED` never counts as a pass. The exit code is 1 on any `FAIL`; an unreadable zip, text member or PDF is a `FAIL`, not a crash. No training or inference.

**Checks.**
1. `zip_name`: matches `^\[Group\d{2}\]\.zip$`, and the digits equal `--group-id`.
2. `zip_layout`: `code/README.md`, something under `code/src/`, exactly one PDF whose SHA-256 matches `--pdf`, and exactly one link file (a text file at the zip root with an `http(s)` URL; our reading of the brief).
3. `forbidden_files`: no `*.parquet`, `*.pt`, `*.bin`, `*.safetensors`, no path component `cache`, `checkpoints`, `app_state` or `examples_local`, and no `*.csv` except `code/reports/registry.csv` and `code/reports/tables/errors_*.csv`.
4. `video_duration`: `ffprobe` duration at most 1800 s. No `--video`, or `ffprobe` missing or failing: `UNVERIFIED`; a missing file: `FAIL`.
5. `pdf_headings`: each of the 8 headings must start a line of the `pypdf` text, case-insensitively, optionally after a numeral such as `II.`. `Proposed` also matches `Proposed Method`.
6. `pii`: Vietnamese mobile numbers, e-mail addresses, and `người liên hệ: ` followed by a name that starts with a letter (empty, `<XXX>`, `[SEP]`, `***`, punctuation, masked phones such as `09XXXXXX08`, `XXX` and synthetic `value-N` pass), over the PDF and zip text files (up to 5 MB each). Floats such as `0.912345678` are not phones. Output: source and masked match (≤4: fully; ≤8: one per end; else two).

**Limits.** The heading check can mistake a line starting with the same word for a title. The PII check can miss unusual formats and cannot see images or binaries. Tests build fake zips and PDFs, assemble fake phones and e-mails at run time, and run `pii` over all tracked text files.

## Moderation app: `app/moderation.py`, `app/ui.py` (Phước, #68)

**Flow.** `python -m lab03.app.ui` builds an `AppService` (#66). `--fake` gives `FakeAppService`. `--checkpoint PATH` calls `lab03.app.backend.create_service(checkpoint=PATH)` (#67). Real mode stops with a clear error if the checkpoint or the backend module is missing, and never falls back to the fake. `ui.build_ui` lays out three tabs and wires each button to one method of `Moderation`. Gradio is imported only there, so `tests/test_app_ui.py` needs no browser.

**Inputs and outputs.** The Score tab is a form with the 21 ViReCAX fields. Validation rules:
- title and body are required;
- each field has at most 10,000 characters;
- the numeric minimum salary or age must not exceed the maximum.

A CSV with the same field names is validated row by row and scored in one call. Fields are joined by `virecax.build_text`, which uses the same `join_fields` template as `_read_split` (K5); a test checks that it reproduces the exported text. The post id is `post-` plus 10 hex digits of SHA-1 of that text, so resubmitting a posting does not duplicate it.

**Design.** `Moderation` keeps only display state:
- the last queue;
- posts labelled in this session, so a label can be corrected after the post leaves the queue;
- the last batch progress;
- an action log that separates automatic S2 decisions from manual rollbacks.

Each contract error code maps to a fixed message.

**Training and inference.** The UI never trains. When a `LabelReceipt` reports `ready_for_update`, it calls `maybe_update()` at once and shows the outcome. "Run S2 update" retries after `service_unavailable`.

**Outputs.** The app shows:
- the three probabilities, the risk score and the served version;
- the risk-sorted queue;
- a version table with dev Macro F1 and status. Only accepted versions that are not served can be restored.

## App service contract: `app/service.py` (Hiệp, #66)

**Flow.** The module defines the one `AppService` protocol between the backend (#67), the UI (#68) and the end-to-end tests (#69), and nothing else. A moderator's session runs `score` (post enters the queue), `queue` (unlabelled posts by risk), `label`, `maybe_update` (train a candidate when enough labels wait) and `versions` / `rollback`.

**Inputs and outputs.** Inputs are frozen dataclasses: `Post(post_id, text)`, and a label from `LABELS = ("CLEAN", "WARNING", "SEEDING")`. Outputs are `ScoredPost` (three probabilities, `risk = 1 - P(CLEAN)`, `predicted`, `model_version`), `LabelReceipt` (`added`, `unchanged` or `replaced`; `pending`; `ready_for_update`), `VersionInfo` and `UpdateResult` (`skipped`, `accepted` or `rejected`, dev F1 only). Each has `to_dict()`.

**Design.** The module docstring is the only place that fixes behaviour, and `tests/test_app_service.py` checks each rule against every implementation. A post id scored again is updated, not duplicated; the same id with other text is `DuplicatePostError`. Each post has at most one label. Errors derive from `ServiceError`, each with a stable `code` the UI maps to a message; `ServiceUnavailableError` leaves the state unchanged so the call can be repeated.

**Training and inference.** `maybe_update` is a no-op below `threshold` (128). Otherwise it trains one candidate on the waiting labels and keeps it only if its dev F1 is strictly above the served one, as S2 does. Either way the labels are spent and one version row is added. The service never reads test labels.

**Intermediate outputs.** `versions()` lists every version, including rejected candidates, and exactly one is `served`. `rollback(v)` serves an accepted version again without deleting history; an unknown version or a rejected candidate raises an error.

## Fake service: `app/fake.py` (Hiệp, #66)

**Flow.** `FakeAppService` implements `AppService` in memory, with no model, data or test labels. It lets the UI (#68) and the contract tests run before the real backend (#67) exists. It must never feed a table or figure of the report; `is_fake` is `True`.

**Inputs and outputs.** The methods take and return the dataclasses of `service.py`. `SAMPLE_POSTS` holds six synthetic postings for demos. `fail_next(op)` makes the next call of one of `OPERATIONS` raise `ServiceUnavailableError` once, with the state unchanged.

**Design.** State is a few dicts and sets: texts, labels, the post ids that are still `pending`, and a version list that starts with v0 (dev F1 0.60). All checks run before any state changes. Probabilities come from `SHA-256(served_version|text)`, so they are stable for a text and change after a new version is served. Candidate dev F1 cycles through `CANDIDATE_F1`; the third update (0.62) is below the served 0.68 and so is rejected, which makes the rollback path testable.

**Training and inference.** Nothing is trained. `maybe_update` is `skipped` below `threshold`; otherwise it takes the next F1 from `CANDIDATE_F1`, accepts it only if it is strictly above the served F1, spends the pending labels and sets `train_sec = 0.5 + 0.01 n`. The same call sequence always gives the same result.

**Intermediate outputs.** A `VersionInfo` row per attempt, with `served` moved only on acceptance or rollback. `rollback` accepts any accepted version and rejects the rest, as the contract says.

## Real service: `app/backend.py` (Khang, #67)

**Flow.** `create_service(checkpoint)` loads the v0 checkpoint (#73) with `load_checkpoint`, the dev split of the checkpoint's dataset (ViReCAX if `meta` names none), and any saved state in `app_state/<weights_sha256[:16]>/`. `score` encodes new posts (#65) and queues them. `label` stores one label per post, last label wins. `maybe_update` waits for 128 pending labels, then trains one S2 batch. `versions` and `rollback` manage the served version.

**Inputs and outputs.** Inputs are `Post` objects and labels from the moderator. Outputs follow the #66 contract: `ScoredPost` with three probabilities and risk = P(WARNING) + P(SEEDING), `LabelReceipt`, `UpdateResult`, `VersionInfo`. Test labels are never read.

**Design.** The update calls `s1_s3.update_batch`, the same function the S2 runner uses, so app and experiments cannot drift apart. The candidate is accepted only if dev Macro F1 is strictly higher than the served version; otherwise the served weights come back. State is a JSON file written through a temporary file and `os.replace`, plus one weight file per accepted version with its SHA-256, checked before loading (`torch.save`, loaded with `weights_only=True`; pickle only for the CPU test learner). Calls are transactions: on error the old state returns (and the old weights for updates and rollbacks). Contract errors and `BackendError` are re-raised; any other error becomes `ServiceUnavailableError`, so a retry is safe.

**Training and inference.** Training uses the pending posts sorted by id, `batch_epochs` epochs from the checkpoint, on the CNN head only. The encoder stays frozen. Queue scores are recomputed lazily when the served version changes. A post equal to a dev post (same SHA-1) reuses its vector; a low demo risk, not handled. One lock serialises all calls, as Gradio runs buttons in separate threads.

**Outputs.** After a restart the served version, queue, labels and pending count are identical; Adam starts fresh. Regression tests show the runner is unchanged.

## End-to-end fixture: `app/fixture.py` (Hiệp, #69)

**Flow.** `preload` scores `threshold + 1` synthetic postings through `Moderation.score_rows` (the UI path, so `build_text` K5 applies), confirms `threshold − 1` labels and adds the two duplicate-label cases (same label → `unchanged`, changed label → `replaced`). It stops one label before the batch, so the next label, given in the UI or by `complete_batch`, triggers the S2 update through `Moderation.label`.

**Inputs and outputs.** Any `AppService`; the CLI chooses the backend with the same `create_service` as the UI launcher (`--fake` or `--checkpoint`). It prints and optionally writes JSON: the preload report, the update result, and for C3 `backend_startup_sec`, p50/p95 latency of out-of-cache scoring and peak RSS.

**Design.** Postings are variants of `DEMO_POSTINGS` with ids `fixture-000…`, and their labels are synthetic, so nothing from ViReCAX or EMSCAD appears on screen. On the real backend the state persists, so rerunning gives `unchanged` labels and the same 127 pending; once a version v ≥ 1 exists, the fixture refuses before scoring or labelling anything, so a refused run leaves the state unchanged. Nothing here reads test labels or trains outside the service.

## Upstream evidence script (Đạt)

`scripts/upstream_evidence.py` reads the original ViReCAX results at commit `223137a` and prints a Markdown report. It downloads public CSV logs and version-1 JSON records or reads them from `--checkout`, which must point to the pinned revision. It reads the local ViSoBERT cache manifest for the pooler seed and checksum.

For each dev CSV, the script selects the version with the highest logged Macro F1. For test CSVs, it prints every evaluated version. It searches denominators from 10 to 3,000 for the smallest N that makes every accuracy multiplied by N integer within 1e-6. It displays denominators per file and pools them by task and split, then compares the logged scores with Tables 16 and 17. Missing Task 1 S3 rows are shown explicitly.

The script reads no local test labels and trains no model. With `--lstm-check`, it runs a seeded CPU forward pass to show how changing one synthetic input affects another with a two-dimensional LSTM input. The generated report, including this check, is saved in `reports/upstream_evidence.md`.

## Stream batches through the app: `scripts/app_stream_batches.py` (Hiệp, #69)

**Flow.** `main` opens the real backend on an empty state directory and calls `run`: `feed` takes the first three batches of the seed-0 ViReCAX stream and, per batch, calls `score`, `label` for every posting and `maybe_update`. If any candidate was accepted, `run` rolls back to v0. A second call with `--restart` reopens the backend and compares the versions.

**Inputs and outputs.** Inputs are the v0 checkpoint, `data/virecax` (train and dev), the embedding cache and the stream file. The output JSON holds the decision, dev Macro F1 and training time of each update, the version tables and the rollback and restart checks. It holds no posting text; the state directory does and must not be committed.

**Design.** The number of batches is a constant fixed before the run (registry row `L-O5-accepted`). `post_id` is the zero-padded stream position, so the backend, which sorts pending postings by id, trains in stream order. A state that already has updates, or a batch whose size differs from the update threshold, stops the script.

**Training and inference.** The script adds no training code: updates are the backend's `maybe_update`, which uses the same `update_batch` as S2. `recompute` scores dev again with the loaded weights to confirm that rollback and restart restore them.
