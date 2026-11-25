# Code walkthrough (assignment section 3.3.2)

Each module is explained by the person who wrote it: execution flow, inputs/outputs, key parameters, how intermediate outputs and predictions are produced. Written in English so it can go straight into the report. Tracked in issue #21.

## Overall flow (Phước)

## Interface contracts: `contracts.py` (Phước)

## ViReCAX data and stream split: `data/virecax.py`, `data/stream.py` (Đạt)

## EMSCAD: `data/emscad.py` (Đạt)

## Dummy learner: `learners/dummy.py` (Phước, for L-I4)

`DummyLearner(n_classes, seed)` is a cheap CPU stand-in for the transformer learner. It follows the same `contracts.Learner` interface, so the strategies, the evaluation code and the figures can be built and tested before the embedding cache exists. It is not compared with the paper.

- **Features.** The first call to `fit` (the 20% initial set) fits a `TfidfVectorizer` (`ngram_range=(1,2)`, `min_df=2`, `max_features=50000`, `sublinear_tf=True`). Later calls only `transform`, so the vocabulary never learns from the stream, in the same way the frozen encoder never changes.
- **Classifier.** `SGDClassifier(loss="log_loss", alpha=1e-4, random_state=seed)`. Each epoch is one `partial_fit` pass over the batch, shuffled by the learner's own `numpy` generator seeded with `seed`. All classes `0..n_classes-1` are declared on the first call, so `predict_proba` always returns `n_classes` columns, even if a batch misses a class.
- **State.** `snapshot()` deep-copies the classifier (`coef_`, `intercept_` and the step counter `t_` that drives the learning-rate schedule). `restore()` loads such a copy back. The vectorizer and the shuffling generator are not part of the snapshot, just as the optimizer state is kept when S2 restores the best version (plan 3b-C).
- **Inputs and outputs.** `fit(texts, labels, epochs)` continues from the current state; `predict_proba(texts)` returns an `(n, n_classes)` array whose rows sum to 1. Calling `predict_proba` before any `fit` raises an error.

## Embedding cache: `embed.py` (Phước)

The encoder is frozen in the original code (`baseline/models.py:55-71`), so its output for a post never changes during training. `embed.py` therefore computes one vector per post once, on a GPU, and every later run (offline, S1–S3, replay, EMA) trains only the CNN head on these cached vectors on a CPU.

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

**Intermediate outputs and predictions.** `snapshot()` returns a CPU copy of the head's `state_dict` (no optimizer), which S2/S3 use to roll back and EMA averages. `restore()` loads it back. `reset_optimizer()` creates a fresh Adam, which the strategies call after the initial training, as the original code does. Predictions are the class probabilities that `RunLogger` saves for dev and test.

## Strategies S1–S3: `strategies/{common,offline,s1_s3}.py` and `run.py` (Phước, for L-M2)

The original code simulates the stream with Kafka and MongoDB. We rewrite the same loop in plain Python, so that one command runs a whole stream on a CPU.

**Entry point.** `python -m lab03.run configs/<ds>/<strategy>_e<E>_<learner>.yaml --seed <k>` loads the splits (`Splits.load`, test without labels), the stream `streams/<ds>_seed<k>.json`, and the learner named by `learner:` (`dummy`, `distilbert-cnn`, `visobert-lstm`). It sets the seed of `random`, `numpy` and `torch` (K4), and creates `runs/<run_id>/`. The run's `config.yaml` is the experiment config plus `manifest_sha256`, the SHA-256 of `manifests/<ds>.json`, which `eval/report.py` checks. `meta.yaml` stores the commit, the Python and library versions and the machine type. These change with the environment, so they stay out of `config.yaml`, and the same config and seed always give the same `run_id`. An existing run is never overwritten unless `--overwrite` is given.

**Initial and offline training** (`common.train_initial`). As in `baseline/functions.py:81-157`: up to 20 epochs, one `fit(epochs=1)` call per epoch, the dev loss (mean `-log p(y)` from `predict_proba`) after each epoch, a `snapshot()` of the best epoch, and a stop after 5 epochs without improvement. The best snapshot is restored at the end. If the learner has `reset_optimizer()`, it is called, so the online phase starts with a fresh Adam as in `model_2n.py:319`. `offline` trains this way on the whole stream (initial set + 52 batches) and writes a single version v0.

**Online loop** (`s1_s3._online`). Version v0 is `train_initial` on `stream.init`. For each batch k = 1..52 the learner continues from the current model for E epochs (E = 1 or 5). The candidate's dev Macro F1 is computed (sklearn `average="macro"`), and `record_version` saves the candidate's dev and test probabilities and one row of `versions.csv` (`version, n_seen, accepted, f1_dev, train_sec`). The serving model is then decided:
- **S1** always accepts the candidate (`online_training_1.py:45-48`).
- **S2** accepts only if the candidate's dev F1 is strictly higher than the best so far, v0 included; a tie keeps the old model (K6). Otherwise it `restore()`s the best weights. The optimizer state is not restored (`model_2n.py:531-542`).
- **S3** trains on the 4 most recent batches merged (512 posts) instead of batch k when k is a multiple of M = 4, and on batch k otherwise. After every update it selects on dev like S2 (`online_training_3.py:51, 69-89`, D3). The original code also skips the first post of the stream (D12); we do not reproduce that (K7).

Probabilities are always those of the **candidate** k, saved before any restore, so the evaluation can rebuild the serving model at every version from `accepted` (`eval/metrics.serving_versions`). No strategy reads `test_labels.parquet`; a test runs `run.py` end to end with file access to it set to fail.

## Replay buffer: `strategies/replay.py` (Phúc)

## EMA: `strategies/ema.py` (Phước)

Improvement 2 serves an exponential moving average of the weights instead of the latest weights (Polyak and Juditsky, 1992; Izmailov et al., 2018). The weights θ that learn follow S1 exactly: every batch is learned, and dev labels are never used to choose a version. The served model θ̄ starts as θ̄_0 = θ_0, and after update k it becomes θ̄_k = α·θ̄_(k−1) + (1−α)·θ_k, with α = `ema_decay` (default 0.7).

**One version.** After `fit` on batch k: `theta = snapshot()` (θ_k), `theta_bar = average_states(theta_bar, theta, α)`, `restore(theta_bar)`, save the dev/test probabilities and the `versions.csv` row of θ̄_k with `accepted = 1`, then `restore(theta)` so learning continues on θ_k. `restore` only loads weights, so the optimizer state is untouched. `train_sec` includes the copy and the averaging, so the cost is compared fairly with S1.

**`average_states`** works on any snapshot: nested dicts, `numpy` float arrays, `torch` float tensors (state dicts of the transformer learner), and `sklearn` classifiers with `coef_`/`intercept_` (the dummy learner). Integer and boolean entries (step counters, flags) are taken from the newest snapshot. Inputs are never modified.

**Checks.** α = 0 gives the same probabilities as S1; α = 1 keeps v0 at every version; the learning weights end identical to S1 with the same seed. Configs are named `ema_e<E>_a<α without the dot>` (for example `ema_e5_a07`), because a dot would break the `facts.yaml` keys.

## Evaluation and reporting: `eval/` (Hiệp)
