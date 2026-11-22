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

`load_cache(ds, bb, cache_dir)` returns the matrix and an `id → row` map for the learner. Deviation from the original code: K3. The original keeps the encoder in `train()` mode, so DistilBERT's dropout (0.1) stays active even though its weights are frozen; the cache removes this noise.

## Transformer learner: `learners/transformer.py` (Khang)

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

`replay(learner, stream, splits, cfg, logger)` (registered as `@register("replay")`) extends S2 with an episodic replay buffer (Chaudhry et al., 2019; Rolnick et al., 2019) to mitigate catastrophic forgetting and reduce version-to-version oscillation.

- **Execution flow and main components.** `ReservoirBuffer(capacity, seed)` maintains a fixed-size pool of seen training IDs using Algorithm R (Vitter, 1985) with an independent generator `np.random.default_rng(seed + 1000)` so buffer sampling never perturbs the learner's minibatch shuffling relative to S2. `replay()` runs `common.init_version` on `stream.init` (producing v0) and populates the reservoir with `stream.init`. For each stream batch `k = 1..52`, it draws `min(r, len(buffer))` past IDs uniformly without replacement **before** inserting batch `k`, trains the learner on `batch_k ∪ replay_ids` for `E` epochs, evaluates dev Macro F1, logs candidate probabilities, applies S2 selection (accept iff `f1_dev > best_f1`; otherwise `restore(best_state)`), and finally inserts `batch_k` into the reservoir. The buffer is never rolled back on rejection because those posts have still been observed.
- **Inputs, parameters, and outputs.** Inputs follow `StrategyFn`: a `Learner`, `Stream`, `Splits` (unlabeled test), config dict (`replay_size` $C$, default `512`; `replay_sample` $r$, default `128`; `batch_epochs` $E$), and `RunLogger`. Setting `replay_size = 0` reduces the strategy exactly to S2.
- **Intermediate outputs and predictions.** At every version `v0..v52`, `record_version` saves candidate `dev` and `test` probability arrays to `runs/<run_id>/probs/{dev,test}_v<k>.npy` before any restore and appends a row to `versions.csv`; `test_labels.parquet` is never accessed.

## EMA: `strategies/ema.py` (Phước)

## Evaluation and reporting: `eval/` (Hiệp)
