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

**Flow.** `TransformerLearner` implements the `Learner` protocol. The frozen DistilBERT encoder is not run here: `lab03.embed` has already turned every text into a 768-d vector and stored it in `cache/<ds>_<bb>.npy` with a row-aligned `.ids.json`. The constructor loads both and builds a dict `SHA1(text) -> row`. `fit`, `predict_proba`, `snapshot`, `restore` and `reset_optimizer` then work only on the small classification head.

**Inputs and outputs.** `fit(texts, labels, epochs)` and `predict_proba(texts)` take raw texts; each is looked up by SHA1 of its UTF-8 bytes (a missing text raises `KeyError` without printing the text). `predict_proba` returns an `(n, n_classes)` array equal to `exp(log_softmax)`, so each row sums to 1.

**Architecture.** The 768-d vector is treated as a one-channel sequence: `Conv1d(1,64,k=64,pad=64)` - ReLU - `Conv1d(64,32,k=32,pad=32)` - ReLU - global max pool - `Linear(32,512)` - Dropout 0.4 - ReLU - `Linear(512,256)` - Dropout 0.4 - ReLU - `Linear(256,C)` - `log_softmax`, as in the original `baseline/models.py`. Heads are created through a name-to-builder table, so the LSTM head of L-E5 (#30) only needs one more builder.

**Training and inference.** `fit` runs in `train()` mode with Adam (lr 1e-3) and minibatch 32, using `CrossEntropyLoss` on the log-probabilities (equivalent to NLL). Minibatch order comes from a `torch.Generator(seed)`; dropout masks come from a private RNG stream, so the same seed gives the same result and the global torch RNG is untouched. `predict_proba` runs in `eval()` under `no_grad`.

**Intermediate outputs and predictions.** `snapshot()` returns a CPU copy of the head's `state_dict` (no optimizer), which S2/S3 use to roll back and EMA averages. `restore()` loads it back. `reset_optimizer()` creates a fresh Adam, which the strategies call after the initial training, as the original code does. Predictions are the class probabilities that `RunLogger` saves for dev and test.

## Strategies S1–S3: `strategies/s1_s3.py` (Phúc)

## Replay buffer: `strategies/replay.py` (Phúc)

## EMA: `strategies/ema.py` (Phước)

## Evaluation and reporting: `eval/` (Hiệp)
