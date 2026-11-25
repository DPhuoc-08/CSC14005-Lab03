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

## Strategies S1–S3: `strategies/s1_s3.py` (Phúc)

## Replay buffer: `strategies/replay.py` (Phúc)

## EMA: `strategies/ema.py` (Phước)

## Evaluation and reporting: `eval/` (Hiệp)

## Submission check: `scripts/check_submission.py` (Hiệp)

**Flow.** `python scripts/check_submission.py --zip "[GroupNN].zip" --pdf <pdf> --video <file> --group-id NN --out <json>` runs six independent checks and writes one JSON object `{zip, group_id, summary, checks: [{id, status, detail}]}`. `status` is `PASS`, `FAIL` or `UNVERIFIED`; `UNVERIFIED` is never counted as a pass. The exit code is 1 if any check is `FAIL`, and failures are printed first. An unreadable zip or PDF is a `FAIL` with the reason, never a crash.

**Checks.**
1. `zip_name`: the file name matches `^\[Group\d{2}\]\.zip$` and the two digits equal `--group-id`.
2. `zip_layout`: the zip contains `code/README.md`, something under `code/src/`, exactly one PDF whose SHA-256 matches `--pdf`, and exactly one link file. We read "link file" as a text file (`.txt`, `.md`, `.url`, `.html`) at the zip root, outside `code/`, that contains an `http(s)` URL (the video link). This is our interpretation of the brief.
3. `forbidden_files`: no `*.parquet`, no path component named `cache`, no `*.csv` except `reports/registry.csv`.
4. `video_duration`: `ffprobe -show_entries format=duration` on `--video`, at most 1800 s. Without `ffprobe` (or without `--video`) the result is `UNVERIFIED`; a missing file is `FAIL`.
5. `pdf_headings`: `pypdf` extracts the text of `--pdf`; each of the 8 headings (Abstract, Introduction, Related Work, Proposed, Experimental Setup, Results and Discussion, Conclusion, References) must start a line, case-insensitively, optionally preceded by a numeral such as `II.`, `3` or `B.`. A word inside a sentence does not count. `Proposed` also matches `Proposed Method`.
6. `pii`: regexes for Vietnamese mobile numbers (`0` or `+84`/`84`, then `[35789]` and 8 digits, with spaces, hyphens or dots between groups) and for e-mail addresses, over the PDF text and every text file in the zip (`.md .txt .py .yaml .json .ipynb .tex` and similar, up to 5 MB each). A single-dot number such as `0.912345678` is treated as a float, not a phone number. The output gives the source and a masked match, never the full value.

**Limits.** The heading check cannot tell a real section title from a line that merely starts with the same word. The PII check can miss unusual formats and cannot see text inside images or binary files. Tests (`tests/test_check_submission.py`) build fake zips and PDFs and run without `ffprobe`.
