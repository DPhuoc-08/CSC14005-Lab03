# Video script — Option 1 moderation queue

Issue #25. Record in English. Target 27 minutes plus up to 3 minutes for transitions. The final cut must show a running application, its functions, and evidence against the stated baselines (Lab03 l.155).

| Time | Speaker | Lab03 l.155 element | What to show | Command or action |
|---|---|---|---|---|
| 00:00–02:00 | Phước | — | Who reviews job postings, the ViReCAX paper, and what the team added | Open `reports/proposals/app.md` and show the score → queue → confirm → update flow |
| 02:00–07:00 | Đạt | vs. existing solutions | Prepare EMSCAD, generate ViReCAX and EMSCAD streams (counts only), and explain existing workflows (#63) | Run the EMSCAD/ViReCAX data and stream commands below; show split counts and sources for §II-B (no ViReCAX text) |
| 07:00–12:00 | Khang | app functions | Frozen DistilBERT-CNN, cache, scoring a synthetic posting outside the cache (#65/#73), and error analysis (#31) | Run `PYTHONPATH=src python -m lab03.app.checkpoint --check checkpoints/virecax-distilbert-cnn-s0`; show confusion matrices and error counts (never real ViReCAX text) |
| 12:00–17:00 | Phúc | live app demo, app functions | Explain S1–S3 and demonstrate the S2 update loop (#67) | Run `PYTHONPATH=src python -m lab03.run --help`; use the #69 fixture to prepare 127 synthetic labels, confirm the 128th in the UI, and observe the S2 decision |
| 17:00–22:00 | Hiệp | claimed improvements | Explain the dev/test protocol, test lock, and compare C1–C3 with baselines (#16/#69) | Run `PYTHONPATH=src python -m lab03.eval.report`; open `c1_<ds>_test.md` and `c2_<ds>_test.md` exported after the authorized unlocks |
| 22:00–27:00 | Phước | live app demo, claimed improvements | Complete moderation workflow (#68), rollback, comparison vs. existing solutions (§II-B, #63), limits, and conclusion | Launch `python -m lab03.app.ui --checkpoint checkpoints/virecax-distilbert-cnn-s0` (#68/#24/#73); enter a synthetic posting, confirm a label, restore a saved version, and compare C1–C3 against ViReCAX/LinkedIn |
| 27:00–30:00 | — | — | Transition buffer | — |

## 00:00–02:00 · Application and scope

> A moderator at a small recruitment site must decide which postings to review first and what to do when a posting looks suspicious. We reproduce the paper's batch online-learning strategies and use S2 in a proposed moderation workflow. The team adds scoring for new postings, a risk-ranked queue, confirmed labels and model-version management.

## 02:00–07:00 · Data and existing workflows

In a prepared Python 3.12 environment, run the commands in an isolated checkout with the public EMSCAD CSV available (and the authorized local ViReCAX parquet splits for stream generation; print split sizes and label names only—never print ViReCAX posting text).

```bash
export PYTHONPATH=src
python -m lab03.data.emscad --raw-path data/raw_emscad/fake_job_postings.csv
python -m lab03.data.stream --dataset emscad --batch-size 128 --seeds 0 1 2
python -m lab03.data.stream --dataset virecax --batch-size 128 --seeds 0 1 2
python -c "from lab03.contracts import Splits; [print(ds, len(s.train), len(s.dev), len(s.test), s.label_names) for ds in ('virecax', 'emscad') for s in [Splits.load(ds)]]"
```

> ViReCAX uses three labels. EMSCAD tests the same pipeline on English postings with REAL and FAKE labels. We remove duplicates, preserve the masked placeholders, and build streams with the same seed and batch size for each strategy. The test features and labels are separate. We compare strategies within each dataset because the languages, label definitions and class distributions differ.
>
> The ViReCAX reference system documents Kafka, Spark, MongoDB and an extension. LinkedIn's public reporting workflow starts from a specific posting a member has found. Our proposed queue gives moderators a risk-ranked view. Our C2 control simulates arrival using split-row order. It does not measure LinkedIn's internal workflow.

Use [the §II-B draft and citations](report_drafts/existing_solutions.md) on the comparison slide.

## 07:00–12:00 · Frozen encoder, cache, scoring, and error analysis (Khang)

Khang explains why frozen DistilBERT embeddings are cached for the paper reproduction and why an unseen posting needs on-the-fly encoding (#65/#73), then runs the synthetic v0 checkpoint check:

```bash
PYTHONPATH=src python -m lab03.app.checkpoint --check checkpoints/virecax-distilbert-cnn-s0
```

*(PowerShell: `$env:PYTHONPATH="src"; python -m lab03.app.checkpoint --check checkpoints/virecax-distilbert-cnn-s0`.)*

The command prints the three class probabilities (`CLEAN`, `WARNING`, `SEEDING`) and `PASS` without printing any posting text. Khang explains how to calculate the app's risk score by adding `P(WARNING)` and `P(SEEDING)` from the output. The synthetic 21-field posting verifies the on-the-fly scoring path.

**Recording prerequisites on Khang's machine:**
1. Code on `main` (PR #81 merged).
2. `uv pip install -r requirements.txt -r requirements-gpu.txt` (CPU execution is sufficient for `--check`).
3. Matching `cache/virecax_distilbert.npy` and `.ids.json` (checked by SHA-256 against the checkpoint metadata).
4. Local `checkpoints/virecax-distilbert-cnn-s0/` (`head.pt` + `meta.json`, built beforehand from `data/virecax/` and excluded from Git; `--check` itself does not read `data/`).
5. Run once beforehand with network access so DistilBERT is downloaded from Hugging Face before recording.

**Error analysis (#31) privacy rule:** Do **not** display real ViReCAX posting text on screen (User Agreement, C5, #25). For ViReCAX (#31), show only confusion matrices, error-type counts, and length-group statistics (`reports/figures/errors_cm_*.png`, `reports/tables/errors_*`). Any text example shown on screen must come from EMSCAD or a synthetic posting matching the ViReCAX schema.

## 12:00–17:00 · S1–S3 baselines and S2 update loop (Phúc)

Phúc introduces the baseline strategies (`python -m lab03.run --help`) and prepares 127 confirmed synthetic labels with the fixture from #69. Confirm the 128th label through the app, then show the candidate's dev Macro F1 and the observed decision: keep the current served version if the candidate ties or scores lower. Rehearse with an actual saved version for the rollback segment. Report the observed decision as recorded.

## 17:00–22:00 · Evidence (Hiệp)

Run `PYTHONPATH=src python -m lab03.eval.report` in dev mode. After the authorized unlocks in #16 and #19, open the already exported `reports/tables/c1_<ds>_test.md` and `c2_<ds>_test.md` for each dataset. Record no unlock command during the demo.

- **C1:** compare one S2 update with offline retraining on the same device, then interpret the Macro F1 difference and its interval against the registered margin (`-0.02`).
- **C2:** show top 10/20/30% recall against simulated arrival order and interpret the paired interval.
- **C3:** show sourced service/setup counts and measured startup, peak RAM and latency if available. If the app has no measurement, say “not measured.”

## 22:00–27:00 · End-to-end demo, comparison vs. existing solutions, and conclusion (Phước)

Launch the app locally using the confirmed command from #68/#24/`README.md`:

```bash
PYTHONPATH=src python -m lab03.app.ui --checkpoint checkpoints/virecax-distilbert-cnn-s0
```

Submit a synthetic 21-field posting, inspect the risk-ranked queue, confirm a label, inspect the served and candidate versions, and restore an earlier saved version.

Explicitly compare the proposed single-process queue against the two existing solutions from §II-B (#63) — the ViReCAX reference architecture (Kafka, Spark, MongoDB, and browser extension) and LinkedIn's public post-level reporting workflow — citing only verified C1–C3 results from #16/#69 (S2 update cost vs. offline 100% retraining on the same recorded CPU and Macro F1 difference against the fixed `-0.02` margin, top-k recall vs. simulated arrival order, and sourced service/install-step counts plus measured startup time, peak RAM, and p50/p95 latency, or `not measured` if unavailable).

State what remains uncertain about the workflow using only verified conclusions from #16/#69, and note limits honestly. If the real integration misses the 09/12 checkpoint, #25 permits the labelled mock (`python -m lab03.app.ui --fake --threshold 4`) as a fallback recording; mark the real-app demo requirement as missing evidence in that case.

## Recording checklist

- [ ] Confirm the live launcher, real backend (#67), checkpoint (#73), and demo fixture (#69). Show synthetic postings or EMSCAD only—never real ViReCAX text.
- [ ] Collect all five clips by T5 10/12 at 12:00 and verify the final cut with `ffprobe -v error -show_entries format=duration -of csv=p=0 <final_video>` (`<= 1800`).
- [ ] Record actual timestamps for all three Lab03 l.155 elements and each speaker in `video-<YYYY-MM-DD>.md` for Phước (`Lab/Lab03/qa-private/`).
- [ ] Verify the final viewing link (unlisted YouTube or public-link Drive valid >= 2 years) in an incognito window and hand it to Phước before submission.
