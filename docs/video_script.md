# Video script — Option 1 moderation queue

Issue #25. Record in English. Target 27 minutes plus up to 3 minutes for transitions. The final cut must show a running application, its functions, and evidence against the stated baselines (Lab03 l.155).

| Time | Speaker | What to show | Command or action |
|---|---|---|---|
| 00:00–02:00 | Phước | Who reviews job postings, the ViReCAX paper, and what the team added | Open `reports/proposals/app.md` and show the score → queue → confirm → update flow |
| 02:00–07:00 | Đạt | Prepare EMSCAD, generate streams, and explain the existing workflows | Run the two data commands below; show split counts and sources for §II-B |
| 07:00–12:00 | Khang | Frozen DistilBERT-CNN, cache, and scoring a new posting | Run `PYTHONPATH=src python -m lab03.embed --help`; show three probabilities for a synthetic posting outside the cache when #65/#68 are ready |
| 12:00–17:00 | Phúc | Explain S1–S3 and demonstrate the S2 update | Run `PYTHONPATH=src python -m lab03.run --help`; use the #69 fixture to confirm the 128th label in the UI |
| 17:00–22:00 | Hiệp | Explain the dev/test protocol and compare C1–C3 with their baselines | Run `PYTHONPATH=src python -m lab03.eval.report`; open the C1/C2 tables exported by the authorized test runs |
| 22:00–27:00 | Phước | Complete moderation workflow, version selection, rollback and limits | Run the actual launcher from #68/#24 with the #73 checkpoint; enter a synthetic posting, confirm a label and inspect/restore a saved version |
| 27:00–30:00 | — | Transition buffer | — |

## 00:00–02:00 · Application and scope

> A moderator at a small recruitment site must decide which postings to review first and what to do when a posting looks suspicious. We reproduce the paper's batch online-learning strategies and use S2 in a proposed moderation workflow. The team adds scoring for new postings, a risk-ranked queue, confirmed labels and model-version management.

## 02:00–07:00 · Data and existing workflows

In a prepared Python 3.12 environment, run the commands in an isolated checkout with the public EMSCAD CSV available.

```bash
export PYTHONPATH=src
python -m lab03.data.emscad --raw-path data/raw_emscad/fake_job_postings.csv
python -m lab03.data.stream --dataset emscad --batch-size 128 --seeds 0 1 2
python -c "from lab03.contracts import Splits; s = Splits.load('emscad'); print(len(s.train), len(s.dev), len(s.test), s.label_names)"
```

> ViReCAX uses three labels. EMSCAD tests the same pipeline on English postings with REAL and FAKE labels. We remove duplicates, preserve the masked placeholders, and build streams with the same seed and batch size for each strategy. The test features and labels are separate. We compare strategies within each dataset because the languages, label definitions and class distributions differ.
>
> The ViReCAX reference system documents Kafka, Spark, MongoDB and an extension. LinkedIn's public reporting workflow starts from a specific posting a member has found. Our proposed queue gives moderators a risk-ranked view. Our C2 control simulates arrival using split-row order. It does not measure LinkedIn's internal workflow.

Use [the §II-B draft and citations](report_drafts/existing_solutions.md) on the comparison slide.

## 07:00–17:00 · Scoring and the S2 update

Khang explains why frozen embeddings are cached for the paper reproduction and why a new posting needs on-the-fly encoding. Show the active model version, all three probabilities and the sum of WARNING and SEEDING used as the risk score. Use the error cases approved under #31 with personal information removed.

Phúc introduces the baseline strategies and prepares 127 confirmed synthetic labels with the fixture from #69. Confirm the 128th through the app, then show the candidate's dev Macro F1 and the observed decision. Keep the current served version if the candidate ties or scores lower. Rehearse with an actual saved version for the rollback segment. Report the observed decision as recorded.

## 17:00–22:00 · Evidence

Run the report command in dev mode. After the authorized unlocks in #16 and #19, open the existing `reports/tables/c1_<ds>_test.md` and `c2_<ds>_test.md` for each dataset. Record no unlock command during the demo.

- **C1:** compare one S2 update with offline retraining on the same device, then interpret the Macro F1 difference and its interval against the registered margin.
- **C2:** show top 10/20/30% recall against simulated arrival order and interpret the paired interval.
- **C3:** show sourced service/setup counts and measured startup, peak RAM and latency if available. If the app has no measurement, say “not measured.”

## 22:00–27:00 · End-to-end demo and conclusion

Launch the app locally using the confirmed command from #68/#24. Submit a synthetic posting, show the queue and label confirmation, inspect the served and candidate versions, and restore an earlier saved version. Explain what remains uncertain about the workflow and use only verified conclusions from #16/#69. If the real integration misses the 09/12 checkpoint, #25 permits the labelled mock as a fallback recording. Mark the real-app demo requirement as missing evidence in that case.

## Recording checklist

- [ ] Confirm the live launcher, checkpoint and demo fixture with #67–#69/#73. Show synthetic postings only for the ViReCAX flow.
- [ ] Collect all five clips by 10/12 at 12:00 and verify the final cut with `ffprobe -v error -show_entries format=duration -of csv=p=0 <final_video>`.
- [ ] Record actual timestamps for all three required elements and each speaker in `video-<YYYY-MM-DD>.md`.
- [ ] Verify the final viewing link in an incognito window and hand it to Phước by 11/12 at 12:00.
