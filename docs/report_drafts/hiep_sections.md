# Hiệp's report sections (issue #23, L-R2)

Ready to paste into Prism. §IV-A is in `paper_protocol_metrics.md`. Numbers come from `reports/facts.yaml` once #16 and #19 have produced them; until then every cell is `TODO(#issue)` and is not replaced by prose.

---

## IV-B. Our Setup and Measurement Protocol

**Data and stream.** We use ViReCAX (obtained from the authors) and EMSCAD, a public English job-posting set with real and fake labels. For each dataset, 20% of the training posts form the initial set and the remaining 80% form a stream of 52 batches of 128 posts. Streams are fixed per seed (0, 1, 2), so every strategy sees the same posts in the same order. The encoder is frozen: embeddings are computed once, and only the classification head is trained on the cache on CPU.

**Compared systems.** Offline 100% trains once on the whole stream. S1, S2 and S3 follow the paper (Section IV-A) with $E\in\{1,5\}$ epochs per batch. The row "offline 20%" is version 0 of the S1 runs, before any batch arrives. The review queue of the app serves S2: a candidate model trained on a batch replaces the served model only if it passes the dev check.

**Pre-registration.** Before a run produces numbers, its hypothesis, baseline, metric and success rule are committed to `reports/registry.csv`. A report step refuses runs whose manifest hash differs from the current data manifest. Everything in the tables is recomputed from the stored probabilities of each version, never from training logs.

**Test lock.** Test labels sit in a separate file that only one function opens. Without the unlock flag the code never reads it; a test enforces this. Each dataset is unlocked once. The unlock writes a line (time, commit, label hash, run ids) to `reports/test_unlock.log` before any test table is written, and a second unlock needs a recorded reason. Model selection, including the choice of $E^*$ below, uses dev only.

**Statistics.** Results are mean $\pm$ standard deviation over three seeds. Differences between systems use a paired bootstrap with $B=10{,}000$: the same resampled posts are used for both systems and all seeds, and we report the 95% percentile interval. An interval that contains 0 is reported as "no evidence of a difference".

**Choice of $E^*$.** For each dataset, $E^*\in\{1,5\}$ is the value with the higher mean dev Macro F1 of the served model after the last batch, averaged over S1, S2, S3 and seeds; a tie goes to 5.

**Claims of the app (C1–C3).** Each claim has a baseline and a success rule registered in advance.

- *C1, update cost.* Seconds per S2 update at $E^*$ against the seconds of retraining offline 100%, on the same device, together with the Macro F1 difference of the two served models after the last batch (success: update cheaper on both datasets and the lower bound of the interval above $-0.02$).
- *C2, triage.* Recall of abnormal posts in the first 10%, 20% and 30% of the queue ordered by predicted risk, against arrival order. Risk is $P(\text{WARNING})+P(\text{SEEDING})$ on ViReCAX and $P(\text{FAKE})$ on EMSCAD. The dataset has no timestamps, so arrival order is the row order of the split, a proxy that we state in Section V-C. Success: the lower bound of the interval of the recall difference is above 0 at every $k$ on both datasets. Reported on test, because S2 used dev to select versions.
- *C3, deployment cost.* Number of services and installation steps against the online architecture of the paper, and startup time, peak RAM and p50/p95 scoring latency of our app, with commit and device. If the app does not run, C3 is `not measured`.

---

## V-C (tables and figures of C1–C3)

| Claim | Dataset | Baseline | Metric | Measured | 95% CI | Rule met |
|---|---|---|---|---|---|---|
| C1 | ViReCAX | offline 100% | s/update vs s | TODO(#16) | TODO(#16) | TODO(#16) |
| C1 | EMSCAD | offline 100% | s/update vs s | TODO(#19) | TODO(#19) | TODO(#19) |
| C2 | ViReCAX | arrival order | recall at 10/20/30% | TODO(#16) | TODO(#16) | TODO(#16) |
| C2 | EMSCAD | arrival order | recall at 10/20/30% | TODO(#19) | TODO(#19) | TODO(#19) |
| C3 | app | paper architecture | startup, RAM, p50/p95 | TODO(#69) | n/a | `not measured` if the app is not run |

Tables and figures: `reports/tables/c1_<ds>_<split>.md`, `c2_<ds>_<split>.md`, `reports/figures/c2_<ds>_<split>.png`. Captions state the split (dev in the 06/12 draft, test after the unlock), $E^*$ and the device.
