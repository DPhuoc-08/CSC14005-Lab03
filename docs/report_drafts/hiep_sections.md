# Hiệp's report sections (issue #23, L-R2)

Ready to paste into Prism. §IV-A is in `paper_protocol_metrics.md`. Numbers come from `reports/facts.yaml` once #16 and #19 have produced them; until then every cell is `TODO(#issue)` and is not replaced by prose.

---

## IV-B. Our Setup and Measurement Protocol

**Data and stream.** We use ViReCAX (obtained from the authors) and EMSCAD, a public English job-posting set with real and fake labels. For each dataset, 20% of the training posts form the initial set and the remaining 80% form a stream of 52 batches of 128 posts. Streams are fixed per seed (0, 1, 2), so all strategies see the same posts. The encoder is frozen; only the head is trained, on cached embeddings.

**Compared systems.** Offline 100% trains once on the whole stream. S1, S2 and S3 follow the paper (Section IV-A) with $E\in\{1,5\}$ epochs per batch. The row "offline 20%" is version 0 of the S1 runs, before any batch arrives. The review queue of the app serves S2: a candidate model trained on a batch replaces the served model only if it passes the dev check.

**Pre-registration.** Before a run produces numbers, its hypothesis, baseline, metric and success rule are committed to `reports/registry.csv`.

**Test lock.** Test labels sit in a separate file that only one function opens. Without the unlock flag the code never reads it. Each dataset is unlocked once; the unlock is logged (time, commit, label hash, run ids) before any test table is written, and a second unlock needs a recorded reason. Model selection, including $E^*$ below, uses dev only.

**Statistics.** Results are mean $\pm$ standard deviation over three seeds. Differences between systems use a paired bootstrap with $B=10{,}000$: the same resampled posts are used for both systems and all seeds, and we report the 95% percentile interval.

**Choice of $E^*$.** For each dataset, $E^*\in\{1,5\}$ is the value with the higher mean dev Macro F1 of the served model after the last batch, averaged over S1, S2, S3 and seeds; a tie goes to 5.

**Claims of the app (C1–C3).** C1 and C2 have their baseline, metric and success rule committed to `reports/registry.csv` before any number exists. C3 is registered before it is measured (TODO(#69): confirm the entry exists before pasting into Prism).

- *C1, update cost.* Seconds per S2 update at $E^*$ against the seconds of retraining offline 100%, on the same device, together with the Macro F1 difference of the two served models after the last batch (success: update cheaper on both datasets and the lower bound of the interval of the S2 minus offline 100% difference above the non-inferiority margin $-0.02$, fixed before any number and not relaxed afterwards).
- *C2, triage.* Recall of abnormal posts in the first 10%, 20% and 30% of the queue ordered by predicted risk, against a simulated arrival order. Risk is $P(\text{WARNING})+P(\text{SEEDING})$ on ViReCAX and $P(\text{FAKE})$ on EMSCAD. The data have no posting time, so the simulated control is the row order of the split. EMSCAD is split at random with stratification, so this control is close to random order, not true arrival order; we state this limit in Section V-C. Success: the lower bound of the interval of the recall difference is above 0 at every $k$ on both datasets. Reported on test.
- *C3, deployment cost.* Number of services and installation steps against the online architecture of the paper, and startup time, peak RAM and p50/p95 scoring latency of our app. If the app does not run, C3 is `not measured`.

---

## V-C (tables and figures of C1–C3)

| Claim | Dataset | Baseline | Metric | Measured | 95% CI | Rule met |
|---|---|---|---|---|---|---|
| C1 | ViReCAX | offline 100% | s/update vs s | TODO(#16) | TODO(#16) | TODO(#16) |
| C1 | EMSCAD | offline 100% | s/update vs s | TODO(#19) | TODO(#19) | TODO(#19) |
| C2 | ViReCAX | simulated arrival order | recall at 10/20/30% | TODO(#16) | TODO(#16) | TODO(#16) |
| C2 | EMSCAD | simulated arrival order | recall at 10/20/30% | TODO(#19) | TODO(#19) | TODO(#19) |
| C3 | app | paper architecture | startup, RAM, p50/p95 | TODO(#69) | n/a | `not measured` if the app is not run |

Tables and figures: `reports/tables/c1_<ds>_<split>.md`, `c2_<ds>_<split>.md`, `reports/figures/c2_<ds>_<split>.png`. Captions state the split (dev in the 06/12 draft, test after the unlock), $E^*$ and the device.
