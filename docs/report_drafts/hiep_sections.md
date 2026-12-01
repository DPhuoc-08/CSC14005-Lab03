# Hiệp's report sections (issue #23, L-R2)

Ready to paste into Prism. §IV-A is in `paper_protocol_metrics.md`. Numbers come from `reports/facts.yaml` once #16 and #19 have produced them; until then every cell is `TODO(#issue)` and is not replaced by prose.

---

## IV-B. Our Setup and Measurement Protocol

**Data and stream.** We use ViReCAX and EMSCAD, a public English set of real and fake job postings. For each dataset, 20% of the training posts form the initial set and the rest a stream of 52 batches of 128 posts, fixed per seed (0, 1, 2).

**Systems.** Offline 100% trains once on the whole stream. S1, S2 and S3 follow the paper (Section IV-A) with $E\in\{1,5\}$. "Offline 20%" is version 0 of the S1 runs. The app serves S2.

**Roles of the splits.** Dev selects the served version in S2 and S3 and fixes $E^*$, so dev numbers are selection numbers; the 06/12 draft labels them "dev", and reported results are test numbers after the unlock. The embedding step reads texts of all splits but no label. Test labels sit in one file that a single function opens; without the unlock flag the code never reads it. Each dataset is unlocked once, logged before any test table is written; a second unlock needs a recorded reason.

**Metrics in code.** Each version stores class probabilities; a prediction is their argmax, compared with the label. Accuracy, macro precision, macro recall and Macro F1 use scikit-learn with `average="macro"`, as in the paper; EMSCAD adds F1 of FAKE and PR-AUC. We report mean $\pm$ standard deviation over three seeds, and paired-bootstrap differences ($B=10{,}000$, 95% percentile interval).

**Registration and $E^*$.** Hypothesis, baseline, metric and success rule of each run are committed to `reports/registry.csv` before any number exists. $E^*\in\{1,5\}$ has the higher mean dev Macro F1 of the served model after the last batch, over S1–S3 and seeds; a tie goes to 5.

**App claims.** C1 and C2 are registered beforehand, C3 before it is measured (TODO(#69): confirm the entry).
- *C1, update cost.* Seconds per S2 update at $E^*$ against retraining offline 100% on the same device, plus the Macro F1 difference (success: cheaper on both datasets and the lower bound above the margin $-0.02$, fixed beforehand).
- *C2, triage.* Recall of abnormal posts in the first 10%, 20%, 30% of the queue ordered by risk ($P(\text{WARNING})+P(\text{SEEDING})$ on ViReCAX, $P(\text{FAKE})$ on EMSCAD) against a simulated arrival order, the row order of the split, since the data have no posting time. EMSCAD is split at random, so this control is near random order (Section V-C). Success: lower bound above 0 at every $k$, on test.
- *C3, deployment cost.* Services, installation steps, startup time, peak RAM and p50/p95 latency; `not measured` if the app does not run.

**Software and hardware.** Python 3.12 with the ranges in `requirements*.txt`; each run records exact library versions, commit, CPU model and core count in `meta.yaml` (TODO(#19): final versions). The cache is computed once on a Kaggle GPU; the frozen encoder is not run again, and the head trains on a Kaggle CPU with 4 threads. For C1 we rerun offline 100% and S2 at $E^*$ as `*_timing` configurations in one session; a ratio is reported only if both show the same CPU model and core count.

**Deviations.** Table IV-1 lists where the paper and the original code differ (D) and where we chose differently (K). We reuse the Hugging Face weights and the paper's protocol; everything else is ours.

**Table IV-1.** Deviations of the paper (D) and of our reproduction (K) from the original code (the table is not counted in the 550-word limit of Section IV-B).

| Code | Deviation | Reason (K) / our handling (D) |
|---|---|---|
| D6 | DistilBERT vector is the mean over all 512 positions, padding included | We copy it, so cached vectors match the original input |
| D10 | S2 evaluates the dev-best versions on test | We select on dev only and report test after the unlock |
| D11 | Initial model and stream serialise fields differently | One template (K2, K5) for training, stream and app |
| D13 | ACSA loader shuffles, so the logged metric covers only the last 22 dev or 14 test posts | Task 2 is out of scope; no comparison on Task 2 |
| D14 | LSTM head gets a 2-D tensor, so a minibatch is one sequence | Kept for ViSoBERT-LSTM (#30), with a test |
| D17 | ViSoBERT checkpoint lacks pooler weights, so they start random | K9 |
| D18 | `reload_model()` loads only when the best version changes, so a rejected candidate stays in memory | K10 |
| K1 | NFC normalisation before any text clean-up | Equal text gets one form, so cache keys and the app agree |
| K2 | The 21 field labels are assigned by column name; birth year and age stay empty | The original assigns by position (D11); names are safe across files |
| K3 | The cache is computed in `eval()`, fp32, no dropout | The original leaves encoder dropout (0.1) on; the cache removes the noise |
| K4 | Seeds set `random`, NumPy and PyTorch | Identical reruns, and seed 0, 1, 2 give the spread we report |
| K5 | One field template shared by data preparation and the app | The app scores exactly the text that was trained on |
| K6 | S2 accepts only if dev F1 is strictly above the best so far, v0 included | A tie is not "better" (paper p. 14), so the old model stays |
| K7 | S3 merges the 4 latest batches (512 posts) every 4th batch | M = 4 as in `config.yaml:46` |
| K8 | TODO(K8): copy from plan v3.4 | TODO(K8) |
| K9 | Pooler initialised with fixed seed 0 and its hash recorded | The original uses an unseeded random pooler; we make the cache reproducible |
| K10 | A rejected S2/S3 candidate is rolled back to the best weights (`restore()`) | Matches "the old model remains in use" (paper p. 14); the app serves a model that passed the dev check |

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
