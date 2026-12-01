# Application specification: a risk-ranked moderation queue with online S2 updates

Issue #62 (L-O0). Owner: Phước; review: Hiệp. This file fixes the users, use case, functions, terms and claims of the Option 1 application, so that §I-A/C, §III-C, §V-C, §V-F and the Conclusion describe the same design. Claim wording is registered in `reports/registry.csv` (rows `C1`, `C2`; `C3` follows in #69) before any number is measured. Section §III-C-1 for Prism is at the end.

## 1. Problem and users
**Users.** Moderators of a small Vietnamese recruitment website (a few people, no data-science staff) who must approve or flag every new job posting before job seekers see it.

**Problem.** On a live site, fraudulent or misleading postings are usually a small share of all postings (4.87% FAKE in EMSCAD), and finding them means reading every posting in the order it arrives. ViReCAX over-represents them: 57% of its training postings are WARNING or SEEDING (4,783 of 8,437, `manifests/virecax.json`), so ranking results on ViReCAX come from a favourable setting and EMSCAD is the closer proxy for a real rate (§V-F). Moderators also produce a stream of confirmed labels that the site never reuses, so a static classifier drifts while the labels that could correct it are thrown away.

**Why it is useful.** Ranking the queue by predicted risk lets moderators reach abnormal postings first (C2), and turning their confirmations into small, dev-checked model updates keeps the model current without retraining from scratch (C1), on a laptop-sized stack (C3).

## 2. Use case: from a new posting to a confirmed label
1. A posting arrives through a form with the ViReCAX fields; the fields are joined by the same function as in training (`data/virecax.py`, K5).
2. The served model version scores it: probabilities of CLEAN, WARNING and SEEDING, and the risk score P(WARNING) + P(SEEDING).
3. The posting enters the queue, sorted by risk score (highest first). The moderator sees the scores and the version that produced them.
4. The moderator confirms or corrects the label. Each posting counts once; relabelling the same posting replaces its label and does not add a sample.
5. When 128 new confirmed labels have accumulated, the app trains a candidate version from the served one with the S2 rule (§5). The candidate becomes the served version only if its dev Macro F1 is strictly higher; otherwise the served version stays.
6. The moderator (as operator) can list versions with their dev Macro F1 and status, and roll back to a saved version. A rollback is a manual action, logged separately from the automatic S2 decision.

## 3. Functions
| Function | What it does | New in this lab or reused |
|---|---|---|
| Score | Form input with validation; three-class probabilities and risk score from the served version; postings outside the embedding cache are encoded on the fly (#65) | Model, S2 rule and field template reused from the paper and its code; out-of-cache encoding and the form are new |
| Queue and labels | Risk-sorted queue; confirm or correct a label; progress towards the next 128-label batch; duplicate labels never counted twice | New |
| Update and versions | S2 candidate on each full batch, accepted only on strictly higher dev Macro F1; version list (dev F1, accepted or rejected); manual rollback | S2 acceptance rule reused (`strategies/s1_s3.py`, after the original `online_training_2.py`); version store, rollback and the UI are new |

**Difference from ViJobGuard (course project, same dataset).** ViJobGuard classifies one posting at a time with PhoBERT and TF-IDF + LR, adds risk features, OCR of screenshots and explanations, and never updates its model after deployment. This app does not import ViJobGuard code (plan rule 6): it uses DistilBERT-CNN on frozen cached embeddings, a queue rather than single predictions, and an online S2 update loop with version management.

**Reused, with source:** DistilBERT-CNN and the S1–S3 strategies (paper; `quocnguyenx43/ViReCAX` at `223137a`); multilingual DistilBERT weights (Hugging Face model card); Gradio for the UI. **New:** risk-ranked queue, label intake that feeds S2 batches, version store with rollback, and the measurements C1–C3.

## 4. Terms (use these words in every section)
| Term | Meaning |
|---|---|
| posting | one job advertisement with the ViReCAX fields |
| risk score | P(WARNING) + P(SEEDING) on ViReCAX; P(FAKE) on EMSCAD |
| abnormal posting | label WARNING or SEEDING (ViReCAX), FAKE (EMSCAD) |
| queue | postings waiting for a confirmed label, sorted by risk score |
| confirmed label | the moderator's label for a posting; the latest one counts |
| batch | 128 new confirmed labels |
| candidate | the version trained on a batch, before the dev check |
| served version | the version that scores postings; changes only by an accepted candidate or a rollback |
| dev check | candidate accepted iff dev Macro F1 is strictly higher than that of the served version; ties keep the served version |
| rollback | manual return to a saved version; not part of S2 |

Test labels stay locked; the app never reads them. All draft numbers use dev; reported numbers use test after the unlock (#16).

## 5. Hand-off to the update loop (§III-C-2, #64, Phúc)
```
form ─▶ field template (K5) ─▶ DistilBERT embedding (cache or on-the-fly, #65) ─▶ CNN head (served version)
     ─▶ risk score ─▶ queue ─▶ confirmed label ─▶ [128 new labels?] ─no─▶ wait
                                                    │yes
                                                    ▼
                         candidate = S2 update of served version on the batch (E*, Adam state kept)
                                                    ▼
                         dev Macro F1 > served? ─yes─▶ served version = candidate (logged, accepted)
                                               └no──▶ keep served version, weights rolled back (logged, rejected)
   operator: list versions ─▶ rollback to a saved version (logged as manual)
```
§III-C-1 stops at "128 new labels trigger an S2 update"; §III-C-2 owns everything below that line, including the pseudocode. The rollback of rejected weights is our implementation; the original code keeps training from the rejected weights (#10, PR #60, line marked †).

## 6. Claims (registered before measurement)
| Code | Claim | Control | Measure | Evidence |
|---|---|---|---|---|
| C1 | An S2 update costs less time than retraining, with a Macro F1 loss of at most 0.02 | offline 100% (#17, #19) | mean `train_sec` per S2 update vs `train_sec` of offline 100%, same device; Macro F1 difference (S2 at E* minus offline 100%), 95% paired-bootstrap CI | `runs/` of #17–#19; dev for drafts, test after unlock (#16); registry row `C1` |
| C2 | A risk-ranked queue finds more abnormal postings early than simulated arrival order | simulated arrival order = row order of the split file (no posting times; for EMSCAD close to random order) | recall of abnormal postings in the top 10/20/30% of the queue; 95% paired-bootstrap CI of the difference | `eval/triage.py` (#69) on saved probabilities; registry row `C2` |
| C3 | The app is lighter to run than the paper's online architecture | Kafka/Spark/MongoDB architecture of the paper (sources in #63) | number of services and install steps; peak RAM, start-up time, scoring latency p50/p95 | measured on the running app (#69); the only cell allowed to read `not measured`, and only if the app does not run |
| C4 | Moderators work faster with the queue | — | user study | future work; protocol only, §V-F |

Success rules are those in the registry rows; they are not changed after numbers are seen (C1 margin 0.02 fixed on 29/11, #62).

---

## §III-C-1 Application design (for Prism, ≤ 300 words)

**Application design.** We target moderators of a small Vietnamese recruitment website who approve every new posting before it is published. Abnormal postings are usually rare on a live site (4.87% in EMSCAD; ViReCAX over-represents them at 57%), yet finding them requires reading postings in arrival order, and the labels that moderators confirm are never fed back to the model. Our application turns DistilBERT-CNN into a moderation queue with three functions. (i) *Score:* a form takes the ViReCAX fields, joins them with the training template, and shows the three class probabilities and a risk score, P(WARNING) + P(SEEDING), together with the model version that produced them. (ii) *Queue and labels:* postings are sorted by risk score; the moderator confirms or corrects each label, and a posting counts once even if it is relabelled. (iii) *Update and versions:* every 128 new confirmed labels trigger an S2 update of the served version; the candidate is served only if its development Macro F1 is strictly higher, and the operator can list versions and roll back manually (Section III-C-2).

The model, the S2 rule and the field template are reused from the original paper and its code; the queue, the label intake, the version store with rollback, and on-the-fly encoding of unseen postings are new. Unlike ViJobGuard, a single-posting classifier built by our group on the same data, the application learns from moderator labels after deployment.

We make three claims, registered before measurement. C1: an S2 update takes less time than retraining on all data, with a Macro F1 loss of at most 0.02. C2: the risk-ranked queue reaches more abnormal postings in its top 10–30% than simulated arrival order. C3: the application needs fewer services and less memory than the paper's Kafka/Spark/MongoDB architecture. A user study (C4) is left for future work.
