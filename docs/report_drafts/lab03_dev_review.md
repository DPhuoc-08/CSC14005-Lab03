# Online job posting moderation with development-gated updates

**Development draft for group review · 2 December 2026**

This draft follows the IEEE section order. The [team Prism document](https://prism.openai.com/?u=4a6257b2-2e38-4eb9-835f-491dc5d6b1eb&pg=1&m=conference_101719.tex) remains the report source for the final PDF. Team results below use development labels. Test values and real-app measurements are pending the milestones recorded in [#16](https://github.com/DPhuoc-08/CSC14005-Lab03/issues/16), [#19](https://github.com/DPhuoc-08/CSC14005-Lab03/issues/19) and [#69](https://github.com/DPhuoc-08/CSC14005-Lab03/issues/69).

## Abstract

We reproduce three incremental learning strategies for abnormal job posting detection and design a risk-ranked moderation queue that reuses confirmed labels for candidate updates. We train a classification head on frozen multilingual DistilBERT embeddings and evaluate the approach on ViReCAX and EMSCAD. S2 updates take less training time than full offline retraining in the recorded timing session. On development data, the lower confidence bounds of the quality differences fall below the prespecified non-inferiority margin. Risk ordering improves early recall against simulated arrival order at all registered review budgets on both datasets. Final quality conclusions depend on the locked test sets. Real-app deployment costs remain to be measured.

## I. Introduction

### A. Problem and users

Moderators at small recruitment sites need to decide which postings to examine first and which require correction. A classifier can prioritize a queue while keeping the decision with the moderator. Confirmed labels can then feed incremental updates under a fixed development-set check.

### B. Target paper

We select *Abnormal job postings detection with explanation on Vietnamese job hunter platforms* by Vuong-Quoc Huynh Nguyen, Bao-Khanh Phuoc Truong, Anh Hoang Tran, Duong Tien Pham, Son T. Luu, and Trong-Hop Do, published in *Neural Computing and Applications* (Springer, Vol. 38, Article 445, 2026; DOI: `10.1007/s00521-026-12153-5`). In the 2025 SCImago Journal & Country Rank, the journal is Q1 in Artificial Intelligence (99 of 549) and Software (79 of 527). It has an SJR of 1.067 and an H-index of 166 (checked 26 November 2026).

We chose this paper for three reasons. First, it introduces ViReCAX, a Vietnamese abnormal job-posting corpus (12,054 postings) combining three-class fraud/seeding detection, aspect-level verification, and natural-language explanations. Second, it evaluates three batch online-learning strategies (S1–S3) and releases reference code (`quocnguyenx43/ViReCAX`), enabling controlled reproduction under frozen encoder embeddings. Third, the results motivate testing how development-set model selection behaves across updates and datasets before using S2 in a proposed moderation queue.

### C. Contributions

The reproduction reuses the paper's DistilBERT-CNN model family and its S1–S3 update strategies. Our contributions are a seeded comparison on ViReCAX, an EMSCAD evaluation with the same stream design, and a proposed single-process queue that combines risk ranking, label intake, candidate updates and manual rollback. We evaluate training cost and predictive quality separately from queue recall and deployment costs.

## II. Related Work

### A. Related research

Research related to our study falls into three main lines, alongside the baseline architectures benchmarked in the target paper.

**Online Recruitment Fraud (ORF) Datasets and Classifiers.** Vidros et al. (2016, 2017) formalized ORF detection and released EMSCAD (17,880 English postings, 4.84% fraudulent), which remains the primary public benchmark. Subsequent studies introduced localized corpora, including datasets from Bangladesh (Tabassum et al., 2021), Australia (GUMTREE; Mahbub et al., 2022), and Ghana (Dake, 2023). Most prior classifiers focus on EMSCAD using ensemble learning (Alghamdi & Alharby, 2019), Bi-LSTM (Anita et al., 2021, 98% accuracy), feature engineering (Mehboob & Malik, 2021), and hyperparameter-tuned SVM with Gradient Boosting (Rofik et al., 2024, 98.88% accuracy). In Vietnamese NLP, related domain corpora address multi-label job-title classification (Tran et al., 2021), hate-speech spans (ViHOS; Hoang et al., 2023), e-commerce complaints (UIT-ViOCD; Nguyen et al., 2021), lexical normalization (ViLexNorm; Nguyen et al., 2024), and spam reviews (ViSpamReviews; Van Dinh et al., 2022; Van Dinh & Luu, 2024), yet none target Vietnamese ORF with explanations.

**Aspect-Level Verification and Explainable NLP.** Aspect-Based Sentiment Analysis (ABSA/ACSA; SemEval-2016 Task 5, Pontiki et al., 2016) and Vietnamese ABSA (UIT-ViSD4SA; Thanh et al., 2021) evaluate sentiment per predefined category. For model interpretability, post-hoc attribution methods such as LIME (Ribeiro et al., 2016) and SHAP (Lundberg & Lee, 2017) estimate local feature importance, whereas rationale-based supervision (Zaidan et al., 2007) embeds human-understandable evidence directly into training annotations.

**Online and Continual Learning.** Under streaming data and concept drift (Gama et al., 2014), incremental learning updates models sequentially without full retraining (Vakili & Karimi, 2021). Updates may improve adaptation while degrading performance on earlier examples. This trade-off motivates comparing the paper's immediate promotion and development-set selection strategies on each benchmark.

**Paper Comparison Models.** For Task 1 and Task 2 classification (Table 12 of Nguyen et al., 2026), the paper benchmarks six pretrained transformers: monolingual Vietnamese encoders PhoBERT (Nguyen & Nguyen, 2020), ViSoBERT (Nguyen et al., 2023), and CafeBERT (Do et al., 2024), alongside multilingual encoders mBERT (Devlin et al., 2019), XLM-R (Conneau et al., 2020), and DistilBERT (Sanh et al., 2019); PhoBERT, CafeBERT, mBERT, and XLM-R are evaluated only in their base form (fully connected head), whereas ViSoBERT and DistilBERT are additionally evaluated with LSTM and CNN classifier heads. For Task 3 explanation generation, it evaluates ViT5 (Phan et al., 2022) and BARTpho (Tran et al., 2021).

### B. Existing moderation workflows

**ViReCAX reference system.** The released system collects individual postings through a browser extension and displays predictions that users can correct. Its deployment instructions call for Kafka with ZooKeeper, Spark and MongoDB. They also describe creating message topics, initializing database collections and model-version records, and launching the client and prediction processes. The training process reads the training collection by default; operators can configure it to use reported feedback instead. These setup steps motivate the proposed local application for a small moderation team, where the review queue and model state are kept locally. C3 compares documented setup requirements and reports runtime measurements for the local application once it can be run. C1 separately compares a single S2 update with offline retraining on the same benchmark and device. [ViReCAX system documentation][virecax]

**LinkedIn job reporting.** LinkedIn documents a workflow in which a member opens a specific posting, selects a reason for reporting it, and submits it for review. LinkedIn's teams can then review, correct or remove the posting. A member must first encounter the posting to use this reporting route. The proposed moderation queue instead gives the reviewer a ranked list of incoming postings and collects confirmed labels for later S2 updates. C2 compares risk ranking with split-row order under the same review budget. Row order simulates arrival and does not establish posting time. The experiment cannot establish LinkedIn's internal triage order or compare the performance of the two platforms. [LinkedIn Help][linkedin]

[virecax]: https://github.com/quocnguyenx43/ViReCAX/blob/223137a6b13872888dac335bd8d2611be48fdeb6/system/README.md
[linkedin]: https://www.linkedin.com/help/linkedin/answer/a513290/reporting-jobs-on-linkedin?lang=en

## III. Proposed Model and Method

### A. Paper's method

Nguyen et al. (2026) formulate abnormal Vietnamese job-posting detection as a three-task pipeline over structured attributes serialized into `[CLS] <caption_1>: <value_1> [SEP] ...` sequences. **Task 1** classifies each posting into `CLEAN`, `WARNING`, or `SEEDING`; **Task 2** assigns a verification level (`POSITIVE`, `NEGATIVE`, `NEUTRAL`, or `NOT-MENTIONED`) to four attribute groups (`TITLE`, `DESC`, `COMPANY`, `OTHER`); and **Task 3** generates a template-grounded Vietnamese explanation conditioned on the input posting and predicted Task 1/Task 2 labels. For classification baselines, the authors fine-tune BERTology encoders topped with fully connected, LSTM, or CNN heads (using one shared encoder across the four heads of Task 2) trained with Adam and cross-entropy loss; for explanation generation, they fine-tune ViT5 and BARTpho sequence-to-sequence models.

To simulate production deployment, the authors split the training set into 20% offline initialization and 80% streaming batches (128 postings per batch) and compare three incremental update strategies: **S1** updates on each incoming batch and immediately deploys the new weights; **S2** evaluates each updated model on the development set and promotes it only if dev performance improves over the best checkpoint; and **S3** updates on individual incoming batches except at every $M$-th batch (for a predefined factor $M$, illustrated as $M=4$ in the paper and set in upstream `system/config.yaml:46`), where it trains on the merged window of all $M$ batches in place of updating on the $M$-th batch alone.

**Difference from prior work.** Unlike earlier ORF studies (e.g., on EMSCAD) that rely on static offline binary classification without structured rationales, and unlike post-hoc feature attribution (LIME/SHAP), ViReCAX integrates ACSA-style multi-aspect verification with explicit natural-language explanations and evaluates batch online-learning adaptation (S1–S3) under continuous data arrival.

### B. Model and training

The encoder embeds each captioned posting and the pipeline averages token embeddings, including padded positions. The frozen vector feeds two one-dimensional convolutions, global max pooling and a fully connected classification head. We train the head with cross-entropy and Adam on cached vectors. An incoming app posting outside the cache is embedded on demand. The full architecture, objective and strategy pseudocode are in the [model section](model_theory.tex). The Prism synchronization is under [PR #102](https://github.com/DPhuoc-08/CSC14005-Lab03/pull/102).

![DistilBERT-CNN architecture](../../reports/figures/architecture.png)

### C. Moderation queue and versioning

The served model assigns probabilities to the three ViReCAX classes. The queue sorts by P(WARNING) + P(SEEDING), records the version used for scoring and lets a moderator confirm or correct each label. When 128 distinct confirmed postings are available, S2 trains a candidate on that batch. The candidate becomes the served version only if development Macro F1 strictly improves. The operator can restore an earlier accepted version through a separate manual action. [Application specification](../../reports/proposals/app.md)

The end-to-end backend and app evidence remain assigned in [#67](https://github.com/DPhuoc-08/CSC14005-Lab03/issues/67) and [#69](https://github.com/DPhuoc-08/CSC14005-Lab03/issues/69).

## IV. Experimental Setup

### A. Paper protocol and metrics

**Metrics.** Task 1 of the paper is three-class classification. For class $c\in\{1,\dots,K\}$ ($K=3$) let $TP_c$, $FP_c$, $FN_c$ be the true positives, false positives and false negatives, and $N$ the number of samples. We report
$$\mathrm{Acc}=\frac{1}{N}\sum_{c}TP_c,\quad P_c=\frac{TP_c}{TP_c+FP_c},\quad R_c=\frac{TP_c}{TP_c+FN_c},\quad F1_c=\frac{2P_cR_c}{P_c+R_c},$$
$$\text{Macro-}P=\frac1K\sum_c P_c,\quad \text{Macro-}R=\frac1K\sum_c R_c,\quad \text{Macro F1}=\frac1K\sum_{c}F1_c .$$
Macro F1 is the unweighted mean over classes, so every class counts equally. The paper lists Accuracy, Precision, Recall and F1 (p. 17) without stating the averaging, so we use the standard macro average for multi-class tasks. It suits the label distribution: ViReCAX is only roughly balanced, and a majority-class predictor can still gain Accuracy while missing the smaller SEEDING class. On EMSCAD, our second dataset, the fraud class is rare, and Macro F1 stops the majority class from hiding failures on it.

**Data.** ViReCAX (Vietnamese job postings from job-hunter platforms) has 12,054 postings split 7:1:2 into train, dev and test with 8437, 1205 and 2412 postings (paper Table 7, p. 10). Task 1 labels are CLEAN, WARNING and SEEDING. In train they make up 43.31%, 32.80% and 23.89%; dev and test have nearly the same proportions. Preprocessing (p. 17): emojis and HTML tags are removed, text is lowercased, and letters, digits and special characters are kept because strings such as "20h/1 week" carry meaning. Stopwords are not removed (p. 9), and inputs are padded to at most 512 tokens (256 for PhoBERT).

**Online protocol.** The training set is split 20% / 80% (p. 14). The 20% part trains an offline baseline. The 80% part is replayed as a stream of batches (we use 128 postings per batch, taken from the original code). S1 trains on each batch and deploys the result; S2 deploys it only if dev performance beats the best earlier model; S3 uses a merged batch at every $M$th update in place of the current batch alone. The paper illustrates $M=4$ (pp. 14–16), which the authors' code also sets (`system/config.yaml:46`). Each setting runs with $E\in\{1,5\}$ epochs (Table 16, p. 20), and the version to report is chosen on dev. Our code follows the same split and strategies, and only the dev set drives selection.

**Hyperparameters and environment.** For classification the paper reports batch size 32, learning rate 0.01, 20 epochs, early stopping after 5 epochs without dev-loss decrease, Adam with cross-entropy, and an NVIDIA RTX A6000 (48GB) under PyTorch (p. 17). The paper reports 0.01. The authors' original code uses $10^{-3}$ for offline and online classification (`baseline/coms/task_1/cnn_train_eval.sh:24`, `system/config.yaml:52`, `system/processor/model_2n.py:319`). Our encoder is frozen and only the head is trained on cached embeddings; embeddings are computed once on GPU and the online stage runs on CPU.

**Details clarified by the original code.** For DistilBERT, the offline loader removes `[CLS]` and converts `[SEP]` to `</s>`, whereas the online training loader keeps both markers (D5, `baseline/my_datasets.py:28` and `system/processor/model_2n.py:38–56`). Its unmasked mean over token vectors includes padding (D6, `baseline/models.py:106` and `system/processor/model_2n.py:132`). The paper reports a length of 512 for DistilBERT, while the online config sets 400 for classification and 500 for aspect analysis (D7, `system/config.yaml:54,61`). The online batch size is 128 (D8, `system/config.yaml:45`). The paper reports no seed count or run-to-run variance (D9, p. 20). The online stream combines renamed fields by column name, while the initialization template uses positional field labels (D11, `system/experiments/utils.py:31–54` and `baseline/utils.py:18–23`). These differences limit direct comparisons with our reproduction.

### B. Reproduction protocol and differences

**Data and stream.** We use ViReCAX and EMSCAD, a public English set of real and fake job postings. For each dataset and seed (0, 1, 2), the initial set contains 1,687 posts. The stream contains 6,656 posts in 52 batches of 128. The 94 posts left over after forming full batches are unused.

**Systems.** Offline 100% trains once on the initial set and all 52 batches, totaling 8,343 posts. S1, S2 and S3 follow the paper (Section IV-A) with $E\in\{1,5\}$. "Offline 20%" is version 0 of the S1 runs. The app serves S2.

**Roles of the splits.** Dev selects the served version in S2 and S3 and fixes $E^*$, so dev numbers are selection numbers; the 06/12 draft labels them "dev", and reported results are test numbers after the unlock. The embedding step reads texts of all splits but no label. Test labels sit in one file that a single function opens; without the unlock flag the code never reads it. Each dataset is unlocked once, logged before any test table is written; a second unlock needs a recorded reason.

**Metrics in code.** Each version stores class probabilities. Scikit-learn compares their argmax with the true label to calculate accuracy, macro precision, macro recall and Macro F1. Precision, recall and F1 use `average="macro"`. EMSCAD also reports FAKE-class F1 and PR-AUC. We report means and population standard deviations across three seeds, with 95% percentile intervals for paired differences from 10,000 bootstrap samples.

**Registration and $E^*$.** The registry records the run configurations and the rules for claim evaluation. We select $E^*$ from 1 and 5 by comparing mean development Macro F1 of the model served after the last batch across S1–S3 and all three seeds. Ties select 5.

**App claims.** C1, C2 and C3 are all registered in `reports/registry.csv` before they are measured.
- *C1, update cost.* Seconds per S2 update at $E^*$ against retraining offline 100% on the same device, plus the Macro F1 difference (success: cheaper on both datasets and the lower bound above the margin $-0.02$, fixed beforehand).
- *C2, triage.* Recall of abnormal posts in the first 10%, 20%, 30% of the queue ordered by risk ($P(\text{WARNING})+P(\text{SEEDING})$ on ViReCAX, $P(\text{FAKE})$ on EMSCAD) against a simulated arrival order, the row order of the split, since the data have no posting time. EMSCAD is split at random, so this control is near random order (Section V-C). Success: lower bound above 0 at every $k$, on test.
- *C3, deployment cost.* Services, installation steps, startup time, peak RAM and p50/p95 latency; `not measured` if the app does not run.

**Software and hardware.** The local setup targets Python 3.12. Each run records its actual Python and library versions, commit, CPU model and core count in `meta.yaml`. For example, the EMSCAD baseline records Python `3.13.18` on Kaggle. The cache is computed once on a Kaggle GPU, and the classifier head trains from the stored vectors on CPU. C1 uses the separate `*_timing` pair from one Kaggle session with matching CPU metadata.

**Deviations.** Table IV-1 lists where the paper and the original code differ (D) and where we chose differently (K). We reuse the Hugging Face weights and the paper's protocol; everything else is ours.

**Table IV-1.** Deviations of the paper (D) and of our reproduction (K) from the original code (the table is not counted in the 550-word limit of Section IV-B).

| Code | Deviation | Reason (K) / our handling (D) |
|---|---|---|
| D1 | The paper reports learning rate 0.01, the original code uses $10^{-3}$ | We use $10^{-3}$, as the code does |
| D3 | S3 trains on the 4 merged batches, not batch $k$, at every 4th batch, and selects on dev | We follow it (M = 4) |
| D5 | The offline loader removes `[CLS]` and turns `[SEP]` into `</s>`; the online loader keeps both | One field template for all stages (K5) |
| D6 | DistilBERT vector is the mean over all 512 positions, padding included | We copy it, so cached vectors match the original input |
| D8 | The paper gives no batch size for the stream; the code uses 128 | We use 128, so the stream has 52 batches |
| D10 | S2 evaluates the dev-best versions on test | We select on dev only and report test after the unlock |
| D11 | Initial model and stream serialise fields differently | One template (K2, K5) for training, stream and app |
| D12 | S3 starts after the first post of the stream | K7 |
| D13 | ACSA loader shuffles, so the logged metric covers only the last 22 dev or 14 test posts | Task 2 is out of scope; no comparison on Task 2 |
| D14 | LSTM head gets a 2-D tensor, so a minibatch is one sequence | Kept for ViSoBERT-LSTM (#30), with a test |
| D15 | The paper picks $E$ and highlights 52.62 at $E=1$ on test (p. 19) | We fix $E^*$ on dev |
| D17 | ViSoBERT checkpoint lacks pooler weights, so they start random | K9 |
| D18 | `reload_model()` loads only when the best version changes, so a rejected candidate stays in memory | K10 |
| K1 | NFC normalisation before any text clean-up | Equal text gets one form, so cache keys and the app agree |
| K2 | The 21 field labels are assigned by column name; birth year and age stay empty | The original assigns labels by position (`utils.py:21-23`), so with 19 columns `min_age` carries the birth-year label |
| K3 | The cache is computed in `eval()`, fp32, no dropout (D2) | Frozen encoder: one GPU pass, then CPU runs. Side effect: the encoder dropout (0.1) the original keeps on during training is lost (Section V-F) |
| K4 | Seeds set `random`, NumPy and PyTorch (D9) | Identical reruns, and seed 0, 1, 2 give the spread the paper does not report |
| K5 | One field template shared by data preparation and the app | The app scores exactly the text that was trained on |
| K6 | S2 accepts only if dev F1 is strictly above the best so far, v0 included | The original is undefined on ties: `find_one(sort=...)` takes the largest `avg_f1` and does not say which version wins a tie |
| K7 | S3 does not skip the first post of the stream | D12 is an off-by-one in the original, not a design choice |
| K8 | EMSCAD preparation: the same field template and cleaning as ViReCAX, exact duplicates removed (groups with conflicting labels dropped), a stratified 70/10/20 split with data seed 0, and the training set subsampled to 8,437 posts | EMSCAD is in neither the paper nor the original code; the split ratio and training size follow ViReCAX, so the stream has the same 52 batches |
| K9 | Pooler initialised with fixed seed 0 and its hash recorded | The original uses an unseeded random pooler; we make the cache reproducible |
| K10 | A rejected S2/S3 candidate is rolled back to the best weights (`restore()`) | Matches "the old model remains in use" (paper p. 14); the app serves a model that passed the dev check |

### C. EMSCAD

To evaluate our online-learning pipeline beyond ViReCAX, we adopt the Employment Scam Aegean Dataset (EMSCAD; Vidros et al., 2017), obtained from the public Kaggle release (`https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction`, CC0: Public Domain license). EMSCAD contains 17,880 English job postings (866 fraudulent, 4.84%).

We format all 16 feature fields (`title`, `location`, `department`, `salary_range`, `company_profile`, `description`, `requirements`, `benefits`, `employment_type`, `required_experience`, `required_education`, `industry`, `function`, `telecommuting`, `has_company_logo`, `has_questions`) into `[CLS] <field>: <value> [SEP]` strings with lowercase space-separated captions and apply the identical ViReCAX normalization function (`preprocess_value`), preserving pre-masked `#URL_…#`, `#EMAIL_…#`, and `#PHONE_…#` placeholders. Exact-text deduplication removes 330 redundant rows across 281 same-label groups (0 conflicting-label groups), yielding 17,550 postings (856 `FAKE`, 4.88%).

Using stratified splitting (`seed=0`), we partition the deduplicated corpus 70/10/20 into `train_full` (12,285), `dev` (1,755), and `test` (3,510). To match ViReCAX's exact stream length (`1,687` initialization postings and `52 × 128` streaming batches, dropping 94 remainder rows), we stratified-subsample `train` to 8,437 postings (`seed=0`, 4.87% `FAKE`). For binary classification (`REAL=0`, `FAKE=1`), we adapt the classifier head from 3 classes to 2 classes (`C=2`) while using the same frozen encoder architecture and hyperparameters.

| Split | Rows | FAKE Count | FAKE (%) |
|---|---:|---:|---:|
| Raw CSV | 17,880 | 866 | 4.84 |
| Deduplicated (`-330`) | 17,550 | 856 | 4.88 |
| Train (subsampled, `seed=0`) | 8,437 | 411 | 4.87 |
| Dev (10%) | 1,755 | 86 | 4.90 |
| Test (20%, locked until GL3) | 3,510 | 171 | 4.87 |

## V. Results and Discussion

### A. ViReCAX reproduction

The table lists the paper's Task 1 test Macro F1 beside our development Macro F1 (mean ± population standard deviation over seeds 0, 1 and 2). Results are not directly comparable because the splits and implementation differ. K3 fixes the frozen encoder in evaluation mode. K5 uses the same field template at initialization and during streaming. K10 restores the best weights after a rejected update, which differs from the original trainer trajectory (D18). The development results support choosing E*=5 for the team's registered comparisons. The comparative test table remains pending #16. [Paper Table 16 values](../../reports/paper_table16.yaml)

| Configuration | Paper test Macro F1 (%) | Team dev Macro F1 (%) |
| --- | --- | --- |
| Offline 20% (v0) | 53.64 | 42.62 ± 5.97 |
| Offline 100% | — | 50.79 ± 1.09 |
| S1, E=1 | 44.67 | 40.07 ± 7.29 |
| S1, E=5 | 46.57 | 46.27 ± 5.86 |
| S2, E=1 | 50.67 | 46.10 ± 4.52 |
| S2, E=5 | 49.97 | 48.10 ± 3.58 |
| S3, E=1 | 52.62 | 47.97 ± 3.37 |
| S3, E=5 | 50.11 | 48.59 ± 2.97 |

### B. EMSCAD

Table V-B reports the final served DistilBERT–CNN model on EMSCAD dev. Values are percentages, shown as mean ± population standard deviation across seeds 0, 1 and 2. Offline 100% trains on all retained examples from initialization and the stream.

**Table V-B. EMSCAD baseline performance on the development split.**

| Method | Macro F1 (%) | FAKE F1 (%) | PR-AUC (%) |
|---|---:|---:|---:|
| Offline (100% train) | 77.31 ± 4.68 | 56.33 ± 9.26 | 69.29 ± 4.41 |
| S1 ($E=1$) | 60.41 ± 8.49 | 23.13 ± 16.86 | 51.25 ± 3.79 |
| S1 ($E=5$) | 64.52 ± 7.41 | 31.48 ± 14.90 | 44.71 ± 3.70 |
| S2 ($E=1$) | 65.82 ± 12.07 | 34.11 ± 24.12 | 47.06 ± 6.92 |
| S2 ($E=5$) | 73.77 ± 1.94 | 49.92 ± 3.68 | 49.61 ± 4.88 |
| S3 ($E=1$) | 69.11 ± 5.84 | 40.64 ± 11.23 | 43.64 ± 10.22 |
| S3 ($E=5$) | 74.11 ± 0.74 | 50.80 ± 1.30 | 53.44 ± 0.37 |

Offline 100% had the highest mean dev Macro F1, FAKE F1 and PR-AUC. Among the online strategies, S3 at $E=5$ had the highest mean dev Macro F1. S1 and S2 at $E=1$ each predicted every dev example as REAL for seed 1. Those runs had zero FAKE F1. The prespecified selection rule picked $E^*=5$ across S1–S3 on dev.

EMSCAD and ViReCAX scores cannot be compared directly because the datasets differ in language (English and Vietnamese), label cardinality (binary and three-class), and class balance (FAKE is rare on EMSCAD). We assess transfer qualitatively through strategy rankings and trends. The headline test scores are reserved for the authorized GL3 evaluation.

To reproduce the table from the [baseline runs](../../runs), run `PYTHONPATH=src python -m lab03.eval.report` from the repository root with the development data available. The EMSCAD rows are in `reports/tables/main_emscad_dev.csv`.

### C. Evidence for the moderation claims

**C1. Training time and quality.** All 15 timing runs used one Kaggle CPU session. Their `*_timing` metadata record a four-core Intel(R) Xeon(R) CPU @ 2.20 GHz and training commit `9d14cdf`. On dev, C1 meets the time condition (a) on both datasets. One S2 update at E*=5 takes less training time than full offline retraining. C1 is not met on quality (b) because both lower 95% confidence bounds fall below the registered −0.02 margin. The quality differences come from the original runs, and the final verdict uses test after the unlock. The accepted-update counts describe how often the served model changes. [Timing runs and session provenance](https://github.com/DPhuoc-08/CSC14005-Lab03/pull/101) · [Accepted-update facts](https://github.com/DPhuoc-08/CSC14005-Lab03/pull/105)

| Dataset | Offline train (s, mean ± SD) | S2 update (s) | Offline / update | Macro F1 difference [95% CI] | Updates accepted (seeds 0/1/2) |
| --- | --- | --- | --- | --- | --- |
| ViReCAX | 1429.50 ± 3.76 | 5.263 | 271.62× | −0.0269 [−0.0453, −0.0080] | 5/4/4 |
| EMSCAD | 1214.98 ± 343.02 | 5.252 | 231.32× | −0.0353 [−0.0636, −0.0062] | 6/5/5 |

**C2. Early recall.** Risk scores come from the S2 model served after the last batch at E*=5. Each row shows the recall difference between risk ordering and split-row order, with paired 95% confidence intervals. Split-row order simulates arrival. The stratified EMSCAD split gives no verified chronological order. On dev, the lower 95% confidence bound is above zero at every registered budget on both datasets. The final assessment uses test. [Registered protocol](../../reports/registry.csv)

| Review budget | ViReCAX Δ recall [95% CI] | EMSCAD Δ recall [95% CI] |
| --- | --- | --- |
| 10% | 0.0417 [0.0239, 0.0585] | 0.5620 [0.4699, 0.6563] |
| 20% | 0.0771 [0.0507, 0.1009] | 0.6357 [0.5211, 0.7377] |
| 30% | 0.0886 [0.0608, 0.1182] | 0.5814 [0.4856, 0.7010] |

**C3. Deployment costs.** Not measured in this draft. The architecture comparison uses documented setup and services. Startup time, peak RAM and out-of-cache scoring latency depend on the end-to-end app evaluation. [Measurement plan](https://github.com/DPhuoc-08/CSC14005-Lab03/issues/69)

### D. Error analysis

Each matrix sums the three dev confusion matrices from S2 at E*=5 using the version served after the last batch. ViReCAX has 1,828 errors across 3,615 predictions, including 741 instances of an abnormal posting predicted CLEAN. EMSCAD has 239 errors across 5,265 predictions, including 139 instances of a FAKE posting predicted REAL. The counts pool predictions across seeds. Padding and class imbalance are hypotheses for follow-up tests. Source tables and the expanded §V-D draft are under [#103](https://github.com/DPhuoc-08/CSC14005-Lab03/pull/103) and [#104](https://github.com/DPhuoc-08/CSC14005-Lab03/pull/104). Masked examples remain pending [#31](https://github.com/DPhuoc-08/CSC14005-Lab03/issues/31).

**ViReCAX dev**

| True / predicted | CLEAN | WARNING | SEEDING |
| --- | --- | --- | --- |
| CLEAN | 868 | 285 | 374 |
| WARNING | 375 | 540 | 267 |
| SEEDING | 366 | 161 | 379 |

**EMSCAD dev**

| True / predicted | REAL | FAKE |
| --- | --- | --- |
| REAL | 4907 | 100 |
| FAKE | 139 | 119 |

### E. Assessment of the original evidence

**Results and strengths.** Offline, DistilBERT-CNN reaches 56.32 Macro F1 on Task 1 (Table 12, p. 18), close to ViSoBERT-LSTM (56.80). Online, its best row is S3 with one epoch at 52.62 (Table 16, p. 20), below its own offline 20% row (53.64). The strategies are simple, and the released code and per-version logs made every check below possible.

**(a) Epoch choice.** Table 16 lists E = 1 and E = 5 for every strategy. Versions are picked on dev (D10), but the text highlights "52.62% with just one epoch of training under Strategy 3" (p. 19), comparing epoch settings on test scores. We choose E on dev.

**(b) Variability.** The paper gives no seed count or interval (D9), while describing performance as significantly enhanced (p. 20). Its E=1 test Macro F1 values are 52.62 for S3 and 50.67 for S2, a gap of 1.95 percentage points. On our ViReCAX development set at E=1, the standard deviations are 3.37 and 4.52 percentage points for S3 and S2, respectively. The registered S2 minus S3 difference at E=1 has a dev 95% interval of [−0.0314, −0.0060] in Macro F1 units. The test interval remains pending #16.

**(c) The offline 20% row.** Accuracy, precision and recall (56.14 / 58.98 / 53.90, Table 16) repeat those of the offline 100% row in Table 12 (p. 18), while the F1 values differ (53.64 and 56.32, D16). Our version 0 scores 42.62 ± 5.97% Macro F1 on dev.

**(d) Table 17.** Its DistilBERT-CNN rows for S1–S3 repeat the Task 1 rows of Table 16 exactly (p. 20). The released Task 2 logs give F1 27.92 / 28.41 (S1, E = 1 / 5), 28.54 / 26.52 (S2) and 37.57 / 30.68 (S3). None beats the Task 2 offline row (38.55), so the claim that online beats offline on Task 2 (pp. 19–20) is unsupported for DistilBERT-CNN. The online ACSA evaluation is also computed only on the final shuffled batch of 14 test postings, because the loader uses `shuffle=True` and `predictions` is overwritten after every batch (`model_2n.py:378–396, 665–710`, D13).

**(e) Input template.** The stream is formatted by `experiments/utils.py:31-87`, while the initial model was trained on `create_X` text (D11). This mismatch may depress all online rows; we have not isolated the effect, so it stays inconclusive. We use one template (K5).

**(f) Baseline.** The online comparisons in the paper use an offline baseline trained on 20% of the data (p. 19). In our ViReCAX development runs, full offline training reaches 50.79 ± 1.09% Macro F1 and the highest online mean is 48.59 ± 2.97% for S3 at E=5. The registered comparison of S2 with full offline training is in Section V-C.

**Oracle gap.** On ViReCAX dev, the difference between the highest candidate Macro F1 and the final served Macro F1 is zero for S2 and S3, consistent with their dev-based acceptance rule. The same calculation on test remains pending #16 and will measure the gap between the dev-selected served version and the best version in hindsight.

**Open questions.** Which dev metric drives acceptance in S2 and S3? Would the Task 2 ranking survive evaluation on the full test set? How much of the offline gap comes from (e)?

The [upstream evidence audit](../../reports/upstream_evidence.md) documents the log checks and D14/D17. The table for this section is under [PR #102](https://github.com/DPhuoc-08/CSC14005-Lab03/pull/102).

### F. Limitations and next experiments

Development labels drive version acceptance and epoch selection, leaving the test set for final evaluation. EMSCAD and ViReCAX differ in language, labels and class distribution. Neither dataset establishes performance on a live queue under posting drift. A future controlled study should test earlier discovery of abnormal postings against actual arrival order. Ablations can isolate the effects of cached padding, class imbalance and the rollback rule.

## VI. Conclusion

The development runs show that S2 can train a candidate in less time than full retraining, while the quality intervals fail the registered non-inferiority rule. The risk-ranked queue improves development recall against simulated arrival order at the measured cutoffs. The locked test evaluation and app runtime measurements remain necessary to assess these claims for the final report.

During this work, Đạt used Codex for code, documentation, test execution, results checks and review drafting, Antigravity for monitoring EMSCAD runs, and Prism for LaTeX editing. Hiệp reported using Claude Code for implementation, tests, number checks and review drafting. The team declaration in [#23](https://github.com/DPhuoc-08/CSC14005-Lab03/issues/23) awaits the remaining confirmations.

## References

- Nguyen et al., ViReCAX study, *Neural Computing and Applications*, 38:445, 2026. [Paper](https://doi.org/10.1007/s00521-026-12153-5) · [Reference implementation at 223137a](https://github.com/quocnguyenx43/ViReCAX/tree/223137a6b13872888dac335bd8d2611be48fdeb6)
- Vidros et al., Employment Scam Aegean Dataset (EMSCAD). [Public dataset release](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)
- Sanh et al., DistilBERT. [Multilingual model card](https://huggingface.co/distilbert-base-multilingual-cased)
- Bibliography entries for related work, deployment workflows and modelling. [Related-work BibTeX](dat_sections.md#issue-9-l-p1--bibtex-entries-for-prism-referencesbib) · [Workflow sources](existing_solutions.md) · [Model BibTeX](model_theory.bib)
