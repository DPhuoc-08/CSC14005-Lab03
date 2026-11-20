# Report Sections Draft — Đạt (`entidy06`)

Ready to paste into Prism (IEEE template). Word counts are checked against issue #9 and issue #23 limits. All numbers come from `reports/facts_manual.yaml` (paper / SCImago / `manifests/emscad.json`) or `reports/facts.yaml` (once experiment runs complete).

---

## Issue #9 (`L-P1`) — §I-B Target Paper (171 words; limit ≤ 250)

We select *Abnormal job postings detection with explanation on Vietnamese job hunter platforms* by Vuong-Quoc Huynh Nguyen, Bao-Khanh Phuoc Truong, Anh Hoang Tran, Duong Tien Pham, Son T. Luu, and Trong-Hop Do, published in *Neural Computing and Applications* (Springer, Vol. 38, Article 445, 2026; DOI: `10.1007/s00521-026-12153-5`). According to the SCImago Journal & Country Rank (SJR 2025 edition, checked 2026-11-20 at `https://www.scimagojr.com/journalsearch.php?q=09410643`), *Neural Computing and Applications* is ranked **Q1** in both Artificial Intelligence (#96 of 434) and Software (#65 of 392), with an SJR score of 1.067 and an H-index of 166.

We chose this paper for three reasons. First, it introduces ViReCAX, a new Vietnamese abnormal job-posting corpus (12,054 postings) combining three-class fraud/seeding detection, aspect-level verification, and natural-language explanations. Second, it explicitly evaluates three batch online-learning strategies (S1–S3) alongside public reference code (`quocnguyenx43/ViReCAX`), enabling controlled CPU/GPU reproduction under frozen encoder embeddings. Third, the authors' online results show pronounced version-to-version F1 oscillation and single-seed evaluation, leaving clear room for continual-learning improvements (experience replay and EMA weight averaging) and cross-dataset validation on EMSCAD.

---

## Issue #9 (`L-P1`) — §II Related Work (406 words; limit ≤ 600)

Research related to our study falls into three main lines, alongside the baseline architectures benchmarked in the target paper.

**Online Recruitment Fraud (ORF) Datasets and Classifiers.** Vidros et al. (2016, 2017) formalized ORF detection and released EMSCAD (17,880 English postings, 4.84% fraudulent), which remains the primary public benchmark. Subsequent studies introduced localized corpora, including datasets from Bangladesh (Tabassum et al., 2021), Australia (GUMTREE; Mahbub et al., 2022), and Ghana (Dake, 2023). Most prior classifiers focus on EMSCAD using ensemble learning (Alghamdi & Alharby, 2019), Bi-LSTM (Anita et al., 2021, 98% accuracy), feature engineering (Mehboob & Malik, 2021), and hyperparameter-tuned SVM with Gradient Boosting (Rofik et al., 2024, 98.88% accuracy). In Vietnamese NLP, related domain corpora address multi-label job-title classification (Tran et al., 2021), hate-speech spans (ViHOS; Hoang et al., 2023), e-commerce complaints (UIT-ViOCD; Nguyen et al., 2021), lexical normalization (ViLexNorm; Nguyen et al., 2024), and spam reviews (ViSpamReviews; Van Dinh et al., 2022; Van Dinh & Luu, 2024), yet none target Vietnamese ORF with explanations.

**Aspect-Level Verification and Explainable NLP.** Aspect-Based Sentiment Analysis (ABSA/ACSA; SemEval-2016 Task 5, Pontiki et al., 2016) and Vietnamese ABSA (UIT-ViSD4SA; Thanh et al., 2021) evaluate sentiment per predefined category. For model interpretability, post-hoc attribution methods such as LIME (Ribeiro et al., 2016) and SHAP (Lundberg & Lee, 2017) estimate local feature importance, whereas rationale-based supervision (Zaidan et al., 2007) embeds human-understandable evidence directly into training annotations.

**Online and Continual Learning.** Under streaming data and concept drift (Gama et al., 2014), incremental learning updates models sequentially without full retraining (Vakili & Karimi, 2021), trading off plasticity against catastrophic forgetting. To stabilize continual updates, experience replay retains a small buffer of past samples for rehearsal (Chaudhry et al., 2019; Rolnick et al., 2019), while Polyak/stochastic weight averaging smooths parameter trajectories across checkpoints (Izmailov et al., 2018).

**Paper Comparison Models.** For Task 1 and Task 2 classification (Table 12 of Nguyen et al., 2026), the paper benchmarks six pretrained transformers: monolingual Vietnamese encoders PhoBERT (Nguyen & Nguyen, 2020), ViSoBERT (Nguyen et al., 2023), and CafeBERT (Do et al., 2024), alongside multilingual encoders mBERT (Devlin et al., 2019), XLM-R (Conneau et al., 2020), and DistilBERT (Sanh et al., 2019); PhoBERT, CafeBERT, mBERT, and XLM-R are evaluated only in their base form (fully connected head), whereas ViSoBERT and DistilBERT are additionally evaluated with LSTM and CNN classifier heads. For Task 3 explanation generation, it evaluates ViT5 (Phan et al., 2022) and BARTpho (Tran et al., 2021).

---

## Issue #9 (`L-P1`) — §III-A Paper's Method (270 words; limit ≤ 400)

Nguyen et al. (2026) formulate abnormal Vietnamese job-posting detection as a three-task pipeline over structured attributes serialized into `[CLS] <caption_1>: <value_1> [SEP] ...` sequences. **Task 1** classifies each posting into `CLEAN`, `WARNING`, or `SEEDING`; **Task 2** assigns a verification level (`POSITIVE`, `NEGATIVE`, `NEUTRAL`, or `NOT-MENTIONED`) to four attribute groups (`TITLE`, `DESC`, `COMPANY`, `OTHER`); and **Task 3** generates a template-grounded Vietnamese explanation conditioned on the input posting and predicted Task 1/Task 2 labels. For classification baselines, the authors fine-tune BERTology encoders topped with fully connected, LSTM, or CNN heads (using one shared encoder across the four heads of Task 2) trained with Adam and cross-entropy loss; for explanation generation, they fine-tune ViT5 and BARTpho sequence-to-sequence models.

To simulate production deployment, the authors split the training set into 20% offline initialization and 80% streaming batches (128 postings per batch) and compare three incremental update strategies: **S1** updates on each incoming batch and immediately deploys the new weights; **S2** evaluates each updated model on the development set and promotes it only if dev performance improves over the best checkpoint; and **S3** updates on individual incoming batches except at every $M$-th batch (for a predefined factor $M$, illustrated as $M=4$ in the paper and set in upstream `system/config.yaml:46`), where it trains on the merged window of all $M$ batches in place of updating on the $M$-th batch alone.

**Difference from prior work.** Unlike earlier ORF studies (e.g., on EMSCAD) that rely on static offline binary classification without structured rationales, and unlike post-hoc feature attribution (LIME/SHAP), ViReCAX integrates ACSA-style multi-aspect verification with explicit natural-language explanations and evaluates batch online-learning adaptation (S1–S3) under continuous data arrival.

---

## Issue #9 (`L-P1`) — BibTeX Entries (for Prism `references.bib`)

```bibtex
@article{nguyen2026virecax,
  author  = {Nguyen, Vuong-Quoc Huynh and Truong, Bao-Khanh Phuoc and Tran, Anh Hoang and Pham, Duong Tien and Luu, Son T. and Do, Trong-Hop},
  title   = {Abnormal job postings detection with explanation on Vietnamese job hunter platforms},
  journal = {Neural Computing and Applications},
  year    = {2026},
  volume  = {38},
  pages   = {445},
  doi     = {10.1007/s00521-026-12153-5}
}

@article{vidros2017emscad,
  author  = {Vidros, Sokratis and Kolias, Constantinos and Kambourakis, Georgios and Akoglu, Leman},
  title   = {Automatic detection of online recruitment frauds: characteristics, methods, and a public dataset},
  journal = {Future Internet},
  year    = {2017},
  volume  = {9},
  number  = {1},
  pages   = {6},
  doi     = {10.3390/fi9010006}
}

@article{vidros2016orf,
  author  = {Vidros, Sokratis and Kolias, Constantinos and Kambourakis, Georgios},
  title   = {Online recruitment services: another playground for fraudsters},
  journal = {Computer Fraud \& Security},
  year    = {2016},
  volume  = {2016},
  number  = {3},
  pages   = {8--13},
  doi     = {10.1016/S1361-3723(16)30025-2}
}

@inproceedings{tabassum2021bangladesh,
  author    = {Tabassum, Humaira and Ghosh, Goutam and Atika, Atia and Chakrabarty, Amitabha},
  title     = {Detecting online recruitment fraud using machine learning},
  booktitle = {2021 9th International Conference on Information and Communication Technology (ICoICT)},
  pages     = {472--477},
  year      = {2021},
  publisher = {IEEE}
}

@article{mahbub2022gumtree,
  author  = {Mahbub, Syeda and Pardede, Eric and Kayes, A. S. M.},
  title   = {Online recruitment fraud detection: a study on contextual features in Australian job industries},
  journal = {IEEE Access},
  volume  = {10},
  pages   = {82776--82787},
  year    = {2022},
  doi     = {10.1109/ACCESS.2022.3197225}
}

@article{dake2023ghana,
  author  = {Dake, Delali Kwasi},
  title   = {Online recruitment fraud detection: a machine learning-based model for Ghanaian job websites},
  journal = {International Journal of Computer Applications},
  volume  = {184},
  number  = {51},
  pages   = {20--28},
  year    = {2023}
}

@article{alghamdi2019orf,
  author  = {Alghamdi, Bandar and Alharby, Fahad},
  title   = {An intelligent model for online recruitment fraud detection},
  journal = {Journal of Information Security},
  volume  = {10},
  number  = {3},
  pages   = {155--176},
  year    = {2019}
}

@article{anita2021fakejob,
  author  = {Anita, C. and Nagarajan, P. and Sairam, G. A. and Ganesh, P. and Deepakkumar, G.},
  title   = {Fake job detection and analysis using machine learning and deep learning algorithms},
  journal = {Revista Geintec-Gestao Inovacao e Tecnologias},
  volume  = {11},
  number  = {2},
  pages   = {642--650},
  year    = {2021}
}

@article{mehboob2021smart,
  author  = {Mehboob, Amina and Malik, M. S. I.},
  title   = {Smart fraud detection framework for job recruitments},
  journal = {Arabian Journal for Science and Engineering},
  volume  = {46},
  number  = {4},
  pages   = {3067--3078},
  year    = {2021},
  doi     = {10.1007/s13369-020-04998-2}
}

@article{rofik2024svm,
  author  = {Rofik, R. and Hakim, R. A. and Unjung, J. and Prasetiyo, B. and Muslim, M. A.},
  title   = {Optimization of SVM and gradient boosting models using GridSearchCV in detecting fake job postings},
  journal = {MATRIK: Jurnal Manajemen, Teknik Informatika dan Rekayasa Komputer},
  volume  = {23},
  number  = {2},
  pages   = {419--430},
  year    = {2024},
  doi     = {10.30812/matrik.v23i2.3566}
}

@inproceedings{pontiki2016semeval,
  author    = {Pontiki, Maria and Galanis, Dimitris and Papageorgiou, Haris and Androutsopoulos, Ion and Manandhar, Suresh and AL-Smadi, Mohammad and Al-Ayyoub, Mahmoud and Zhao, Yanyan and Qin, Bing and De Clercq, Orph{\'e}e and others},
  title     = {SemEval-2016 task 5: Aspect based sentiment analysis},
  booktitle = {Proceedings of the 10th International Workshop on Semantic Evaluation (SemEval-2016)},
  pages     = {19--30},
  year      = {2016},
  publisher = {Association for Computational Linguistics}
}

@inproceedings{thanh2021visd4sa,
  author    = {Thanh, Kim Nguyen Thi and Khai, Sieu Huynh and Huynh, Phuc Phan and Luc, Luan Pham and Nguyen, Duc-Vu and Van, Kiet Nguyen},
  title     = {Span detection for aspect-based sentiment analysis in Vietnamese},
  booktitle = {Proceedings of the 35th Pacific Asia Conference on Language, Information and Computation (PACLIC)},
  pages     = {318--328},
  year      = {2021},
  publisher = {Association for Computational Linguistics}
}

@inproceedings{ribeiro2016lime,
  author    = {Ribeiro, Marco Tulio and Singh, Sameer and Guestrin, Carlos},
  title     = {"Why should I trust you?" Explaining the predictions of any classifier},
  booktitle = {Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining},
  pages     = {1135--1144},
  year      = {2016}
}

@inproceedings{lundberg2017shap,
  author    = {Lundberg, Scott M. and Lee, Su-In},
  title     = {A unified approach to interpreting model predictions},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {30},
  year      = {2017}
}

@inproceedings{zaidan2007rationales,
  author    = {Zaidan, Omar and Eisner, Jason and Piatko, Christine},
  title     = {Using "annotator rationales" to improve machine learning for text categorization},
  booktitle = {Human Language Technologies 2007: The Conference of the North American Chapter of the Association for Computational Linguistics},
  pages     = {260--267},
  year      = {2007}
}

@inproceedings{hoang2023vihos,
  author    = {Hoang, Phu Gia and Luu, Canh Duc and Tran, Khanh Quoc and Nguyen, Kiet Van and Nguyen, Ngan Luu-Thuy},
  title     = {ViHOS: Hate speech spans detection for Vietnamese},
  booktitle = {Proceedings of the 17th Conference of the European Chapter of the Association for Computational Linguistics (EACL)},
  pages     = {652--669},
  year      = {2023},
  doi       = {10.18653/v1/2023.eacl-main.47}
}

@inproceedings{nguyen2021viocd,
  author    = {Nguyen, Nhung Thi-Hong and Ha, Phuong Phan-Dieu and Nguyen, Luan Thanh and Nguyen, Kiet Van and Nguyen, Ngan Luu-Thuy},
  title     = {Vietnamese complaint detection on e-commerce websites},
  booktitle = {New Trends in Intelligent Software Methodologies, Tools and Techniques},
  pages     = {618--629},
  year      = {2021},
  publisher = {IOS Press}
}

@inproceedings{nguyen2024vilexnorm,
  author    = {Nguyen, Thanh-Nhi and Le, Thanh-Phong and Nguyen, Kiet},
  title     = {ViLexNorm: A lexical normalization corpus for Vietnamese social media text},
  booktitle = {Proceedings of the 18th Conference of the European Chapter of the Association for Computational Linguistics (EACL)},
  pages     = {1421--1437},
  year      = {2024}
}

@inproceedings{vandinh2022vispam,
  author    = {Van Dinh, Co and Luu, Son T. and Nguyen, Anh Gia-Tuan},
  title     = {Detecting spam reviews on Vietnamese e-commerce websites},
  booktitle = {Asian Conference on Intelligent Information and Database Systems (ACIIDS)},
  pages     = {595--607},
  year      = {2022},
  publisher = {Springer}
}

@article{vandinh2024vispamv2,
  author  = {Van Dinh, Co and Luu, Son T.},
  title   = {Metadata integration for spam reviews detection on Vietnamese e-commerce websites},
  journal = {International Journal of Asian Language Processing},
  year    = {2024},
  doi     = {10.1142/s2717554524500024}
}

@inproceedings{tran2021jobtitle,
  author    = {Tran, H. T. and Vo, H. H. P. and Luu, S. T.},
  title     = {Predicting job titles from job descriptions with multi-label text classification},
  booktitle = {2021 8th NAFOSTED Conference on Information and Computer Science (NICS)},
  pages     = {513--518},
  year      = {2021},
  publisher = {IEEE}
}

@article{gama2014drift,
  author  = {Gama, Jo{\~a}o and {\v{Z}}liobait{\.e}, Indr{\.e} and Bifet, Albert and Pechenizkiy, Mykola and Bouchachia, Abdelhamid},
  title   = {A survey on concept drift adaptation},
  journal = {ACM Computing Surveys},
  volume  = {46},
  number  = {4},
  pages   = {1--37},
  year    = {2014},
  doi     = {10.1145/2523813}
}

@article{vakili2021incremental,
  author  = {Vakili, Mahdi and Karimi, Hamid},
  title   = {Incremental learning techniques for online human activity recognition},
  journal = {arXiv preprint arXiv:2109.09435},
  year    = {2021}
}

@inproceedings{chaudhry2019tiny,
  author    = {Chaudhry, Arslan and Rohrbach, Marcus and Elhoseiny, Mohamed and Ajanthan, Thalaiyasingam and Dokania, Puneet K. and Torr, Philip H. S. and Ranzato, Marc'Aurelio},
  title     = {On tiny episodic memories in continual learning},
  booktitle = {ICML Workshop on Multi-Task and Lifelong Reinforcement Learning},
  year      = {2019}
}

@inproceedings{rolnick2019er,
  author    = {Rolnick, David and Ahuja, Arun and Schwarz, Jonathan and Lillicrap, Timothy and Wayne, Gregory},
  title     = {Experience replay for continual learning},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {32},
  year      = {2019}
}

@inproceedings{izmailov2018swa,
  author    = {Izmailov, Pavel and Podoprikhin, Dmitrii and Garipov, Timur and Vetrov, Dmitry and Wilson, Andrew Gordon},
  title     = {Averaging weights leads to wider optima and better generalization},
  booktitle = {Conference on Uncertainty in Artificial Intelligence (UAI)},
  year      = {2018}
}

@inproceedings{nguyen2020phobert,
  author    = {Nguyen, Dat Quoc and Tuan Nguyen, Anh},
  title     = {PhoBERT: Pre-trained language models for Vietnamese},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2020},
  pages     = {1037--1042},
  year      = {2020},
  doi       = {10.18653/v1/2020.findings-emnlp.92}
}

@inproceedings{nguyen2023visobert,
  author    = {Nguyen, Nam and Phan, Thang and Nguyen, Duc-Vu and Nguyen, Kiet},
  title     = {ViSoBERT: A pre-trained language model for Vietnamese social media text processing},
  booktitle = {Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  pages     = {5191--5207},
  year      = {2023},
  doi       = {10.18653/v1/2023.emnlp-main.315}
}

@inproceedings{do2024vlue,
  author    = {Do, Phong and Tran, Son and Hoang, Phu and Nguyen, Kiet and Nguyen, Ngan},
  title     = {VLUE: A new benchmark and multi-task knowledge transfer learning for Vietnamese natural language understanding},
  booktitle = {Findings of the Association for Computational Linguistics: NAACL 2024},
  pages     = {211--222},
  year      = {2024},
  doi       = {10.18653/v1/2024.findings-naacl.15}
}

@inproceedings{conneau2020xlmr,
  author    = {Conneau, Alexis and Khandelwal, Kartikay and Goyal, Naman and Chaudhary, Vishrav and Wenzek, Guillaume and Guzm{\'a}n, Francisco and Grave, Edouard and Ott, Myle and Zettlemoyer, Luke and Stoyanov, Veselin},
  title     = {Unsupervised cross-lingual representation learning at scale},
  booktitle = {Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL)},
  pages     = {8440--8451},
  year      = {2020},
  doi       = {10.18653/v1/2020.acl-main.747}
}

@inproceedings{devlin2019bert,
  author    = {Devlin, Jacob and Chang, Ming-Wei and Lee, Kenton and Toutanova, Kristina},
  title     = {BERT: Pre-training of deep bidirectional transformers for language understanding},
  booktitle = {Proceedings of NAACL-HLT 2019},
  pages     = {4171--4186},
  year      = {2019},
  doi       = {10.18653/v1/N19-1423}
}

@article{sanh2019distilbert,
  author  = {Sanh, Victor and Debut, Lysandre and Chaumond, Julien and Wolf, Thomas},
  title   = {DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter},
  journal = {arXiv preprint arXiv:1910.01108},
  year    = {2019}
}

@inproceedings{phan2022vit5,
  author    = {Phan, Long and Tran, Hieu and Nguyen, Hieu and Trinh, Trieu H.},
  title     = {ViT5: Pretrained text-to-text transformer for Vietnamese language generation},
  booktitle = {Proceedings of NAACL 2022: Student Research Workshop},
  pages     = {136--142},
  year      = {2022},
  doi       = {10.18653/v1/2022.naacl-srw.18}
}

@article{tran2021bartpho,
  author  = {Tran, Nguyen Luong and Le, Duong Minh and Nguyen, Dat Quoc},
  title   = {BARTpho: Pre-trained sequence-to-sequence models for Vietnamese},
  journal = {arXiv preprint arXiv:2109.09701},
  year    = {2021}
}
```

---

## Issue #23 (`L-R2`) — §IV-C New Dataset: EMSCAD (177 words; limit ≤ 300)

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

---

## Issue #23 (`L-R2`) — §V-B EMSCAD Results Template (97 prose words, 142 non-table words; limit ≤ 300; awaiting #19 runs)

> **Status:** Draft template pending #19 (`configs/emscad/*.yaml`, 27 runs on CPU/Kaggle, and GL3 `--unlock-test --dataset emscad`). Use `(dev)` in caption for the 06/12 draft and replace with unlocked `test` numbers from `reports/facts.yaml` at GL3/09/12.

Table X reports Macro F1, `FAKE`-class F1, and PR-AUC (mean ± std across seeds `{0, 1, 2}`) on EMSCAD for offline training and online strategies S1–S3 with $E \in \{1, 5\}$, together with replay and EMA improvements.

| Method | Macro F1 (%) | FAKE F1 (%) | PR-AUC (%) |
|---|---:|---:|---:|
| Offline (100% train) | *TODO (#19)* | *TODO (#19)* | *TODO (#19)* |
| S1 ($E=1$) | *TODO (#19)* | *TODO (#19)* | *TODO (#19)* |
| S1 ($E=5$) | *TODO (#19)* | *TODO (#19)* | *TODO (#19)* |
| S2 ($E=1$) | *TODO (#19)* | *TODO (#19)* | *TODO (#19)* |
| S2 ($E=5$) | *TODO (#19)* | *TODO (#19)* | *TODO (#19)* |
| S3 ($E=1$) | *TODO (#19)* | *TODO (#19)* | *TODO (#19)* |
| S3 ($E=5$) | *TODO (#19)* | *TODO (#19)* | *TODO (#19)* |
| Replay (main improvement) | *TODO (#14 / #19)* | *TODO (#14 / #19)* | *TODO (#14 / #19)* |
| EMA (main improvement) | *TODO (#15 / #19)* | *TODO (#15 / #19)* | *TODO (#15 / #19)* |

*(Required G-10 / #19 comparability disclaimer — keep verbatim in §V-B):*
EMSCAD results cannot be compared numerically against ViReCAX because the two benchmarks differ fundamentally in language (English vs. Vietnamese), label cardinality (binary `REAL`/`FAKE` vs. three-class `CLEAN`/`WARNING`/`SEEDING`), and class balance (4.87% positive `FAKE` postings vs. a substantially more balanced three-class distribution in ViReCAX). Consequently, cross-dataset evaluation assesses whether strategy rankings and improvement trends transfer qualitatively rather than comparing raw F1 magnitudes.
