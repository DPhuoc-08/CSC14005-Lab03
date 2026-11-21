# §V-A Metrics, Data and Protocol of the Paper (issue #11, L-P3)

Ready to paste into Prism. Numbers come from `reports/facts_manual.yaml` (paper pages given there).

---

## V-A. Metrics, Data and Protocol

**Metrics.** Task 1 of the paper is three-class classification. For class $c\in\{1,\dots,K\}$ ($K=3$) let $TP_c$, $FP_c$, $FN_c$ be the true positives, false positives and false negatives, and $N$ the number of samples. We report
$$\mathrm{Acc}=\frac{1}{N}\sum_{c}TP_c,\quad P_c=\frac{TP_c}{TP_c+FP_c},\quad R_c=\frac{TP_c}{TP_c+FN_c},\quad F1_c=\frac{2P_cR_c}{P_c+R_c},$$
$$\text{Macro-}P=\frac1K\sum_c P_c,\quad \text{Macro-}R=\frac1K\sum_c R_c,\quad \text{Macro F1}=\frac1K\sum_{c}F1_c .$$
Macro F1 is the unweighted mean over classes, so every class counts equally. The paper lists Accuracy, Precision, Recall and F1 (p. 17) without stating the averaging, so we use the standard macro average for multi-class tasks. It suits the label distribution: ViReCAX is only roughly balanced, and a majority-class predictor can still gain Accuracy while missing the smaller SEEDING class. On EMSCAD, our second dataset, the fraud class is rare, and Macro F1 stops the majority class from hiding failures on it.

**Data.** ViReCAX (Vietnamese job postings from job-hunter platforms) has 12,054 postings split 7:1:2 into train, dev and test with 8437, 1205 and 2412 postings (paper Table 7, p. 10). Task 1 labels are CLEAN, WARNING and SEEDING. In train they make up 43.31%, 32.80% and 23.89%; dev and test have nearly the same proportions. Preprocessing (p. 17): emojis and HTML tags are removed, text is lowercased, and letters, digits and special characters are kept because strings such as "20h/1 week" carry meaning. Stopwords are not removed (p. 9), and inputs are padded to at most 512 tokens (256 for PhoBERT).

**Online protocol.** The training set is split 20% / 80% (p. 14). The 20% part trains an offline baseline. The 80% part is replayed as a stream of batches (we use 128 postings per batch, taken from the original code). S1 trains on each batch and deploys the result; S2 deploys it only if dev performance beats the best earlier model; S3 trains on a merged window of $M=4$ batches every fourth step (pp. 14–16). Each setting runs with $E\in\{1,5\}$ epochs (Table 16, p. 20), and the version to report is chosen on dev. Our code follows the same split and strategies, and only the dev set drives selection.

**Hyperparameters and environment.** For classification the paper reports batch size 32, learning rate 0.01, 20 epochs, early stopping after 5 epochs without dev-loss decrease, Adam with cross-entropy, and an NVIDIA RTX A6000 (48GB) under PyTorch (p. 17). Our code uses a learning rate of $10^{-3}$, not the 0.01 the paper reports. Our encoder is frozen and only the head is trained on cached embeddings; embeddings are computed once on GPU and the online stage runs on CPU.

**What the paper does not say.** (i) The streaming batch size, and whether $M=4$ is the value used or only an example. (ii) Whether the encoder is fine-tuned or frozen, which matters for the learning rate. (iii) How the epochs $E$ and the offline baseline relate: §5.1 says 20 epochs with early stopping, but the offline rows of Table 16 show 5 epochs. (iv) Whether "Version" in Table 16 is picked on dev for every strategy, and which dev metric is used. (v) The number of seeds: all results appear to be single runs, with no variance. Our differences are therefore reported with bootstrap intervals, and our numbers are not directly comparable with the paper's.
