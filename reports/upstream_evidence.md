# Evidence from the original ViReCAX repository

The [public code and logs at `223137a`](https://github.com/quocnguyenx43/ViReCAX/tree/223137a6b13872888dac335bd8d2611be48fdeb6) accompany [Nguyen et al. (2026)](https://doi.org/10.1007/s00521-026-12153-5). Run `python scripts/upstream_evidence.py` to check Tables 12, 16 and 17.

## Versions and accuracy denominators

Dev lists the version with the highest logged Macro F1. Test lists every evaluated version. The denominator is the smallest compatible integer in 10–3,000. A single accuracy can also fit a fraction with a smaller denominator.

| Task | Strategy | Epochs | Split | Version | Macro F1 | Minimum N | Source |
|---|---|---|---|---|---|---|---|
| 1 | S1 | 1 | dev | 30 | 0.491640 | 1206 | [task1_distil_cnn_20_80_1epoch_s0_evaldev.csv](https://github.com/quocnguyenx43/ViReCAX/tree/223137a6b13872888dac335bd8d2611be48fdeb6/system/experiments/results/1/strat0/task1_distil_cnn_20_80_1epoch_s0_evaldev.csv) |
| 1 | S1 | 1 | test | 53 | 0.446733 | 2414 | [task1_distil_cnn_20_80_1epoch_s0_evaltest.csv](https://github.com/quocnguyenx43/ViReCAX/tree/223137a6b13872888dac335bd8d2611be48fdeb6/system/experiments/results/1/strat0/task1_distil_cnn_20_80_1epoch_s0_evaltest.csv) |
| 1 | S1 | 5 | dev | 31 | 0.511527 | 1206 | [task1_distil_cnn_20_80_5epoch_s0_evaldev.csv](https://github.com/quocnguyenx43/ViReCAX/tree/223137a6b13872888dac335bd8d2611be48fdeb6/system/experiments/results/1/strat0/task1_distil_cnn_20_80_5epoch_s0_evaldev.csv) |
| 1 | S1 | 5 | test | 53 | 0.465763 | 1207 | [task1_distil_cnn_20_80_5epoch_s0_evaltest.csv](https://github.com/quocnguyenx43/ViReCAX/tree/223137a6b13872888dac335bd8d2611be48fdeb6/system/experiments/results/1/strat0/task1_distil_cnn_20_80_5epoch_s0_evaltest.csv) |
| 1 | S2 | 1 | dev | 33 | 0.494445 | 1206 | [task1_distil_cnn_20_80_1epoch_s1_evaldev.csv](https://github.com/quocnguyenx43/ViReCAX/tree/223137a6b13872888dac335bd8d2611be48fdeb6/system/experiments/results/1/strat1/task1_distil_cnn_20_80_1epoch_s1_evaldev.csv) |
| 1 | S2 | 1 | test | 33 | 0.506716 | 1207 | [task1_distil_cnn_20_80_1epoch_s1_evaltest.csv](https://github.com/quocnguyenx43/ViReCAX/tree/223137a6b13872888dac335bd8d2611be48fdeb6/system/experiments/results/1/strat1/task1_distil_cnn_20_80_1epoch_s1_evaltest.csv) |
| 1 | S2 | 5 | dev | 41 | 0.492156 | 1206 | [task1_distil_cnn_20_80_5epoch_s1_evaldev.csv](https://github.com/quocnguyenx43/ViReCAX/tree/223137a6b13872888dac335bd8d2611be48fdeb6/system/experiments/results/1/strat1/task1_distil_cnn_20_80_5epoch_s1_evaldev.csv) |
| 1 | S2 | 5 | test | 41 | 0.499796 | 2414 | [task1_distil_cnn_20_80_5epoch_s1_evaltest.csv](https://github.com/quocnguyenx43/ViReCAX/tree/223137a6b13872888dac335bd8d2611be48fdeb6/system/experiments/results/1/strat1/task1_distil_cnn_20_80_5epoch_s1_evaltest.csv) |
| 2 | S1 | 1 | dev | 25 | 0.325090 | 88 | [task2_distil_cnn_20_80_1epoch_s0_evaldev_n.csv](https://github.com/quocnguyenx43/ViReCAX/tree/223137a6b13872888dac335bd8d2611be48fdeb6/system/experiments/results/1/strat0/task2_distil_cnn_20_80_1epoch_s0_evaldev_n.csv) |
| 2 | S1 | 1 | test | 53 | 0.279167 | 56 | [task2_distil_cnn_20_80_1epoch_s0_evaltest_n.csv](https://github.com/quocnguyenx43/ViReCAX/tree/223137a6b13872888dac335bd8d2611be48fdeb6/system/experiments/results/1/strat0/task2_distil_cnn_20_80_1epoch_s0_evaltest_n.csv) |
| 2 | S1 | 5 | dev | 36 | 0.363313 | 88 | [task2_distil_cnn_20_80_5epoch_s0_evaldev_n.csv](https://github.com/quocnguyenx43/ViReCAX/tree/223137a6b13872888dac335bd8d2611be48fdeb6/system/experiments/results/1/strat0/task2_distil_cnn_20_80_5epoch_s0_evaldev_n.csv) |
| 2 | S1 | 5 | test | 53 | 0.284061 | 28 | [task2_distil_cnn_20_80_5epoch_s0_evaltest_n.csv](https://github.com/quocnguyenx43/ViReCAX/tree/223137a6b13872888dac335bd8d2611be48fdeb6/system/experiments/results/1/strat0/task2_distil_cnn_20_80_5epoch_s0_evaltest_n.csv) |
| 2 | S2 | 1 | dev | 16 | 0.328631 | 88 | [task2_distil_cnn_20_80_1epoch_s1_evaldev_n.csv](https://github.com/quocnguyenx43/ViReCAX/tree/223137a6b13872888dac335bd8d2611be48fdeb6/system/experiments/results/1/strat1/task2_distil_cnn_20_80_1epoch_s1_evaldev_n.csv) |
| 2 | S2 | 1 | test | 16 | 0.285435 | 10 | [task2_distil_cnn_20_80_1epoch_s1_evaltest_n.csv](https://github.com/quocnguyenx43/ViReCAX/tree/223137a6b13872888dac335bd8d2611be48fdeb6/system/experiments/results/1/strat1/task2_distil_cnn_20_80_1epoch_s1_evaltest_n.csv) |
| 2 | S2 | 5 | dev | 25 | 0.344933 | 88 | [task2_distil_cnn_20_80_5epoch_s1_evaldev_n.csv](https://github.com/quocnguyenx43/ViReCAX/tree/223137a6b13872888dac335bd8d2611be48fdeb6/system/experiments/results/1/strat1/task2_distil_cnn_20_80_5epoch_s1_evaldev_n.csv) |
| 2 | S2 | 5 | test | 25 | 0.265152 | 56 | [task2_distil_cnn_20_80_5epoch_s1_evaltest_n.csv](https://github.com/quocnguyenx43/ViReCAX/tree/223137a6b13872888dac335bd8d2611be48fdeb6/system/experiments/results/1/strat1/task2_distil_cnn_20_80_5epoch_s1_evaltest_n.csv) |
| 2 | S3 | 1 | dev | 35 | 0.332431 | 88 | [task2_distil_cnn_20_80_1epoch_s2_evaldev.csv](https://github.com/quocnguyenx43/ViReCAX/tree/223137a6b13872888dac335bd8d2611be48fdeb6/system/experiments/results/1/strat2/task2_distil_cnn_20_80_1epoch_s2_evaldev.csv) |
| 2 | S3 | 1 | test | 35 | 0.375711 | 56 | [task2_distil_cnn_20_80_1epoch_s2_evaltest.csv](https://github.com/quocnguyenx43/ViReCAX/tree/223137a6b13872888dac335bd8d2611be48fdeb6/system/experiments/results/1/strat2/task2_distil_cnn_20_80_1epoch_s2_evaltest.csv) |
| 2 | S3 | 5 | dev | 52 | 0.363281 | 88 | [task2_distil_cnn_20_80_5epoch_s2_evaldev.csv](https://github.com/quocnguyenx43/ViReCAX/tree/223137a6b13872888dac335bd8d2611be48fdeb6/system/experiments/results/1/strat2/task2_distil_cnn_20_80_5epoch_s2_evaldev.csv) |
| 2 | S3 | 5 | test | 52 | 0.306791 | 10 | [task2_distil_cnn_20_80_5epoch_s2_evaltest.csv](https://github.com/quocnguyenx43/ViReCAX/tree/223137a6b13872888dac335bd8d2611be48fdeb6/system/experiments/results/1/strat2/task2_distil_cnn_20_80_5epoch_s2_evaltest.csv) |

Pooled minimum denominators by task and split:

| Task | Dev | Test |
|---|---|---|
| 1 | 1206 | 2414 |
| 2 | 88 | 56 |

The paper reports 1,205 dev and 2,412 test postings for Task 1. The pooled log denominators are 1,206 and 2,414.

## DistilBERT-CNN comparison with Tables 16 and 17

F1 is shown as a percentage. Table 17 repeats the Table 16 Task 1 rows for this model. The Table 17 comparisons below use Task 2 logs.

| Paper table | Strategy | Epochs | Paper version | Paper F1 | Log version | Log F1 |
|---|---|---|---|---|---|---|
| 16 | S1 | 1 | 53 | 44.67 | 53 | 44.67 |
| 16 | S1 | 5 | 53 | 46.57 | 53 | 46.58 |
| 16 | S2 | 1 | 33 | 50.67 | 33 | 50.67 |
| 16 | S2 | 5 | 41 | 49.97 | 41 | 49.98 |
| 16 | S3 | 1 | 32 | 52.62 | no log in repository | – |
| 16 | S3 | 5 | 50 | 50.11 | no log in repository | – |
| 17 | S1 | 1 | 53 | 44.67 | 53 | 27.92 |
| 17 | S1 | 5 | 53 | 46.57 | 53 | 28.41 |
| 17 | S2 | 1 | 33 | 50.67 | 16 | 28.54 |
| 17 | S2 | 5 | 41 | 49.97 | 25 | 26.52 |
| 17 | S3 | 1 | 32 | 52.62 | 35 | 37.57 |
| 17 | S3 | 5 | 50 | 50.11 | 52 | 30.68 |

## Reading the evidence

This section interprets the computed tables using the pinned source code and the paper. The observations are written out here so they can be checked against those sources.

- D10. In Task 1, S2 evaluates the dev-best v33 and v41. S1 evaluates v53 at both epoch counts. All four logged F1 percentages match Table 16 when truncated to two decimal places. Rounding S1 E=5 and S2 E=5 gives 46.58 and 49.98.
- D11. The initial baseline serializes fields by position in `baseline/utils.py:6–28`. The stream renames, reorders and serializes fields in `system/experiments/utils.py:31–87` and `system/experiments/train_to_mongo.py:18–34`. Both Task 1 dev logs use the same version-1 record (same ID and the same accuracy, precision and recall to log precision). Its initial-model Macro F1 is 0.364 in `system/models/v1_dev/task_1_cnn_distil.json`. The E=1 log lists 0.245, which equals the Task 2 version-1 Macro F1 in `system/models/v1_dev/task_2_cnn_distil.json`. `system/README.md:84` instructs users to create the initial version-1 record. The logs do not measure the effect of the template change.
- D12. With no stored offset, S3 uses the ID of the first training record and queries `_id > offset` (`system/processor/online_training_3.py:33–38,57`), so a fresh stream skips that record. S1 and S2 fall back to `'0'` and an empty filter (`online_training_1.py:30–35,52`).
- D13. The ACSA loop overwrites predictions and labels at each batch and averages accuracy over four aspects (`system/processor/model_2n.py:665–710`). The loader shuffles postings (`model_2n.py:378–396`). With batches of 32, only the last 22 dev or 14 test postings contribute to the logged metric, consistent with denominators 88 and 56. The randomly drawn subset can vary between evaluations, so the logs do not support a comparison on a fixed set of Task 2 postings.
- D14. In `baseline/models.py:75–82,103–113`, the LSTM receives a two-dimensional embedding tensor. Run `python scripts/upstream_evidence.py --lstm-check` with PyTorch installed to check batch coupling.
- D15. Table 16 reports both E=1 and E=5. The paper emphasizes the Task 1 result of 52.62 at E=1 on p. 19. The logged S2 test versions agree with the dev-best versions.
- D16. The Task 1 offline rows in Tables 12 and 16 share accuracy, precision and recall (56.14, 58.98, 53.90). Their Macro F1 values are 56.32 and 53.64, respectively.
- D17. ViSoBERT uses `pooler_output` (`baseline/models.py:107–108`, `system/processor/model_2n.py:133–134`). The checkpoint lacks `pooler.dense.weight` and `pooler.dense.bias`, so the pooler starts with random weights. The baseline freezes the encoder (`baseline/models.py:67–71`), leaving those weights fixed. The lab sets the pooler seed to 0 and records SHA-256 `b412fd336e11a8465ee9fa3064d04c9fa3aad484213a7de0f492fe08490e2508` in `manifests/cache_virecax_visobert.json`. The embeddings are reproducible within float32 error across CPU architectures.

D14 check (PyTorch 2.15.0+cpu, CPU, seed 0): changing post 0 changes post 1 with shape `(B, 768)`: **True**. With shape `(B, 1, 768)`: **False**.
