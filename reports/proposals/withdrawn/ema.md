> **Withdrawn on 2026-11-28.** The team switched Lab 03 to Option 1 (application); issues #13, #14 and #15 were closed as not planned. The code, configs and dummy runs this proposal cites were removed from `main`; they remain in git history at commit `8f06a95`. Kept as the record of what was registered in `reports/registry.csv`.

# Proposal: serving an exponential moving average (EMA) of the weights

Candidate `ema` (L-X0, #13; method L-X2, #15). Owner: Phước. Registered in `reports/registry.csv` (row `id = ema`) before any run on the real embedding cache.

## 1. Limitation, with evidence
Under S1 the served model is always the newest weights, so the quality of the served model jumps from version to version.
- **Original logs.** DistilBERT-CNN, Task 1, S1, 5 epochs (`system/experiments/results/1/strat0/task1_distil_cnn_20_80_5epoch_s0_evaldev.csv`, column `avg_f1`, 53 versions): dev Macro F1 ranges from 0.257 to 0.512, the mean absolute change between consecutive versions is 0.048, and 8 updates lower dev F1 by more than 0.05. With 1 epoch (`…_1epoch_s0_evaldev.csv`) the mean change is 0.028 and 2 updates lower it by more than 0.05.
- **Our pipeline.** Dummy model, S1, seed 0, column `f1_dev` of `versions.csv`, oscillation = std of the change in `f1_dev` between consecutive versions over v0..v52:
  - ViReCAX: 0.0205 with E = 5 (`runs/virecax-s1-s0-8f49dad6`), 0.0093 with E = 1 (`runs/virecax-s1-s0-f54e22c3`);
  - EMSCAD: 0.0330 with E = 5 (`runs/emscad-s1-s0-9f41f76f`, 4 updates lower `f1_dev` by more than 0.05), 0.0215 with E = 1 (`runs/emscad-s1-s0-1b831457`).
- **Original code.** S1 never reverts a bad update: `system/processor/online_training_1.py:45-48` only calls `models.training`. S2 avoids this by reloading the best version on dev after every update (`online_training_2.py:48-50`, `model_2n.py:531-541`), which needs a labelled dev set at every update.

## 2. Hypothesis and predictions
Serving the EMA θ̄ of the weights instead of the latest weights θ will **increase** the test Macro F1 of the served model after the last batch, compared with S1 at E*, because averaging cancels the noise of single updates. The encoder is frozen, so only the CNN head moves, and its weights stay close from one update to the next.

| Metric | Predicted direction vs. S1 at E* |
|---|---|
| Macro F1 (test, served model after the last batch), primary | up |
| Oscillation across versions | down |
| Mean F1 over time (v0..v52) | up |
| Seconds per update | unchanged (one weighted sum of the head weights per update) |
| ECE | down |

Against the secondary baseline S2 at E* we predict no clear direction for Macro F1: S2 uses dev labels at every update, EMA does not.

## 3. Origin of the method
- B. T. Polyak and A. B. Juditsky, "Acceleration of stochastic approximation by averaging," *SIAM J. Control Optim.*, 30(4), 1992.
- P. Izmailov et al., "Averaging Weights Leads to Wider Optima and Better Generalization," UAI 2018.

We take the exponential form of the average. We change where it is applied: once per stream update (52 times), not per SGD step, and the average is the *served* model while training continues on θ.

## 4. Why this is not a hyperparameter change
The original code has no weight averaging. EMA adds a second set of weights and changes which model is served. No existing parameter (lr, epochs, batch size, M, max length) changes.

## 5. Fair comparison
- **Baselines:** main = S1 at E*; secondary = S2 at E*. EMA and S1 both learn from every batch and use no dev labels, so the main comparison isolates the effect of averaging.
- **Choice of E\*:** for each dataset, E* ∈ {1, 5} is the value with the higher mean **dev** Macro F1 of the served model after the last batch, averaged over S1, S2, S3 and 3 seeds; on a tie, E = 5. The value is computed from the runs of #18/#19 before any EMA run on the real cache. No test data is used.
- **Same conditions:** seeds {0, 1, 2}; streams `streams/<ds>_seed<k>.json`; embedding cache `cache/<ds>_distilbert.npy` (manifests `manifests/cache_<ds>_distilbert.json`); same CNN head and optimizer as S1.
- **Cost:** seconds per update from `versions.csv` (`train_sec`), reported next to S1 and S2.
- **Success rule:** lower bound of the 95% paired-bootstrap CI (B = 10 000, #5) of the Macro F1 difference vs. the main baseline > 0 on **both** datasets.

## 6. Ablation
- α ∈ {0.5, 0.7, 0.9} (default 0.7, effective window of about 3 versions), 3 seeds each on ViReCAX; α* is chosen on **dev**; α* then runs on EMSCAD with 3 seeds.
- Mechanism off: α = 0 serves θ_k, which is exactly S1 (checked by a unit test in `tests/test_ema.py`). α = 1 keeps v0 forever (a sanity bound, not run).

## 7. If the result is negative
If the 95% CI contains 0, or EMA is worse, we still report it in §V-C with the same table. We explain it with the F1-per-version curve (does θ̄ lag behind after a shift in the stream?) and with ECE, and the registry row stays unchanged.

## 8. Budget
- Runs: 3 α × 3 seeds × ViReCAX + 3 seeds × EMSCAD = **12 runs**. S1 and S2 runs (and their ECE) come from L-E2/L-E3.
- Time per run, dummy model, seed 0, sum of column `train_sec` over v0..v52: ViReCAX 10.1 s (E = 1, `runs/virecax-ema-s0-fa09148e`) and 11.2 s (E = 5, `runs/virecax-ema-s0-a87cb0e6`); EMSCAD 9.3 s (E = 1, `runs/emscad-ema-s0-647ea5fc`) and 10.3 s (E = 5, `runs/emscad-ema-s0-108bd2b4`). The whole process, with data loading and dev/test prediction, took about 42 s (ViReCAX) and 96 s (EMSCAD) of CPU time.
- Total: 9 × 42 s + 3 × 96 s ≈ 11 min of CPU, far below the 6 h limit. The CNN head on the real cache is slower than the dummy model; we re-measure `train_sec` on the first S1 run of L-M1b, and if 12 runs would exceed 6 h we run the α ablation with seed 0 only.

## 9. Pseudocode (new lines marked ▶)
```
S1 (baseline)                          EMA
θ ← θ0                                 θ ← θ0 ; ▶ θ̄ ← θ0
for k = 1..52:                         for k = 1..52:
    θ ← train(θ, B_k, E)                   θ ← train(θ, B_k, E)
                                       ▶   θ̄ ← α·θ̄ + (1−α)·θ        (every float tensor of snapshot())
    serve θ ; log dev/test probs           ▶ serve θ̄ ; log dev/test probs of θ̄
                                       ▶   restore(θ) and keep training on θ (optimizer untouched)
```
