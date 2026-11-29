> **Withdrawn on 2026-11-28.** The team switched Lab 03 to Option 1 (application); issues #13, #14 and #15 were closed as not planned. The code, configs and dummy runs this proposal cites were removed from `main`; they remain in git history at commit `8f06a95`. Kept as the record of what was registered in `reports/registry.csv`.

# Proposal: an episodic replay buffer in the S2 update

Candidate `replay` (L-X0, #13; method L-X1, #14, code in PR #50). Owner of the proposal: Phước; method and runs: Phúc. Registered in `reports/registry.csv` (row `id = replay`) before any run on the real embedding cache.

## 1. Limitation, with evidence
S2 trains each candidate on the newest batch only (128 posts), then keeps it only if dev Macro F1 beats the best so far. A candidate fitted to one small batch forgets earlier data, so most updates are rejected and the served model learns from few batches of the stream.
- **Original logs.** DistilBERT-CNN, Task 1, S2 (`system/experiments/results/1/strat1/task1_distil_cnn_20_80_5epoch_s1_evaldev.csv`, column `avg_f1`, versions 1–53): after version 1, dev F1 beats the previous best only 8 times in 52 updates, and the other candidates are on average 0.058 below the best (at most 0.191). With 1 epoch (`…_1epoch_s1_evaldev.csv`): 6 of 52, on average 0.070 below.
- **Our pipeline.** Dummy model, S2, E = 5, seed 0 (`versions.csv`, columns `accepted` and `f1_dev`):
  - ViReCAX (`runs/virecax-s2-s0-deec2eb6`): 2 of 52 updates accepted, the last at v20; rejected candidates are on average 0.021 below the best dev F1;
  - EMSCAD (`runs/emscad-s2-s0-3b512c75`): 0 of 52 accepted, so the served model stays v0 for the whole stream; rejected candidates are on average 0.068 below.
- **Original code.** The update trains on the new batch only (`system/processor/online_training_2.py:45-48`; `model_2n.py:400-402` builds the dataloader from that batch), then reloads the best version on dev (`online_training_2.py:50`, `model_2n.py:531-541`). Old posts are never seen again.

## 2. Hypothesis and predictions
Adding r old posts, drawn from a reservoir buffer, to each S2 update will **increase** the test Macro F1 of the served model after the last batch, compared with S2 at E*, because candidates forget less, so more updates pass the dev check and the served model learns from more of the stream.

| Metric | Predicted direction vs. S2 at E* |
|---|---|
| Macro F1 (test, served model after the last batch), primary | up |
| Oscillation across versions (served model) | up, slightly: more accepted updates change the served model more often |
| Mean F1 over time (v0..v52) | up |
| Seconds per update | up (each update trains on 128 + r posts instead of 128) |

## 3. Origin of the method
- A. Chaudhry et al., "On Tiny Episodic Memories in Continual Learning," arXiv:1902.10486, 2019 (mixing a small memory 1 : 1 with new data).
- D. Rolnick et al., "Experience Replay for Continual Learning," NeurIPS 2019.
- J. S. Vitter, "Random Sampling with a Reservoir," *ACM TOMS*, 11(1), 1985 (Algorithm R).

We take experience replay with reservoir sampling and a 1 : 1 mix. We change the setting: the memory feeds the accept/reject update of S2, the memory is never rolled back when S2 rejects a candidate, and only the classifier head is trained on frozen embeddings.

## 4. Why this is not a hyperparameter change
The original code has no memory of past posts. Replay adds a buffer and changes which posts each update trains on. No existing parameter (lr, epochs, batch size, M, max length) changes.

## 5. Fair comparison
- **Baseline:** S2 at E*. Replay is S2 plus the buffer, so the comparison isolates the effect of replay.
- **Choice of E\*:** for each dataset, E* ∈ {1, 5} is the value with the higher mean **dev** Macro F1 of the served model after the last batch, averaged over S1, S2, S3 and 3 seeds; on a tie, E = 5. Computed from the runs of #18/#19 before any replay run on the real cache. No test data is used.
- **Same conditions:** seeds {0, 1, 2}; streams `streams/<ds>_seed<k>.json`; embedding cache `cache/<ds>_distilbert.npy` (manifests `manifests/cache_<ds>_distilbert.json`); same CNN head and optimizer as S2. The buffer uses its own RNG (`seed + 1000`), so the minibatch order of the model RNG matches S2.
- **Cost:** seconds per update from `versions.csv` (`train_sec`), reported next to S2. Replay trains on up to twice as many posts per update; we report this gap.
- **Success rule:** lower bound of the 95% paired-bootstrap CI (B = 10 000, #5) of the Macro F1 difference vs. S2 at E* > 0 on **both** datasets.

## 6. Ablation
- Buffer size C ∈ {256, 512, 1024} (default 512 = 4 batches, the merged batch of S3), r = 128, 3 seeds each on ViReCAX; C* is chosen on **dev**; C* then runs on EMSCAD with 3 seeds.
- Mechanism off: C = 0 (or r = 0) is exactly S2 (unit test in `tests/test_replay.py`, PR #50).

## 7. If the result is negative
If the 95% CI contains 0, or replay is worse, we still report it in §V-C with the same table. We explain it with the F1-per-version curve of candidates and of the served model and with the acceptance count per run, and the registry row stays unchanged.

## 8. Budget
- Runs: 3 C × 3 seeds × ViReCAX + 3 seeds × EMSCAD = **12 runs**. S2 runs come from L-E2/L-E3.
- Time per run, measured on the baseline (dummy model, S2, E = 5, seed 0, sum of column `train_sec` over v0..v52): 14.0 s on ViReCAX (`runs/virecax-s2-s0-deec2eb6`) and 12.0 s on EMSCAD (`runs/emscad-s2-s0-3b512c75`); the whole process, with data loading and dev/test prediction, took about 52 s and 112 s of CPU time. Replay doubles the training set per update; we budget twice the whole S2 process: about 104 s and 224 s.
- Total: 9 × 104 s + 3 × 224 s ≈ 27 min of CPU, far below the 6 h limit. The CNN head on the real cache is slower than the dummy model; we re-measure `train_sec` on the first S2 run of L-M1b and on the replay dummy run of #14 (CN 29/11), and if 12 runs would exceed 6 h we run the C ablation with seed 0 only.

## 9. Pseudocode (new lines marked ▶)
```
S2 (baseline)                               Replay
θ ← θ0 ; best ← F1_dev(θ0)                  θ ← θ0 ; best ← F1_dev(θ0) ; ▶ M ← reservoir(init, C)
for k = 1..52:                              for k = 1..52:
                                            ▶   R ← sample(M, r)            (uniform, without replacement)
    θ' ← train(θ, B_k, E)                       θ' ← train(θ, B_k ∪ R, E)   ▶ (B_k ∪ R instead of B_k)
    log dev/test probs of θ'                    log dev/test probs of θ'
    if F1_dev(θ') > best: θ ← θ', best ↑        if F1_dev(θ') > best: θ ← θ', best ↑
    else: restore(θ)                            else: restore(θ)
                                            ▶   M ← reservoir_add(M, B_k)   (also after a rejection)
```
