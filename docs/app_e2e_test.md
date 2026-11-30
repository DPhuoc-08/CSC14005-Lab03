# End-to-end test script and measurement status for the app (issue #69, L-O5)

Owner: Hiệp. Rules: the app never reads test labels; every number below records commit, device and data split.
Registered before any number: rows `C1` and `C2` of `reports/registry.csv` (margin and control confirmed by DPhuoc-08 on #62, 2026-11-29). The C2 control is the simulated arrival order (row order of the split); it is not true arrival order. C3 must be registered (#69 step 4) in the registry before its first measurement; it is not registered yet.

## 1. Flow to test (needs #67 backend and #68 UI)

| Step | Action | Expected | Result column to fill |
|---|---|---|---|
| 1 | Start the app with the command from the README section "Run the app" | UI opens; startup time and peak RAM are noted for C3 | commit, device |
| 2 | Score one synthetic post (schema of the app) | the post appears in the queue with a risk score and a label guess | pass/fail |
| 3 | Confirm a label for a queued post | the post leaves the queue; the labelled pool grows by one | pass/fail |
| 3b | Confirm the same post again, once with the same label and once with a different label | the pool does not grow (still one entry per post id); a different label replaces the earlier one and the last label is used for the update. Record the pool size before and after | pass/fail, pool size |
| 3c | Start from a fixture with 127 confirmed labels, then confirm one more (128th) | no update is triggered at 127; at 128 the app starts the update by itself, with no manual trigger. Record the pool size, the trigger time and the decision | pass/fail |
| 4 | After the update of step 3c (or one manual update of a smaller pool, if the app has that action) | a candidate version is trained; accepted only if the dev check passes; the version list shows `accepted` and `train_sec`. Record which branch (accepted or rejected) was observed | pass/fail, branch |
| 5 | Reject a candidate | the served model stays the previous accepted version | pass/fail |
| 6 | Restore an older checkpoint | the served model and its dev F1 equal those logged for that version | pass/fail |
| 7 | Restart the app | the queue, labelled pool and version list are the same as before | pass/fail |

Fixtures: the 127 to 128 labels fixture and the duplicate-label cases are synthetic and handed to #25 together with the command that loads them (checkpoint v0 from #73).

Allowed data: synthetic posts and EMSCAD public posts; ViReCAX only if the data was obtained from the authors. No test label is read at any step. Dummy-learner results, baseline results (`runs/`) and real-app results are recorded in three separate tables and never mixed.

## 2. Reproduce C1 and C2 on dev (no app needed)

```bash
export PYTHONPATH=src
python -m lab03.eval.report                  # dev only; test labels stay locked
# tables: reports/tables/c1_<ds>_dev.{csv,md}, c2_<ds>_dev.{csv,md}; figure: reports/figures/c2_<ds>_dev.png
```
The test numbers come only from the single unlock of #16 (ViReCAX) and #19 (EMSCAD).

## 3. C3 status

`not measured` until the backend (#67) and UI (#68) run. When they do, record: number of services and install steps (from #63), startup time, peak RAM, and p50/p95 scoring latency, each with commit and device. Report C3 as `not measured` in §V-C and §V-F if no run exists by the 09/12 draft.
