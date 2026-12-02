# End-to-end test script and measurement status for the app (issue #69, L-O5)

Owner: Hiệp. Rules: the app never reads test labels; every number below records commit, device and data split.
Registered before any number: rows `C1` and `C2` of `reports/registry.csv` (margin and control confirmed by DPhuoc-08 on #62, 2026-11-29). The C2 control is the simulated arrival order (row order of the split); it is not true arrival order. C3 is registered in row `C3` (commit `465fb2a`, 2026-12-01), before any measurement; its comparison with the paper architecture is descriptive (service and step counts only).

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

Fixtures: `lab03.app.fixture` builds the 127 to 128 labels case and the duplicate-label cases of step 3b from synthetic postings (variants of the UI demo postings, synthetic labels; no ViReCAX or EMSCAD text, so they can be shown in the video of #25). Postings go through the same scoring path as the UI (`build_text`, K5).

```bash
export PYTHONPATH=src
python -m lab03.app.fixture --fake                     # whole scenario on the fake backend (#66): quick check
python -m lab03.app.fixture --checkpoint PATH          # real backend: preload 127 labels into app_state/
python -m lab03.app.ui --checkpoint PATH               # then label `fixture-127` in the UI: 127 -> 128 starts the S2 update
python -m lab03.app.fixture --checkpoint PATH --through-update --json e2e.json   # same flow without the UI
```

Rerunning the preload on the same state changes nothing (same labels give `unchanged`). Once the batch has been used by an update the fixture stops with an error; delete the state directory under `app_state/` to rebuild the case. Branch: on the fake backend the first two updates are accepted and the third is rejected (`fake.CANDIDATE_F1`). On the real backend the branch depends on the model, so the video and §V-C state the branch that was observed.

**Status on 2026-12-02 (real backend of PR #107 at `56282e0`, checkpoint v0, Kaggle CPU, synthetic postings, `threshold=8`; run by Khang, reported on #107):** step 2 passed (12 out-of-cache postings scored); step 4 observed the **rejected** branch (candidate dev F1 0.3134 against served 0.4708; served version stays v0, v1 listed as rejected); step 7 passed (versions and queue identical after restart, rescoring differs by 0.0). Not yet run on the real model: the 128-label fixture, the accepted branch and rollback (steps 3c, 5 accepted case, 6). These remain for the run with this fixture.

Allowed data: synthetic posts and EMSCAD public posts; ViReCAX only if the data was obtained from the authors. No test label is read at any step. Dummy-learner results, baseline results (`runs/`) and real-app results are recorded in three separate tables and never mixed.

## 2. Reproduce C1 and C2 on dev (no app needed)

```bash
export PYTHONPATH=src
python -m lab03.eval.report                  # dev only; test labels stay locked
# tables: reports/tables/c1_<ds>_dev.{csv,md}, c2_<ds>_dev.{csv,md}; figure: reports/figures/c2_<ds>_dev.png
```
The test numbers come only from the single unlock of #16 (ViReCAX) and #19 (EMSCAD).

## 3. C3 status

`not measured` until the backend (#67) and UI (#68) run. When they do, record: number of services and install steps (from #63), startup time, peak RAM, and p50/p95 scoring latency, each with commit and device. The fixture command measures the backend part in one run: `python -m lab03.app.fixture --checkpoint PATH --through-update --measure 50 --json c3.json` reports `backend_startup_sec` (service creation: checkpoint, cache, dev and state; without building the Gradio page), `c3_scoring` (p50/p95 over 50 new out-of-cache postings scored one by one; the first call includes loading the encoder and is reported separately) and `peak_rss_mb` (Linux and macOS via `resource`, Windows needs `psutil`). Record the commit, device and whether `app_state/` existed before the run. Report C3 as `not measured` in §V-C and §V-F if no run exists by the 09/12 draft.
