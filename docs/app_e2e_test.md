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

**Status on 2026-12-03 (Kaggle CPU, real backend on `d3b5781`, checkpoint v0, `threshold=128`, synthetic postings, no UI clicks: the fixture calls the same functions as the buttons; device in section 3):**

| Step | Result |
|---|---|
| 1 | pass: UI answers `/config`; startup and RAM in section 3 |
| 2 | pass: 129 synthetic postings scored |
| 3, 3b | pass: same label gives `unchanged`, changed label gives `replaced`, pending stays 127 |
| 3c | pass: label 128 (`fixture-127`) started exactly one S2 update |
| 4 | **rejected** branch: candidate v1 dev Macro F1 0.3291 against served 0.4708, 128 labels, training 4.828 s |
| 5 | pass: v0 stays served, v1 listed as rejected; rollback to v1 is refused |
| 6 | **not run**: there is no older accepted version on the real model |
| 7 | pass: after reopening in a new process, versions and queue ids (51) match the saved state; rescoring differs by at most 2.3e-07 |

At the time of this run the accepted branch and rollback to an older accepted version had no evidence on the real model; the run of `L-O5-accepted` below covers both.

**Reference v0 checkpoint (#69, 2026-12-03):** use Khang's v0 (Kaggle Dataset `lab03-ckpt-v0`, weights SHA-256 `10161c3a333cf4b9...`, dev Macro F1 0.4708); a v0 rebuilt elsewhere can have a different dev Macro F1. On one Kaggle CPU (Xeon 2.20GHz, commit `d3b5781`, seed 0, same cache), torch 2.11.0 and 2.15.0 built identical weights at 2 threads (0.4708) and at 4 threads (0.4359), while changing the thread count changed the result (1 thread, torch 2.15.0: 0.4498); see registry rows `L-O2b-torch69` and `L-O2b-threads69` (private kernel `trndykhng/lab03-torch-69`, versions 2 and 3). The rebuild that gave 0.4067 (torch 2.15.0, i5-14400F, 4 threads) was not reproduced, so the cause of that exact value is not established.

Allowed data: synthetic posts and EMSCAD public posts; ViReCAX only if the data was obtained from the authors. No test label is read at any step. Dummy-learner results, baseline results (`runs/`) and real-app results are recorded in three separate tables and never mixed.

### Accepted branch and rollback on the real model (registry row `L-O5-accepted`)

Run on 2026-12-03 after the row was committed: Kaggle CPU kernel (private, `hippquang/lab03-o5-accepted` version 1), commit `44f6183`, Intel(R) Xeon(R) CPU @ 2.20GHz, 4 logical CPUs, 2 torch threads, Python 3.13.18, torch 2.11.0+cpu; reference v0 checkpoint; dev only, no test labels attached. `scripts/app_stream_batches.py` sent batches 1 to 3 of `streams/virecax_seed0.json` (128 train postings each, stream labels, `post_id` = stream position) through `score`, `label` and `maybe_update` of the real backend in one process. Raw output (numbers only): `reports/app_e2e_accepted.json`; its `environment` block was added by the Kaggle kernel, since the script writes only the results, so rerunning the commands in the script docstring does not produce that block. This run supersedes the earlier note that the accepted branch and rollback had no evidence on the real model.

| Update | Decision | Candidate dev Macro F1 | Served dev Macro F1 before |
|---|---|---|---|
| batch 1 (v1) | rejected | 0.4342 | 0.4708 |
| batch 2 (v2) | rejected | 0.3914 | 0.4708 |
| batch 3 (v3) | **accepted** | 0.4920 | 0.4708 |

Rollback in the same process from v3 to v0 (an older accepted version): the dev Macro F1 recomputed with the restored weights is 0.4708, equal to the logged v0 value. A new process then showed the same version table, v0 served, and the same recomputed F1 (steps 5 accepted case, 6 and 7). The offline runner `virecax-s2-s0-4e290987` also rejects batches 1 and 2 and accepts batch 3; its candidate values differ (0.4382, 0.4080, 0.4919). Both the runner and the app start the online phase with a fresh Adam; after loading a checkpoint the app also restarts minibatch order and dropout from the seed. We did not isolate what accounts for the difference. Scope: one seed, three batches, real train postings, no UI clicks; the video keeps the synthetic fixture.

## 2. Reproduce C1 and C2 on dev (no app needed)

```bash
export PYTHONPATH=src
python -m lab03.eval.report                  # dev only; test labels stay locked
# tables: reports/tables/c1_<ds>_dev.{csv,md}, c2_<ds>_dev.{csv,md}; figure: reports/figures/c2_<ds>_dev.png
```
The test numbers come only from the single unlock of #16 (ViReCAX) and #19 (EMSCAD).

## 3. C3 status

**Measured on 2026-12-03**, real backend. Raw output: `reports/app_e2e_c3.json`.

- **Commit:** `d3b5781`. **Device:** Kaggle CPU kernel (private, `hippquang/lab03-c3-e2e` version 3), Intel(R) Xeon(R) CPU @ 2.20GHz, 4 logical CPUs, 31.3 GB RAM, Linux. Python 3.13.18, torch 2.11.0+cpu, transformers 4.57.6, Gradio 5.50.0 (installed from `requirements-gpu.txt` and `requirements-app.txt`).
- **Checkpoint:** v0 built by Khang (Kaggle Dataset `lab03-ckpt-v0`), weights SHA-256 `10161c3a333cf4b9...`, dev Macro F1 0.4708; ViReCAX DistilBERT cache of #28 (the backend checks its SHA-256).
- **State before the run:** clean kernel with the source of that commit, no `app_state/`; `distilbert-base-multilingual-cased` not in the Hugging Face cache, so the first uncached posting of the preload downloaded it. No `test_labels.parquet` attached. All postings synthetic.
- **Commands:** `python -m lab03.app.fixture --checkpoint checkpoints/virecax-distilbert-cnn-s0 --through-update --measure 50 --json e2e.json`, then a second process that reopens the backend (restart check), three more processes that only build the backend, and three launches of `python -m lab03.app.ui --checkpoint checkpoints/virecax-distilbert-cnn-s0 --port 7860` timed from launch to the first answered `/config`.

| C3 quantity | Value | Samples and cache state |
|---|---|---|
| Backend startup, first process after installing | 16.79 s | 1 run, cold imports; encoder not loaded yet |
| Backend startup, later processes | 4.89 to 4.97 s | 3 runs |
| App launch to first answered `/config` | 8.84 to 10.30 s | 3 runs, model already downloaded, `app_state/` from the fixture run |
| Peak RAM of the fixture process (includes one S2 update) | 1780.5 MB | 1 run |
| Scoring one posting outside the cache, p50 / p95 | 459.6 ms / 496.2 ms | 50 synthetic postings; encoder already loaded by the preload, so these are warm latencies (the `note` field of the JSON about lazy loading does not apply to this run) |

**Services and installation steps** (descriptive; from a machine with Python to scoring, feedback and online update; getting the data is outside the count on both sides). Reference: [`system/README.md` of ViReCAX at `223137a`](https://github.com/quocnguyenx43/ViReCAX/blob/223137a6b13872888dac335bd8d2611be48fdeb6/system/README.md), read and not executed.

| | ViReCAX online system | Our app |
|---|---|---|
| Backing services | 4: ZooKeeper, Kafka, Spark, MongoDB | 0 |
| Application processes | 3 Python scripts (`client_handler.py`, `predict.py`, `online_learning_*.py`) and a Chrome extension | 1 Python process |
| Installation and start steps | 12: install and configure Kafka; install Spark and set its variables; install MongoDB; `pip install`; start ZooKeeper; start Kafka; create the topics; create the database and collections; load the version 1 results and rename the weights; load the extension; run the two processors; run the online learner | 4: `pip install`; put data and cache in place; build or copy the v0 checkpoint; launch the app |

Counting: Spark is listed as a backing service although the reference README has no separate start step for it (`predict.py` runs it in its own process), and installing Java (JDK 8, `JAVA_HOME`), which Spark and Kafka need, is not counted as a step, so the 12 steps do not overstate the reference side. The grouping into steps is ours; the table makes no claim that our app is faster than the reference system, which was not run.
