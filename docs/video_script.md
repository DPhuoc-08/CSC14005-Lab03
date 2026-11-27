# Video Script (Option 2 — Issue #25 / L-R4)

- **Language:** English (matching the report and assignment brief, Lab03 l.34).
- **Target total duration:** `≤ 1,800` seconds (`≤ 30` minutes), verified via `ffprobe -v error -show_entries format=duration -of csv=p=0 <final_video>`.
- **Required elements (Lab03 l.157):**
  1. Present the proposed improvements (Option 2: replay buffer and EMA weight averaging);
  2. Demo installation / environment setup and run at least one CLI command per member's module;
  3. Compare empirical results across baselines, online strategies, and improvements;
  4. Explain the code and observed behavior (including why improvements help, do not differ significantly, or regress).
- **Final numbers policy:** Bracketed `[TODO from ...]` placeholders must be replaced exclusively with verified design decisions and numbers from `reports/facts.yaml` after #14, #15, and #16 complete.

---

## Segment Allocation (Plan 4c, 27:00 content + 3:00 buffer ≤ 30:00 hard cap)

| Time | Speaker | Content (Plan v3 §4c) | Live CLI Command / Visual on Screen |
|---|---|---|---|
| `0:00–2:00` | Phước | Problem, paper, how the team works | Slide: ViReCAX overview, Option 2 scope & `contracts.py` workflow |
| `2:00–7:00` | Đạt | ViReCAX & EMSCAD data pipelines; installation & stream-generation demo (`demo cài đặt`) | `uv venv --python 3.12 ...`, `pip install -r requirements.txt`, `pytest -q`, `python -m lab03.data.emscad ...` & `stream ...` |
| `7:00–12:00` | Khang | DistilBERT-CNN, embedding cache, theory; error analysis | `PYTHONPATH=src python -m lab03.embed --help` & `pytest -q tests/test_transformer.py` / error analysis CLI |
| `12:00–17:00` | Phúc | Run S1–S3 (demo); Table 16 reproduction; replay buffer (present improvement) | `PYTHONPATH=src python -m lab03.run configs/... --seed 0` |
| `17:00–22:00` | Hiệp | Evaluation protocol, test lock, paired bootstrap; final comparison tables (compare results) | `PYTHONPATH=src python -m lab03.eval.report` & `check_numbers` |
| `22:00–27:00` | Phước | EMA; improvement results & why (explanation); paper critique; conclusion | EMA run command + improvement vs. baseline curves & summary slide |
| `27:00–30:00` | — | Buffer (`Dự phòng`, up to 3:00 margin under 30:00 hard cap) | — |

**Total planned runtime:** `27:00` active content + `3:00` buffer (`≤ 30:00` hard cap).

---

## Detailed Script by Segment

### Segment 1 — Phước (`0:00–2:00`): Problem, Paper, How the Team Works
- **Goal (Plan 4c):** Introduce the abnormal job-posting problem, the target paper (Nguyen et al., 2026), and our team's modular workflow.
- **Visuals:** Slide deck showing the ViReCAX pipeline, Option 2 focus (Task 1 online classification with DistilBERT-CNN), and repository architecture (`contracts.py` decoupling `data/`, `learners/`, `strategies/`, and `eval/`).
- **Talking points:**
  - Introduce abnormal job-posting detection (`CLEAN`, `WARNING`, `SEEDING`) and the target paper *Abnormal job postings detection with explanation on Vietnamese job hunter platforms* (Nguyen et al., 2026, *Neural Computing and Applications*).
  - State our Option 2 objectives: reproducing the paper's online learning strategies (S1–S3) on ViReCAX, testing cross-dataset generalization on English EMSCAD, and investigating two continual-learning improvements (experience replay and EMA weight averaging).
  - Explain how the 5-member team collaborates around frozen interfaces in `src/lab03/contracts.py` (`Splits`, `Stream`, `Learner`, `RunLogger`), branch protection, and automated number verification (`facts.yaml` + `check_numbers.py`).

---

### Segment 2 — Đạt (`2:00–7:00`): ViReCAX & EMSCAD Data Pipelines; Installation & Stream-Generation Demo (`demo cài đặt`)
- **Goal (Plan 4c / l.157):** Demo fresh environment installation (`demo cài đặt`), data preparation (`virecax.py`, `emscad.py`), and stream generation (`stream.py`), and explain cross-dataset adaptation.
- **Visuals:** Terminal showing virtual environment creation, dependency installation, test verification, EMSCAD processing, and stream generation + slide comparing ViReCAX and EMSCAD splits.
- **On-screen commands:**
  ```bash
  uv venv --python 3.12 && source .venv/bin/activate
  pip install -r requirements.txt
  pytest -q
  PYTHONPATH=src .venv/bin/python -m lab03.data.emscad --raw-path data/raw_emscad/fake_job_postings.csv
  PYTHONPATH=src .venv/bin/python -m lab03.data.stream --dataset emscad --batch-size 128 --seeds 0 1 2
  PYTHONPATH=src .venv/bin/python -c "from lab03.contracts import Splits; s=Splits.load('emscad'); print(len(s.train), len(s.dev), len(s.test), s.label_names)"
  ```
- **Draft narration (ready to record):**
  > "First, let's demonstrate our reproducible environment setup from a clean checkout. We create a Python 3.12 virtual environment with `uv venv`, install the pinned dependencies from `requirements.txt`, and run `pytest -q` to verify that all data, learner, strategy, and evaluation contracts pass out of the box.
  >
  > Next, I'll walk through our data preparation modules: `virecax.py`, `emscad.py`, `stream.py`, and `manifest.py`. To reproduce Table 16 fairly, every strategy must see the exact same preprocessing and stream order. In `virecax.py`, each of the 21 attributes passes through Unicode NFC normalization, HTML entity decoding and tag stripping, emoji removal, lowercasing, and whitespace collapsing, before wrapping into `[CLS] <field>: <value> [SEP]` text. Test labels are immediately separated into `test_labels.parquet`, so `Splits.load()` never exposes ground-truth test labels during training.
  >
  > In `stream.py`, `make_stream` draws a stratified 20% initialization set using `floor(0.2 * N)`—giving 1,687 postings out of 8,437—then shuffles the remaining 80% with a fixed NumPy seed (`0`, `1`, `2`) into 52 complete batches of 128 postings, discarding the 94-row tail. Every file hash and count is logged into `manifests/<dataset>.json`.
  >
  > For our new dataset requirement, `emscad.py` prepares the 17,880-row English EMSCAD corpus. It formats all 16 fields with the same `preprocess_value` helper while keeping pre-masked `#URL_...#`, `#EMAIL_...#`, and `#PHONE_...#` tokens intact, removes 330 exact-text duplicates, splits 70/10/20 stratified, and stratified-subsamples `train` to 8,437 rows so the stream length matches ViReCAX. Running the CLI right now produces `Splits.load('emscad')` with 8,437 train, 1,755 dev, and 3,510 test postings and adapts the label contract from 3 classes to 2 (`REAL`, `FAKE`). Because the language, class count, and 4.87% positive rate differ from ViReCAX, we never compare raw F1 scores directly across datasets—only whether strategy trends hold."

---

### Segment 3 — Khang (`7:00–12:00`): DistilBERT-CNN, Embedding Cache, Theory & Error Analysis
- **Goal (Plan 4c / l.157):** Explain DistilBERT-CNN architecture, frozen-encoder embedding cache theory and implementation, and error analysis across datasets.
- **Visuals:** Terminal demonstrating `embed.py` and `pytest -q tests/test_transformer.py` (plus error analysis CLI) + confusion matrices and sample error cases from `[TODO from #16]`.
- **On-screen commands:**
  ```bash
  PYTHONPATH=src .venv/bin/python -m lab03.embed --help
  PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_transformer.py
  ```
- **Talking points:**
  - Explain the theoretical rationale and mechanics of frozen-encoder embedding caching (`embed.py`): precomputing token representations (`float16` storage, `float32` training) so all online strategies train the CNN classification head identically and deterministically on CPU/GPU.
  - Walk through `TransformerLearner` (CNN head over frozen DistilBERT embeddings, kernel pooling, `snapshot()`/`restore()` state management on CPU, Adam optimizer, and Cross-Entropy loss).
  - Present the error analysis (`[TODO from #16: confusion matrices and anonymized failure examples on ViReCAX and EMSCAD]`), highlighting why borderline `SEEDING`/`WARNING` vs. `CLEAN` postings in ViReCAX and minority `FAKE` postings in EMSCAD trigger misclassifications.

---

### Segment 4 — Phúc (`12:00–17:00`): Run S1–S3 (Demo), Table 16 Reproduction & Replay Buffer Improvement
- **Goal (Plan 4c / l.157):** Live demo running S1–S3 via `run.py`, present Table 16 reproduction results, and present Improvement 1 (Replay Buffer).
- **Visuals:** Terminal running `python -m lab03.run` on baseline/replay configs + Table 16 reproduction comparison table and F1-by-version curves from `[TODO from #13 / #14 / #16]`.
- **On-screen command:**
  ```bash
  PYTHONPATH=src .venv/bin/python -m lab03.run configs/example.yaml --seed 0
  ```
- **Talking points:**
  - Explain and demo the three baseline online strategies in `s1_s3.py`: **S1** (continuous update on every incoming batch), **S2** (dev-gated acceptance with rollback via `snapshot()`/`restore()`), and **S3** (merged window update over all $M$ batches in place of the $M$-th batch alone at every $M$-th step).
  - Present our **Table 16 reproduction** (`[TODO from #13 / #16: reproduced offline and S1–S3 Macro F1 across seeds 0, 1, 2 vs. paper Table 16 values]`), discussing batch-to-batch F1 oscillation and variance across stream seeds.
  - Present **Improvement 1 (Replay Buffer)**: explain `[TODO from #14: replay buffer sampling/eviction design once finalized in #14 and approved by R-YT]`, how past samples are rehearsed alongside incoming stream batches in `replay.py`, and its empirical impact (`[TODO from #14 / #16: Macro F1, oscillation, and update cost vs. S1–S3]`).

---

### Segment 5 — Hiệp (`17:00–22:00`): Evaluation Protocol, Test Lock, Paired Bootstrap & Final Comparison Tables
- **Goal (Plan 4c / l.157):** Present the evaluation protocol, test-set lock enforcement, paired bootstrap significance testing, and final comparison tables across ViReCAX and EMSCAD.
- **Visuals:** Terminal running `lab03.eval.report` and `lab03.eval.check_numbers` + final comparison tables from `[TODO from #16]`.
- **On-screen commands:**
  ```bash
  PYTHONPATH=src .venv/bin/python -m lab03.eval.report
  PYTHONPATH=src .venv/bin/python -m lab03.eval.check_numbers --pdf drafts/<date>.pdf --facts reports/facts.yaml --manual reports/facts_manual.yaml --out /tmp/numbers.json
  ```
- **Talking points:**
  - Explain the evaluation protocol: 3 seeds (`0, 1, 2`), development-set model selection, strict test-lock enforcement (`test_unlock.log`, unlocked once at GL3), and paired bootstrap 95% confidence intervals.
  - Demonstrate `report.py` generating `reports/facts.yaml` and `check_numbers.py` verifying that every number in the report matches `facts.yaml` or `facts_manual.yaml`.
  - Compare the **final comparison tables** across ViReCAX and EMSCAD (`[TODO from #16 / #19: offline, S1–S3, Replay, and EMA metrics + paired bootstrap 95% CIs]`), noting which differences are statistically significant and why raw magnitudes are not compared across datasets.

---

### Segment 6 — Phước (`22:00–27:00`): EMA, Improvement Results & Why, Paper Critique & Conclusion
- **Goal (Plan 4c / l.157):** Present Improvement 2 (EMA), explain the empirical improvement results and why they behave as observed, deliver the paper critique, and conclude.
- **Visuals:** Terminal/slide showing `ema.py` update rule + version-wise F1/ECE trajectory plots (`[TODO from #15 / #16]`) + paper critique & conclusion slide.
- **On-screen command:**
  ```bash
  PYTHONPATH=src .venv/bin/python -m lab03.run configs/example.yaml --seed 0
  ```
- **Talking points:**
  - Present **Improvement 2 (EMA weight averaging)** in `ema.py`: explain how maintaining an exponential moving average of model weights across streaming updates dampens single-batch gradient noise, and report `[TODO from #15 / #16: whether EMA improves or changes Macro F1 and ECE based on 95% CI]`.
  - **Improvement results & why (explanation):** synthesize why Replay and EMA help, show neutral behavior, or regress relative to S1–S3 on ViReCAX and EMSCAD (`[TODO from #14 / #15 / #16 / #19: mechanistic explanation tied to frozen-encoder capacity, class imbalance, dev-gating, and batch drift]`).
  - **Paper critique:** critically assess Nguyen et al. (2026) based on our reproduction and code audit—single-seed evaluation without confidence intervals, S3 implementation details (`online_training_3.py` merged-batch replacement at step $M$), lack of calibration or forgetting metrics, and the computational trade-off of full fine-tuning vs. frozen backbones.
  - **Conclusion:** summarize key takeaways from reproducing ViReCAX, extending the pipeline to EMSCAD, and evaluating Replay and EMA under a rigorous, test-locked protocol.

---

### Buffer (`27:00–30:00`): `Dự phòng`
- Up to `3:00` safety buffer for transitions and pacing so the final concatenated video stays strictly `≤ 1,800` seconds (`30:00`).

---

## Recording & Post-Production Checklist (Issue #25)
- [ ] Replace `[TODO from #13 / #14 / #15 / #16 / #19]` placeholders after experiments and #16 lock final results
- [ ] All members record their assigned segments (`1080p`, clear audio, live terminal command visible) by **Thu 10/12 12:00**
- [ ] Concatenate/edit clips; verify total duration `ffprobe -v error -show_entries format=duration -of csv=p=0 <final_video>` ≤ `1800` seconds
- [ ] Write actual timestamps for all 4 required items (Lab03 l.157) and all 6 segments into `video-<YYYY-MM-DD>.md` for R-SP grading
- [ ] Upload to unlisted YouTube or public-link Drive (retained ≥ 2 years), verify in an incognito browser window, and send link to Phước by **Fri 11/12 12:00**
