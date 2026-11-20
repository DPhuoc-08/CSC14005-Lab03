# Video Script (Option 2 — Issue #25 / L-R4)

- **Language:** English (matching the report and assignment brief, Lab03 l.34).
- **Target total duration:** `≤ 1,800` seconds (`≤ 30` minutes), verified via `ffprobe -v error -show_entries format=duration -of csv=p=0 <final_video>`.
- **Required elements (Lab03 l.157):**
  1. Present the proposed improvements (Option 2: replay buffer and EMA weight averaging);
  2. Demo installation / environment setup and run at least one CLI command per member's module;
  3. Compare empirical results across baselines, online strategies, and improvements;
  4. Explain the code and observed behavior (including why improvements help, do not differ significantly, or regress).
- **Final numbers policy:** Bracketed `[TODO from #16 / facts.yaml]` placeholders must be replaced exclusively with verified numbers from `reports/facts.yaml` after #16 locks the final comparison tables.

---

## Segment Allocation (Plan 4c, ≤ 5 minutes per member, total ~24–27 minutes)

| Segment | Speaker | Target Time | Required Content (l.157) | Live CLI Command to Run on Screen |
|---|---|---:|---|---|
| 1. Setup, Contracts, Cache & EMA Improvement | Phước | 5:00 | Installation demo, architecture overview, EMA improvement & explanation | `python -m lab03.embed --help` / EMA run command |
| 2. Data Pipelines: ViReCAX & EMSCAD | Đạt | 4:30 | Data preparation demo (20/80 stream, EMSCAD 3→2 class adaptation), reproducibility | `PYTHONPATH=src python -m lab03.data.emscad ...` & `stream ...` |
| 3. Dummy & Transformer Learners | Khang | 4:30 | DistilBERT-CNN head on frozen cache, train/inference demo, error analysis | `pytest -q tests/test_transformer.py` / error analysis CLI |
| 4. Baselines S1–S3 & Replay Improvement | Phúc | 5:00 | Replay buffer improvement presentation, `run.py` demo, S1–S3 vs. replay comparison | `PYTHONPATH=src python -m lab03.run configs/... --seed 0` |
| 5. Evaluation, Test Lock & Result Comparison | Hiệp | 4:30 | Evaluation protocol, `facts.yaml` & `check_numbers` demo, final Table comparison & takeaways | `PYTHONPATH=src python -m lab03.eval.report` & `check_numbers` |

**Total planned runtime:** `23:30` (leaves `6:30` safety margin under the 30-minute hard cap).

---

## Detailed Script by Segment

### Segment 1 — Phước (00:00 – 05:00): Problem, Architecture, Setup & EMA Improvement
- **Goal (l.157):** Installation demo + improvement presentation (EMA) + explanation.
- **Visuals:** Terminal showing fresh environment setup + architecture slide (`contracts.py` → `embed.py` → `strategies/` → `eval/`).
- **On-screen commands:**
  ```bash
  uv venv --python 3.12 && source .venv/bin/activate
  pip install -r requirements.txt
  pytest -q
  ```
- **Talking points:**
  - Introduce ViReCAX (Nguyen et al., 2026) and Option 2 goal: stabilizing online DistilBERT-CNN updates over streaming batches without retraining from scratch.
  - Explain `contracts.py` (`Splits`, `Stream`, `Learner`, `RunLogger`) decoupling data, learners, strategies, and evaluation, plus frozen-encoder embedding caching (`embed.py`).
  - Present **Improvement 2 (EMA weight averaging)**: explain why S1/S2 oscillate across batches and how Polyak/EMA weight averaging over versions smooths weights and improves calibration (ECE), referencing `[TODO from #16: dev/test Macro F1 & ECE numbers]`.

---

### Segment 2 — Đạt (05:00 – 09:30): ViReCAX & EMSCAD Data Pipelines
- **Goal (l.157):** Demo data setup & stream generation + explain cross-dataset adaptation.
- **Visuals:** Terminal running EMSCAD build and stream verification + slide summarizing ViReCAX vs. EMSCAD schema and statistics.
- **On-screen commands:**
  ```bash
  PYTHONPATH=src .venv/bin/python -m lab03.data.emscad --raw-path data/raw_emscad/fake_job_postings.csv
  PYTHONPATH=src .venv/bin/python -m lab03.data.stream --dataset emscad --batch-size 128 --seeds 0 1 2
  PYTHONPATH=src .venv/bin/python -c "from lab03.contracts import Splits; s=Splits.load('emscad'); print(len(s.train), len(s.dev), len(s.test), s.label_names)"
  ```
- **Draft narration (ready to record):**
  > "Next, I'll walk through our data preparation modules: `virecax.py`, `emscad.py`, `stream.py`, and `manifest.py`. To reproduce Table 16 fairly, every strategy must see the exact same preprocessing and stream order. In `virecax.py`, each of the 21 attributes passes through Unicode NFC normalization, HTML entity decoding and tag stripping, emoji removal, lowercasing, and whitespace collapsing, before wrapping into `[CLS] <field>: <value> [SEP]` text. Test labels are immediately separated into `test_labels.parquet`, so `Splits.load()` never exposes ground-truth test labels during training.
  >
  > In `stream.py`, `make_stream` draws a stratified 20% initialization set using `floor(0.2 * N)`—giving 1,687 postings out of 8,437—then shuffles the remaining 80% with a fixed NumPy seed (`0`, `1`, `2`) into 52 complete batches of 128 postings, discarding the 94-row tail. Every file hash and count is logged into `manifests/<dataset>.json`.
  >
  > For our new dataset requirement, `emscad.py` prepares the 17,880-row English EMSCAD corpus. It formats all 16 fields with the same `preprocess_value` helper while keeping pre-masked `#URL_...#`, `#EMAIL_...#`, and `#PHONE_...#` tokens intact, removes 330 exact-text duplicates, splits 70/10/20 stratified, and stratified-subsamples `train` to 8,437 rows so the stream length matches ViReCAX. Running the CLI right now produces `Splits.load('emscad')` with 8,437 train, 1,755 dev, and 3,510 test postings and adapts the label contract from 3 classes to 2 (`REAL`, `FAKE`). Because the language, class count, and 4.87% positive rate differ from ViReCAX, we never compare raw F1 scores directly across datasets—only whether strategy trends hold."

---

### Segment 3 — Khang (09:30 – 14:00): `TransformerLearner` & Error Analysis
- **Goal (l.157):** Demo `TransformerLearner` / error analysis CLI + explain DistilBERT-CNN architecture and failure modes.
- **Visuals:** Terminal running `pytest -q tests/test_transformer.py` (or `eval/errors.py`) + confusion matrices from `[TODO from #16]`.
- **On-screen command:**
  ```bash
  PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_transformer.py
  ```
- **Talking points:**
  - Explain `TransformerLearner` (CNN head over frozen DistilBERT embeddings, mean/conv pooling, `snapshot()`/`restore()` on CPU, Adam + CrossEntropy).
  - Show confusion matrices and anonymized error examples on ViReCAX and EMSCAD (`[TODO from #16]`), explaining why borderline `SEEDING`/`WARNING` vs. `CLEAN` and minority `FAKE` postings cause errors.

---

### Segment 4 — Phúc (14:00 – 19:00): Strategies S1–S3, `run.py` & Replay Buffer Improvement
- **Goal (l.157):** Present Replay Buffer improvement + live `run.py` demo + compare S1–S3 vs. Replay.
- **Visuals:** Terminal running `python -m lab03.run` on a config + F1-by-version curve plot from `[TODO from #16]`.
- **On-screen command:**
  ```bash
  PYTHONPATH=src .venv/bin/python -m lab03.run configs/example.yaml --seed 0
  ```
- **Talking points:**
  - Explain S1 (always accept), S2 (dev-gated rollback via `snapshot`/`restore`), and S3 (merged $M$-batch retraining).
  - Present **Improvement 1 (Replay Buffer)**: reservoir/stratified buffer of past samples mixed into incoming batches to mitigate catastrophic forgetting without S3's full merged-batch cost.
  - Compare S2 vs. Replay (`[TODO from #16: Macro F1, oscillation, update latency]`) and explain why Replay helps or shows no statistically significant gain according to the 95% paired bootstrap CI.

---

### Segment 5 — Hiệp (19:00 – 23:30): Evaluation Protocol, Result Comparison & Conclusions
- **Goal (l.157):** Demo evaluation/number-checking pipeline + compare all results + summarize findings.
- **Visuals:** Terminal running `lab03.eval.report` and `lab03.eval.check_numbers` + summary tables from `[TODO from #16]`.
- **On-screen commands:**
  ```bash
  PYTHONPATH=src .venv/bin/python -m lab03.eval.report
  PYTHONPATH=src .venv/bin/python -m lab03.eval.check_numbers --pdf drafts/<date>.pdf --facts reports/facts.yaml --manual reports/facts_manual.yaml --out /tmp/numbers.json
  ```
- **Talking points:**
  - Explain test-lock integrity (`test_unlock.log`, single unlock per dataset), paired bootstrap 95% CI across 3 seeds, and `check_numbers.py` preventing unsourced numbers.
  - Walk through final ViReCAX Table 16 comparison, EMSCAD results (`[TODO from #16]`), and key conclusions (statistical honesty when CIs cross 0, trade-offs, and next steps).

---

## Recording & Post-Production Checklist (Issue #25)
- [ ] Replace `[TODO from #16]` placeholders after #16 locks final results
- [ ] All 5 members record their ≤ 5-minute clip (`1080p`, clear audio, live terminal command visible) by **Thu 10/12 12:00**
- [ ] Concatenate/edit clips; verify total duration `ffprobe -v error -show_entries format=duration -of csv=p=0 <final_video>` ≤ `1800` seconds
- [ ] Write actual timestamps for all 4 required items (Lab03 l.157) and all 5 speakers into `video-<YYYY-MM-DD>.md` for R-SP grading
- [ ] Upload to unlisted YouTube or public-link Drive (retained ≥ 2 years), verify in an incognito browser window, and send link to Phước by **Fri 11/12 12:00**
