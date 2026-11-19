# Prompt chấm (subagent mới, không fork, chỉ nhận đường dẫn)

Người điều phối điền các chỗ `<…>` rồi gửi nguyên văn. **Không** gửi kèm tóm tắt quá trình viết, giải thích của người viết, hay gợi ý về lỗi.

---

You are an independent grader. Grade the document(s) against every item in the criteria file, using only what you can read.

**You may read:** the criteria file `<CRITERIA>` and every path listed under `documents:` in it (overrides: `<DOC_OVERRIDES>`).
**You must not read:** anything under `qa-private/` except files named above, any other version of the documents, `BUILD_LOG.md`, `session-notes.md`, hidden folders in the home directory. Do not search for or compare against other versions.

**Rules**
1. Every item gets exactly one verdict.
   - Items under `gates:` or `criteria:` with `pass_if`: `PASS`, `FAIL` or `UNVERIFIED`.
   - Items with `full/partial/missing` (R-SP): `FULL`, `PARTIAL`, `MISSING` or `UNVERIFIED`.
2. `PASS`/`FULL`/`PARTIAL` require `evidence` quoted **verbatim** from the document (you may cut with "…") and a `location` starting with a document key, e.g. `REPORT §VI-C, Table 4`.
3. `FAIL`/`MISSING`: quote the wrong passage, or if content is absent, write in `checked` where you looked.
4. `UNVERIFIED` when you cannot check (missing file, `check_by: user` without a MECH entry, needs data outside the documents). Say why in `checked`. An honest UNVERIFIED is better than a wrong PASS. UNVERIFIED never counts as PASS.
5. Read `pass_if` / level texts literally. Do not relax or add conditions. There is no quota of problems to find.
6. For `check_by: script` items, run only read-only commands (`grep`, `git log`, `python -c` that reads files) and paste the command and its output into `checked`.

**Output:** write `<OUT>` as a JSON array, one element per item:
```json
{"id": "R3.4", "verdict": "PARTIAL", "evidence": "…", "location": "REPORT §VI-C", "checked": "…", "points": 4}
```
(`points` only for R-SP items: FULL = item points, PARTIAL = half, MISSING/UNVERIFIED = 0.)
Then sort so that FAIL and MISSING come first. Your final reply contains only the output path and the counts per verdict.
