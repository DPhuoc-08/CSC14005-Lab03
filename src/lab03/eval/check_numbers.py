"""Kiểm số trong PDF báo cáo so với facts (issue #5, L-I3 · Hiệp; tiêu chí G-08).

    python -m lab03.eval.check_numbers --pdf drafts/2026-12-06.pdf --facts reports/facts.yaml \
        [--manual reports/facts_manual.yaml] --out qa-private/out/numbers.json

Mọi số thập phân trong PDF phải khớp, KÈM DẤU, một giá trị v trong facts ở một trong ba dạng:
`round(v*100, 2)` (dạng %), `round(v, 4)` hoặc `round(v, 2)`; không khớp thì vào `unsourced`.
Số âm trong PDF chỉ khớp giá trị âm (0.0123 không khớp -0.0123). Thoát mã 1 nếu còn số không nguồn.
Số có dấu phẩy hàng nghìn (1,429.50) được đọc nguyên số; mã arXiv (arXiv:1910.01108) không phải số liệu nên bỏ qua.

facts_manual.yaml: mỗi mục `{value: <số hoặc danh sách số>, source: "<nguồn>"}`; thiếu `source` là lỗi.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import yaml
from pypdf import PdfReader

# số thập phân đứng riêng: không dính chữ/số/dấu chấm/gạch chéo ở hai bên (loại DOI, phiên bản, ngày);
# phần nguyên có thể có dấu phẩy hàng nghìn (1,429.50), nếu không regex chỉ bắt được "429.50"
DECIMAL = re.compile(r"(?<![\w./])[-−]?(?:\d{1,3}(?:,\d{3})+|\d+)\.\d+(?![\w/]|\.\d)")
# số mục/hình/bảng/công thức và mã arXiv không phải số liệu
LABEL_BEFORE = re.compile(r"(?:Sec(?:tion|\.)?|Fig(?:ure|\.)?|Table|TABLE|Eq(?:uation|\.)?|Appendix|§|arXiv:?)\s*$")
HEADING_AFTER = re.compile(r"^\s+[A-Z]")


def _numeric_leaves(obj) -> list[float]:
    out = []
    if isinstance(obj, bool):
        return out
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("runs", "runs_a", "runs_b", "B", "n_seeds"):
                continue
            out.extend(_numeric_leaves(v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(_numeric_leaves(v))
    return out


def load_allowed(facts_path: Path, manual_path: Path | None) -> list[float]:
    facts = yaml.safe_load(Path(facts_path).read_text(encoding="utf-8")) or {}
    values: list[float] = []
    for key, val in facts.items():
        if key != "_meta":
            values.extend(_numeric_leaves(val))
    if manual_path:
        manual = yaml.safe_load(Path(manual_path).read_text(encoding="utf-8")) or {}
        for key, entry in manual.items():
            if not isinstance(entry, dict) or not entry.get("source"):
                raise SystemExit(f"{manual_path}: entry {key!r} needs a `source`")
            if "value" not in entry:
                raise SystemExit(f"{manual_path}: entry {key!r} needs a `value`")
            values.extend(_numeric_leaves(entry["value"]))
    return values


def allowed_forms(values: list[float]) -> set[float]:
    forms: set[float] = set()
    for v in values:
        for f in (round(v * 100, 2), round(v, 4), round(v, 2)):
            forms.add(round(f, 6))
    return forms


def extract_numbers(pdf_path: Path) -> list[dict]:
    found = []
    for page_no, page in enumerate(PdfReader(str(pdf_path)).pages, start=1):
        text = page.extract_text() or ""
        for line in text.splitlines():
            for m in DECIMAL.finditer(line):
                before, after = line[:m.start()], line[m.end():]
                if LABEL_BEFORE.search(before) or (not before.strip() and HEADING_AFTER.match(after)):
                    continue
                raw = m.group(0)
                value = float(raw.replace("−", "-").replace(",", ""))
                found.append({"text": raw, "value": value, "page": page_no,
                              "context": line.strip()[:120]})
    return found


def check(pdf: Path, facts: Path, manual: Path | None) -> dict:
    allowed = allowed_forms(load_allowed(facts, manual))
    numbers = extract_numbers(pdf)
    unsourced = [{k: n[k] for k in ("text", "page", "context")} for n in numbers
                 if round(n["value"], 6) not in allowed]
    return {"pdf": str(pdf), "n_numbers": len(numbers), "n_matched": len(numbers) - len(unsourced),
            "unsourced": unsourced}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="List decimal numbers in a PDF that are not in facts")
    ap.add_argument("--pdf", required=True, type=Path)
    ap.add_argument("--facts", required=True, type=Path)
    ap.add_argument("--manual", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    result = check(args.pdf, args.facts, args.manual)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{result['n_matched']}/{result['n_numbers']} numbers matched; "
          f"{len(result['unsourced'])} unsourced -> {args.out}", file=sys.stderr)
    return 1 if result["unsourced"] else 0


if __name__ == "__main__":
    sys.exit(main())
