"""Kiểm gói nộp trước khi nộp (issue #24, L-R3 · Hiệp; tiêu chí G-03..G-07, G-09).

    python scripts/check_submission.py --zip "[Group07].zip" --pdf report.pdf --video demo.mp4 \
        --group-id 07 --out qa-private/out/submission.json

Mỗi kiểm tra ra một mục {id, status, detail}; status là PASS, FAIL hoặc UNVERIFIED
(UNVERIFIED không bao giờ tính là PASS). Thoát mã 1 nếu có FAIL.
Chi tiết từng kiểm tra: docs/code_walkthrough.md, mục check_submission.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import re
import shutil
import subprocess
import sys
import zipfile
import zlib
from pathlib import Path, PurePosixPath

ZIP_NAME = re.compile(r"^\[Group(\d{2})\]\.zip$")
MAX_VIDEO_SECONDS = 1800
HEADINGS = ["Abstract", "Introduction", "Related Work", "Proposed", "Experimental Setup",
            "Results and Discussion", "Conclusion", "References"]
FORBIDDEN_SUFFIXES = (".parquet", ".csv")
ALLOWED_CSV = "code/reports/registry.csv"
# bảng đếm lỗi của §V-D (#26): chỉ số tổng hợp, không có văn bản tin hay ID; đúng thư mục này, đúng tiền tố errors_
ERRORS_CSV = re.compile(r"^code/reports/tables/errors_[^/]+\.csv$")
LINK_SUFFIXES = (".txt", ".md", ".url", ".html")
TEXT_SUFFIXES = (".md", ".txt", ".py", ".yaml", ".yml", ".json", ".toml", ".cfg", ".ini", ".ipynb",
                 ".tex", ".html", ".rst", ".url", ".sh")
MAX_TEXT_BYTES = 5_000_000
# lỗi khi mở zip hoặc đọc một file trong đó: CRC sai, dữ liệu nén hỏng (deflate, LZMA), file mã hóa,
# kiểu nén không hỗ trợ hoặc tên file UTF-8 hỏng
ZIP_READ_ERRORS = (zipfile.BadZipFile, zlib.error, lzma.LZMAError, RuntimeError, OSError, EOFError,
                   UnicodeDecodeError)

EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# Số di động Việt Nam: 0[35789]xxxxxxxx hoặc +84/84[35789]xxxxxxxx, cho phép cách/gạch/chấm giữa các nhóm.
PHONE = re.compile(r"(?<![\w.])(?:\+?84|0)[\s.-]?[35789](?:[\s.-]?\d){8}(?![\w]|\.\d)")
# "người liên hệ: <tên>" (G-09). Tên phải bắt đầu bằng một chữ cái: rỗng, `<XXX>`, `[SEP]`, `***`, dấu câu/dấu nháy và số
# (SĐT đã che như `09XXXXXX08`) không bị báo. `XXX` và giá trị giả `value-N` của dữ liệu tổng hợp cũng được cho qua.
CONTACT = re.compile(r"người liên hệ:[ \t]*(?P<name>[^\W\d_]\S*)", re.IGNORECASE)
CONTACT_MASKED = re.compile(r"(?:x+|value-\d+)\W*", re.IGNORECASE)
# Trọng số học từ ViReCAX và ví dụ cục bộ không được vào zip (#73, #26).
FORBIDDEN_DIRS = ("cache", "checkpoints", "app_state", "examples_local")
FORBIDDEN_WEIGHT_SUFFIXES = (".pt", ".bin", ".safetensors")


def result(check_id: str, status: str, detail: str) -> dict:
    return {"id": check_id, "status": status, "detail": detail}


# ---------------------------------------------------------------- từng kiểm tra
def check_zip_name(zip_path: Path, group_id: str) -> dict:
    m = ZIP_NAME.match(zip_path.name)
    if not m:
        return result("zip_name", "FAIL", f"{zip_path.name!r} does not match {ZIP_NAME.pattern}")
    if m.group(1) != group_id:
        return result("zip_name", "FAIL", f"zip has Group{m.group(1)}, expected Group{group_id}")
    return result("zip_name", "PASS", zip_path.name)


def _files(names: list[str]) -> list[str]:
    return [n for n in names if not n.endswith("/")]


def check_zip_layout(names: list[str], texts: dict[str, str]) -> dict:
    files = _files(names)
    problems = []
    if "code/README.md" not in files:
        problems.append("missing code/README.md")
    if not any(n.startswith("code/src/") for n in files):
        problems.append("missing code/src/")
    pdfs = [n for n in files if n.lower().endswith(".pdf")]
    if len(pdfs) != 1:
        problems.append(f"expected exactly one PDF, found {len(pdfs)}")
    # file link: file văn bản ở gốc zip (ngoài code/) chứa một URL http(s)
    links = [n for n in files if "/" not in n and n.lower().endswith(LINK_SUFFIXES)
             and re.search(r"https?://\S+", texts.get(n, ""))]
    if len(links) != 1:
        problems.append(f"expected exactly one link file at zip root with an http(s) URL, found {len(links)}")
    if problems:
        return result("zip_layout", "FAIL", "; ".join(problems))
    return result("zip_layout", "PASS", f"PDF={pdfs[0]}, link file={links[0]}")


def check_forbidden(names: list[str]) -> dict:
    bad = []
    for n in _files(names):
        parts = PurePosixPath(n).parts
        low = n.lower()
        if low.endswith((".parquet",) + FORBIDDEN_WEIGHT_SUFFIXES) or any(d in parts for d in FORBIDDEN_DIRS):
            bad.append(n)
        elif low.endswith(".csv") and n != ALLOWED_CSV and not ERRORS_CSV.match(n):
            bad.append(n)
    if bad:
        shown = ", ".join(bad[:10]) + (f" (+{len(bad) - 10} more)" if len(bad) > 10 else "")
        return result("forbidden_files", "FAIL", shown)
    return result("forbidden_files", "PASS", "no *.parquet, model weights (*.pt, *.bin, *.safetensors), cache/, "
                  "checkpoints/, app_state/, examples_local/, or *.csv (except code/reports/registry.csv and code/reports/tables/errors_*.csv)")


def probe_duration(video: Path) -> float | None:
    """Thời lượng (giây) bằng ffprobe; None nếu không có ffprobe hoặc ffprobe lỗi."""
    exe = shutil.which("ffprobe")
    if exe is None:
        return None
    try:
        out = subprocess.run([exe, "-v", "error", "-show_entries", "format=duration", "-of",
                              "default=noprint_wrappers=1:nokey=1", str(video)],
                             capture_output=True, text=True, check=True, timeout=60).stdout.strip()
        return float(out)
    except (subprocess.SubprocessError, ValueError, OSError):
        return None


def check_video(video: Path | None) -> dict:
    if video is None:
        return result("video_duration", "UNVERIFIED", "no --video given")
    if not video.exists():
        return result("video_duration", "FAIL", f"{video} not found")
    seconds = probe_duration(video)
    if seconds is None:
        return result("video_duration", "UNVERIFIED", "ffprobe missing or failed; duration not checked")
    if seconds > MAX_VIDEO_SECONDS:
        return result("video_duration", "FAIL", f"{seconds:.1f}s > {MAX_VIDEO_SECONDS}s")
    return result("video_duration", "PASS", f"{seconds:.1f}s <= {MAX_VIDEO_SECONDS}s")


def pdf_text(pdf: Path) -> str:
    from pypdf import PdfReader
    return "\n".join((p.extract_text() or "") for p in PdfReader(str(pdf)).pages)


def find_headings(text: str) -> tuple[list[str], list[str]]:
    """Tiêu đề mục đứng đầu dòng, được phép có số/số La Mã/chữ cái đứng trước ("II. ", "3 ", "B.")."""
    found, missing = [], []
    for h in HEADINGS:
        pat = re.compile(rf"^\s*(?:(?:[IVX]+|\d+|[A-Z])[.)]?\s+)?{re.escape(h)}\b", re.IGNORECASE | re.MULTILINE)
        (found if pat.search(text) else missing).append(h)
    return found, missing


def check_headings(text: str) -> dict:
    _, missing = find_headings(text)
    if missing:
        return result("pdf_headings", "FAIL", "missing: " + ", ".join(missing))
    return result("pdf_headings", "PASS", f"all {len(HEADINGS)} headings found")


def _mask(s: str) -> str:
    if len(s) <= 4:  # chuỗi ngắn (tên 2-4 ký tự): che hết
        return "*" * len(s)
    keep = 1 if len(s) <= 8 else 2  # tên 5-8 ký tự chỉ giữ một ký tự mỗi đầu
    return s[:keep] + "*" * (len(s) - 2 * keep) + s[-keep:]


def find_pii(text: str) -> list[tuple[str, str]]:
    hits = [("email", m.group(0)) for m in EMAIL.finditer(text)]
    for m in PHONE.finditer(text):
        s = m.group(0)
        if s.count(".") == 1 and not re.search(r"[\s-]", s):  # 0.912345678: số thực, không phải SĐT
            continue
        hits.append(("phone", s))
    hits += [("contact", m.group("name")) for m in CONTACT.finditer(text)
             if not CONTACT_MASKED.fullmatch(m.group("name"))]
    return hits


def check_pii(sources: dict[str, str]) -> dict:
    """sources: tên nguồn -> văn bản. Chỉ ghi vị trí và chuỗi đã che, không ghi nguyên văn."""
    found = [f"{name}: {kind} {_mask(val)}" for name, text in sources.items() for kind, val in find_pii(text)]
    if found:
        shown = "; ".join(found[:10]) + (f" (+{len(found) - 10} more)" if len(found) > 10 else "")
        return result("pii", "FAIL", shown)
    return result("pii", "PASS", f"no Vietnamese phone numbers, emails, or unmasked contact names in {len(sources)} text sources")


# ---------------------------------------------------------------- điều phối
def read_zip_texts(zf: zipfile.ZipFile, unreadable: list[str] | None = None) -> dict[str, str]:
    """Tên -> văn bản. Tên các file văn bản không đọc được được thêm vào `unreadable`."""
    texts = {}
    for info in zf.infolist():
        if info.is_dir() or not info.filename.lower().endswith(TEXT_SUFFIXES) or info.file_size > MAX_TEXT_BYTES:
            continue
        try:
            texts[info.filename] = zf.read(info).decode("utf-8", errors="replace")
        except ZIP_READ_ERRORS:
            if unreadable is None:
                raise
            unreadable.append(info.filename)
    return texts


def run_checks(zip_path: Path, pdf: Path, video: Path | None, group_id: str) -> list[dict]:
    checks = [check_zip_name(zip_path, group_id)]
    try:
        zf = zipfile.ZipFile(zip_path)
    except ZIP_READ_ERRORS as e:
        checks.append(result("zip_layout", "FAIL", f"cannot open zip: {e}"))
        checks.append(result("forbidden_files", "FAIL", "cannot open zip: file list not checked"))
        zf = None
    texts: dict[str, str] = {}
    unscanned = "cannot open zip" if zf is None else ""  # phần zip chưa quét được thì pii không được PASS
    if zf is not None:
        with zf:
            names = zf.namelist()
            unreadable: list[str] = []
            texts = read_zip_texts(zf, unreadable)
            layout = check_zip_layout(names, texts)
            if unreadable:
                unscanned = "cannot read zip member(s): " + ", ".join(unreadable[:10])
                other = f"; {layout['detail']}" if layout["status"] == "FAIL" else ""  # giữ cả lỗi bố cục
                layout = result("zip_layout", "FAIL", unscanned + other)
            if layout["status"] == "PASS":
                member = next(n for n in names if n.lower().endswith(".pdf"))
                try:
                    with zf.open(member) as packed, pdf.open("rb") as supplied:
                        if hashlib.file_digest(packed, "sha256").digest() != hashlib.file_digest(supplied, "sha256").digest():
                            layout = result("zip_layout", "FAIL", f"{member} differs from --pdf {pdf.name}")
                except ZIP_READ_ERRORS as e:
                    layout = result("zip_layout", "FAIL", f"cannot compare packaged PDF with --pdf: {e}")
        checks.append(layout)
        checks.append(check_forbidden(names))
    checks.append(check_video(video))
    try:
        ptext = pdf_text(pdf)
    except Exception as e:  # noqa: BLE001 - PDF hỏng hay thiếu đều là FAIL có lý do
        checks.append(result("pdf_headings", "FAIL", f"cannot read PDF {pdf}: {e}"))
        checks.append(result("pii", "FAIL", f"cannot read PDF {pdf}: {e}"))
        return checks
    checks.append(check_headings(ptext))
    pii = check_pii({f"pdf:{pdf.name}": ptext, **{f"zip:{n}": t for n, t in texts.items()}})
    if unscanned:
        found = f"; {pii['detail']}" if pii["status"] == "FAIL" else ""
        pii = result("pii", "FAIL", f"zip not fully scanned ({unscanned}){found}")
    checks.append(pii)
    return checks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check the submission package before upload")
    ap.add_argument("--zip", required=True, type=Path)
    ap.add_argument("--pdf", required=True, type=Path)
    ap.add_argument("--video", type=Path, help="video file, used only for its duration (ffprobe)")
    ap.add_argument("--group-id", required=True, help="two digits, e.g. 07")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    if not re.fullmatch(r"\d{2}", args.group_id):
        ap.error("--group-id must be two digits, e.g. 07")

    checks = run_checks(args.zip, args.pdf, args.video, args.group_id)
    n_fail = sum(c["status"] == "FAIL" for c in checks)
    n_unv = sum(c["status"] == "UNVERIFIED" for c in checks)
    report = {"zip": args.zip.name, "group_id": args.group_id,
              "summary": {"pass": sum(c["status"] == "PASS" for c in checks), "fail": n_fail, "unverified": n_unv},
              "checks": checks}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for c in sorted(checks, key=lambda c: c["status"] != "FAIL"):
        print(f"{c['status']:<10} {c['id']}: {c['detail']}", file=sys.stderr)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
