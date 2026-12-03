"""Test scripts/check_submission.py bằng zip và PDF giả (issue #24)."""
import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_submission.py"
spec = importlib.util.spec_from_file_location("check_submission", SCRIPT)
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)

GOOD_LINES = ["Abstract", "I. INTRODUCTION", "II. Related Work", "III. Proposed Method",
              "IV. Experimental Setup", "V. Results and Discussion", "VI. Conclusion", "References"]


def make_pdf(path: Path, lines: list[str]) -> Path:
    """PDF một trang, mỗi dòng một lệnh Tj; đủ để pypdf trích text."""
    esc = lambda s: s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    content = "BT /F1 12 Tf 14 TL 50 780 Td " + " ".join(f"({esc(s)}) Tj T*" for s in lines) + " ET"
    objs = ["<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 842] /Contents 4 0 R "
            "/Resources << /Font << /F1 5 0 R >> >> >>",
            f"<< /Length {len(content)} >>\nstream\n{content}\nendstream",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(out)
    return path


def make_zip(path: Path, extra: dict | None = None, drop: tuple = ()) -> Path:
    files = {"code/README.md": "# readme\n", "code/src/lab03/__init__.py": "",
             "report.pdf": b"%PDF-1.4 fake", "video.txt": "https://youtu.be/abc123\n",
             "code/reports/registry.csv": "a,b\n"}
    files.update(extra or {})
    for d in drop:
        files.pop(d)
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return path


def by_id(checks):
    return {c["id"]: c for c in checks}


@pytest.fixture
def no_ffprobe(monkeypatch):
    monkeypatch.setattr(cs.shutil, "which", lambda _: None)


def test_pdf_helper_roundtrip(tmp_path):
    text = cs.pdf_text(make_pdf(tmp_path / "a.pdf", ["Hello (world)", "Second line"]))
    assert "Hello (world)" in text and "Second line" in text


def test_all_pass_with_clean_package(tmp_path, no_ffprobe):
    pdf = make_pdf(tmp_path / "r.pdf", GOOD_LINES)
    z = make_zip(tmp_path / "[Group07].zip", extra={"report.pdf": pdf.read_bytes()})
    (tmp_path / "v.mp4").write_bytes(b"x")
    checks = by_id(cs.run_checks(z, pdf, tmp_path / "v.mp4", "07"))
    assert {k: v["status"] for k, v in checks.items()} == {
        "zip_name": "PASS", "zip_layout": "PASS", "forbidden_files": "PASS",
        "video_duration": "UNVERIFIED", "pdf_headings": "PASS", "pii": "PASS"}


@pytest.mark.parametrize("name,status", [("[Group07].zip", "PASS"), ("[Group7].zip", "FAIL"),
                                         ("Group07.zip", "FAIL"), ("[Group07] .zip", "FAIL"),
                                         ("[Group08].zip", "FAIL")])
def test_zip_name(name, status):
    assert cs.check_zip_name(Path(name), "07")["status"] == status


def test_layout_problems(tmp_path):
    z = make_zip(tmp_path / "[Group07].zip", drop=("code/README.md", "video.txt"),
                 extra={"extra.pdf": b"%PDF"})
    with zipfile.ZipFile(z) as zf:
        c = cs.check_zip_layout(zf.namelist(), cs.read_zip_texts(zf))
    assert c["status"] == "FAIL"
    for piece in ("code/README.md", "exactly one PDF", "link file"):
        assert piece in c["detail"]


def test_link_file_needs_url(tmp_path):
    z = make_zip(tmp_path / "[Group07].zip", extra={"video.txt": "no link here"})
    with zipfile.ZipFile(z) as zf:
        assert cs.check_zip_layout(zf.namelist(), cs.read_zip_texts(zf))["status"] == "FAIL"


def test_forbidden_files():
    ok = ["code/src/a.py", "code/reports/registry.csv", "code/src/cachetools.py"]
    assert cs.check_forbidden(ok)["status"] == "PASS"
    bad = cs.check_forbidden(ok + ["code/data/x.parquet", "code/cache/e.npy", "code/runs/a.csv", "other/registry.csv.bak.csv",
                                    "code/reports/myreports/registry.csv", "reports/registry.csv"])
    assert bad["status"] == "FAIL"
    for piece in ("x.parquet", "cache/e.npy", "runs/a.csv", "registry.csv.bak.csv",
                  "myreports/registry.csv", " reports/registry.csv"):
        assert piece in bad["detail"]


def test_forbidden_files_allows_only_errors_tables():
    ok = ["code/src/a.py", "code/reports/registry.csv", "code/reports/tables/errors_cm_emscad_s2_e5_dev.csv"]
    assert cs.check_forbidden(ok)["status"] == "PASS"
    bad = cs.check_forbidden(ok + ["code/reports/tables/main_dev.csv", "code/runs/errors_x.csv",
                                    "code/reports/errors_cm.csv", "code/reports/tables/sub/errors_cm.csv",
                                    "code/reports/tables/xerrors_cm.csv", "reports/tables/errors_cm.csv"])
    assert bad["status"] == "FAIL"
    for piece in ("tables/main_dev.csv", "runs/errors_x.csv", "reports/errors_cm.csv", "sub/errors_cm.csv",
                  "xerrors_cm.csv", " reports/tables/errors_cm.csv"):
        assert piece in bad["detail"]
    assert "errors_cm_emscad" not in bad["detail"]


def test_video_unverified_without_ffprobe(tmp_path, no_ffprobe):
    v = tmp_path / "v.mp4"
    v.write_bytes(b"x")
    assert cs.check_video(v)["status"] == "UNVERIFIED"
    assert cs.check_video(None)["status"] == "UNVERIFIED"
    assert cs.check_video(tmp_path / "missing.mp4")["status"] == "FAIL"


@pytest.mark.parametrize("seconds,status", [(1800.0, "PASS"), (1800.5, "FAIL"), (12.0, "PASS")])
def test_video_duration(tmp_path, monkeypatch, seconds, status):
    v = tmp_path / "v.mp4"
    v.write_bytes(b"x")
    monkeypatch.setattr(cs, "probe_duration", lambda _: seconds)
    assert cs.check_video(v)["status"] == status


def test_headings(tmp_path):
    assert cs.check_headings(cs.pdf_text(make_pdf(tmp_path / "a.pdf", GOOD_LINES)))["status"] == "PASS"
    lines = [x for x in GOOD_LINES if "Related" not in x and "Conclusion" not in x]
    c = cs.check_headings(cs.pdf_text(make_pdf(tmp_path / "b.pdf", lines)))
    assert c["status"] == "FAIL" and "Related Work" in c["detail"] and "Conclusion" in c["detail"]


def test_headings_numbering_styles():
    text = "1 Abstract\n2. Introduction\nB. Related Work\nProposed method\nExperimental setup\nresults and discussion\nConclusion\nReferences"
    assert cs.find_headings(text)[1] == []
    # từ xuất hiện giữa câu không tính là tiêu đề
    assert "Conclusion" in cs.find_headings("In conclusion we see\n")[1]


# Chuỗi giả được ghép lúc chạy để mã nguồn không chứa mẫu khớp regex của check_pii
# (nếu không, chính repo của nhóm sẽ FAIL khi đóng gói vào code/).
FAKE_PHONE = "09" + "12345678"
FAKE_EMAIL = "a.b+c" + "@" + "example.com"


@pytest.mark.parametrize("text,kinds", [
    (f"call {FAKE_PHONE} now", ["phone"]),
    ("call 09" + "1 234 5678", ["phone"]),
    ("call +84" + " 912 345 678", ["phone"]),
    ("call 09" + "12.345.678", ["phone"]),
    (f"mail {FAKE_EMAIL}", ["email"]),
    ("macro F1 0.912345678 and 0.8123", []),            # số thực, không phải SĐT
    (f"sha {FAKE_PHONE}abcdef", []),                    # dính chữ
    ("id 1234567890123", []),
    ("seed 42, 20 samples, F1 0.8123 ± 0.0041", []),
])
def test_pii_patterns(text, kinds):
    assert [k for k, _ in cs.find_pii(text)] == kinds


def test_pii_reports_masked_location(tmp_path):
    email = "hiep" + "@" + "example.com"
    c = cs.check_pii({"zip:code/README.md": f"contact {email}", "pdf:r.pdf": "clean"})
    assert c["status"] == "FAIL"
    assert "zip:code/README.md" in c["detail"] and email not in c["detail"]


def test_main_writes_json_and_exit_code(tmp_path, no_ffprobe):
    pdf = make_pdf(tmp_path / "r.pdf", GOOD_LINES)
    good = make_zip(tmp_path / "[Group07].zip", extra={"report.pdf": pdf.read_bytes()})
    out = tmp_path / "out" / "s.json"
    assert cs.main(["--zip", str(good), "--pdf", str(pdf), "--group-id", "07", "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["summary"] == {"pass": 5, "fail": 0, "unverified": 1}

    bad = make_zip(tmp_path / "[Group09].zip", extra={"report.pdf": pdf.read_bytes(), "code/data/t.parquet": b"x", "code/README.md": FAKE_PHONE})
    assert cs.main(["--zip", str(bad), "--pdf", str(pdf), "--group-id", "07", "--out", str(out)]) == 1
    statuses = {c["id"]: c["status"] for c in json.loads(out.read_text(encoding="utf-8"))["checks"]}
    assert statuses["zip_name"] == statuses["forbidden_files"] == statuses["pii"] == "FAIL"


def test_main_survives_corrupt_inputs(tmp_path, no_ffprobe):
    z = tmp_path / "[Group07].zip"
    z.write_bytes(b"not a zip")
    pdf = tmp_path / "r.pdf"
    pdf.write_bytes(b"not a pdf")
    out = tmp_path / "s.json"
    assert cs.main(["--zip", str(z), "--pdf", str(pdf), "--group-id", "07", "--out", str(out)]) == 1
    statuses = {c["id"]: c["status"] for c in json.loads(out.read_text(encoding="utf-8"))["checks"]}
    assert statuses["zip_layout"] == statuses["pdf_headings"] == "FAIL"


def test_unopenable_zip_still_reports_six_checks(tmp_path, no_ffprobe):
    z = tmp_path / "[Group07].zip"
    z.write_bytes(b"not a zip")
    checks = by_id(cs.run_checks(z, make_pdf(tmp_path / "r.pdf", GOOD_LINES), None, "07"))
    assert len(checks) == 6
    assert checks["zip_layout"]["status"] == checks["forbidden_files"]["status"] == checks["pii"]["status"] == "FAIL"


def test_corrupt_text_member_fails_without_crash(tmp_path, no_ffprobe):
    pdf = make_pdf(tmp_path / "r.pdf", GOOD_LINES)
    marker = "CORRUPT-ME-0000"
    z = make_zip(tmp_path / "[Group07].zip", extra={"report.pdf": pdf.read_bytes(), "code/notes.txt": marker})
    data = z.read_bytes()
    assert data.count(marker.encode()) == 1  # zip lưu không nén, nên sửa byte làm sai CRC
    z.write_bytes(data.replace(marker.encode(), b"CORRUPT-ME-1111"))
    checks = by_id(cs.run_checks(z, pdf, None, "07"))
    assert len(checks) == 6
    assert checks["zip_layout"]["status"] == checks["pii"]["status"] == "FAIL"
    assert "code/notes.txt" in checks["zip_layout"]["detail"]

    z2 = make_zip(tmp_path / "[Group08].zip", extra={"report.pdf": pdf.read_bytes(), "code/notes.txt": marker},
                  drop=("code/README.md",))
    z2.write_bytes(z2.read_bytes().replace(marker.encode(), b"CORRUPT-ME-1111"))
    detail = by_id(cs.run_checks(z2, pdf, None, "08"))["zip_layout"]["detail"]
    assert "code/notes.txt" in detail and "README" in detail  # lỗi bố cục không bị ghi đè


def test_corrupt_lzma_member_fails_without_crash(tmp_path, no_ffprobe):
    pdf = make_pdf(tmp_path / "r.pdf", GOOD_LINES)
    z = make_zip(tmp_path / "[Group07].zip", extra={"report.pdf": pdf.read_bytes()})
    with zipfile.ZipFile(z, "a") as zf:
        zf.writestr("code/notes.txt", "abc " * 200, compress_type=zipfile.ZIP_LZMA)
    with zipfile.ZipFile(z) as zf:
        info = zf.getinfo("code/notes.txt")
    data = bytearray(z.read_bytes())
    body = info.header_offset + 30 + len(info.filename)  # header cục bộ 30 byte, rồi tên file
    start, end = body + 9, body + info.compress_size  # giữ 9 byte thuộc tính LZMA, làm hỏng phần nén
    data[start:end] = b"\xff" * (end - start)
    z.write_bytes(bytes(data))
    checks = by_id(cs.run_checks(z, pdf, None, "07"))
    assert len(checks) == 6
    assert checks["zip_layout"]["status"] == checks["pii"]["status"] == "FAIL"
    assert "code/notes.txt" in checks["zip_layout"]["detail"]


def test_broken_utf8_member_name_fails_without_crash(tmp_path, no_ffprobe):
    pdf = make_pdf(tmp_path / "r.pdf", GOOD_LINES)
    z = make_zip(tmp_path / "[Group07].zip", extra={"report.pdf": pdf.read_bytes(), "code/é.txt": "x"})
    z.write_bytes(z.read_bytes().replace("é".encode("utf-8"), b"\xff\xfe"))  # cờ UTF-8 vẫn bật
    checks = by_id(cs.run_checks(z, pdf, None, "07"))
    assert len(checks) == 6
    assert checks["zip_layout"]["status"] == checks["forbidden_files"]["status"] == checks["pii"]["status"] == "FAIL"


@pytest.mark.parametrize("value", ["A", "Lan", "Minh"])
def test_mask_hides_short_strings_completely(value):
    assert cs._mask(value) == "*" * len(value)


@pytest.mark.parametrize("value,masked", [
    ("Hoang", "H***g"), ("Nguyen", "N****n"), ("abcdefgh", "a******h"),
    ("09" + "123456" + "78", "09******78"),
])
def test_mask_keeps_at_most_one_char_per_end_up_to_eight(value, masked):
    assert cs._mask(value) == masked


def test_valid_external_pdf_does_not_mask_different_packaged_pdf(tmp_path):
    supplied = make_pdf(tmp_path / "supplied.pdf", GOOD_LINES)
    packed = make_pdf(tmp_path / "packed.pdf", ["Abstract"])
    z = make_zip(tmp_path / "[Group07].zip", extra={"report.pdf": packed.read_bytes()})
    checks = by_id(cs.run_checks(z, supplied, None, "07"))
    assert checks["zip_layout"]["status"] == "FAIL"
    assert "differs from --pdf" in checks["zip_layout"]["detail"]


# Mẫu "người liên hệ: " (G-09): chỉ tên không che mới bị báo.
@pytest.mark.parametrize("text,kinds", [
    ("người liên hệ: " + "Nguyễn Văn A", ["contact"]),
    ("Người liên hệ:" + "Trần B", ["contact"]),
    ("người liên hệ: <XXX> [SEP] số lượng tuyển: 3", []),
    ("người liên hệ: [SEP] số lượng tuyển: 3", []),
    ("người liên hệ: \nsố lượng tuyển: 3", []),
    ("người liên hệ: ", []),
    ("người liên hệ: 09XXXXXX08", []),                     # SĐT đã che sẵn (53 lần trong dev ViReCAX)
    ('người liên hệ: ", "', []),                           # dấu nháy/dấu câu trong mã nguồn, không phải tên
    ("người liên hệ: \\nsố lượng", []),                    # `\n` ở dạng chữ trong mã nguồn
    ("người liên hệ: XXX", []),
    ("người liên hệ: ***", []),
    ("người liên hệ: value-10 [SEP] năm sinh:", []),       # dữ liệu tổng hợp của test
    ("| người liên hệ | contact_name |", []),              # tên cột trong README, không có dấu hai chấm
])
def test_pii_contact_name(text, kinds):
    assert [k for k, _ in cs.find_pii(text)] == kinds


def test_pii_contact_name_is_masked_in_detail():
    c = cs.check_pii({"zip:code/a.md": "người liên hệ: " + "Nguyễn Văn A"})
    assert c["status"] == "FAIL" and "contact" in c["detail"] and "Nguyễn" not in c["detail"]


def test_repository_text_files_pass_pii_gate():
    """Repo đóng gói như khi nộp không được tự FAIL `pii`: quét mọi file văn bản được Git theo dõi (#24)."""
    import subprocess
    root = SCRIPT.parents[1]
    try:
        names = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, text=True,
                               check=True).stdout.split("\0")
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a Git checkout")
    sources = {}
    for name in filter(None, names):
        f = root / name
        if f.suffix.lower() in cs.TEXT_SUFFIXES and f.is_file() and f.stat().st_size <= cs.MAX_TEXT_BYTES:
            sources[name] = f.read_text(encoding="utf-8", errors="replace")
    assert sources
    c = cs.check_pii(sources)
    assert c["status"] == "PASS", c["detail"]


def test_forbidden_weights_and_local_examples():
    ok = ["code/src/lab03/app/checkpoint.py", "code/docs/checkpoints.md", "code/reports/registry.csv"]
    assert cs.check_forbidden(ok)["status"] == "PASS"
    bad_names = ["code/checkpoints/virecax-distilbert-cnn-s0/head.pt", "code/x/model.safetensors", "code/w.bin",
                 "code/app_state/queue.json", "code/reports/examples_local/ex.md"]
    bad = cs.check_forbidden(ok + bad_names)
    assert bad["status"] == "FAIL"
    for name in bad_names:
        assert name in bad["detail"]
