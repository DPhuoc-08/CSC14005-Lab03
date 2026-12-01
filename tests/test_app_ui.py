"""Luồng giao diện #68 trên bản giả: chấm → hàng đợi/nhãn → cập nhật S2 → phiên bản/khôi phục.

Mọi tin là tổng hợp. Test logic không cần Gradio; test dựng trang bị bỏ qua nếu chưa cài requirements-app.txt.
"""
import csv
import re
from pathlib import Path

import pytest

from lab03.app import ui
from lab03.app.fake import CANDIDATE_F1, FakeAppService
from lab03.app.moderation import DEMO_POSTINGS, RAW_NAMES, Moderation, post_id_for, validate_posting
from lab03.data import virecax

POSTING = {"title": "Nhân viên bán hàng", "body": "Bán hàng tại cửa hàng, ca 8 tiếng."}


def _app(threshold=2):
    return Moderation.for_service(FakeAppService(threshold))


def _demo_app(threshold=2):
    """Bản giả đã nạp 8 tin minh họa; làm mới hàng đợi như UI làm sau mỗi thao tác."""
    app = _app(threshold)
    assert "Scored 8" in app.score_demo()
    app.queue_rows()
    return app


def test_form_layout_covers_every_field_once():
    names = [n for _, group, _ in ui.FORM_GROUPS for n in group]
    assert sorted(names) == sorted(RAW_NAMES) and len(names) == len(set(names))


def test_score_uses_training_template_and_reports_version():
    app = _app()
    msg, probs = app.score_posting({**POSTING, "phone": "  "})
    text = virecax.build_text(POSTING)  # K5: đúng chuỗi mà dữ liệu huấn luyện dùng
    queued = app.service.queue()
    assert [s.text for s in queued] == [text] and queued[0].post_id == post_id_for(text)
    assert set(probs) == {"CLEAN", "WARNING", "SEEDING"} and abs(sum(probs.values()) - 1) < 1e-6
    assert "scored by **v0**" in msg and "FAKE BACKEND" in app.banner()
    # Gửi lại cùng tin không tạo tin mới.
    app.score_posting(POSTING)
    assert len(app.service.queue()) == 1


@pytest.mark.parametrize("fields,match", [
    ({"title": "x"}, "mô tả \\(body\\) is required"),
    ({"title": "x", "body": "y", "min_salary": "9", "max_salary": "5"}, "min_salary"),
    ({"title": "x", "body": "y" * 10_001}, "longer than"),
    ({"title": "x", "body": "y", "label": "CLEAN"}, "Unknown fields"),
])
def test_invalid_form_is_rejected_before_scoring(fields, match):
    app = _app()
    msg, probs = app.score_posting(fields)
    assert msg.startswith("Error") and probs == {} and app.service.queue() == []
    with pytest.raises(ValueError, match=match):
        validate_posting(fields)


def test_text_salary_is_valid():
    assert validate_posting({"title": "x", "body": "y", "min_salary": "thỏa thuận", "max_salary": "5"})


def test_queue_label_update_and_rollback_flow():
    app = _app(threshold=2)
    assert "Scored 8" in app.score_demo()
    rows, msg = app.queue_rows()
    risks = [r[1] for r in rows]
    assert len(rows) == len(DEMO_POSTINGS) and risks == sorted(risks, reverse=True) and msg == ""
    first, second = app.queue_ids()[:2]
    detail, suggested = app.describe(first)
    assert first in detail and suggested in ("CLEAN", "WARNING", "SEEDING")

    assert "Batch progress 1 / 2" in app.label(first, suggested)
    assert "1 / 2" in app.status()
    msg = app.label(second, "SEEDING")
    assert "S2 update **accepted**" in msg and "v1" in app.status() and "0 / 2" in app.status()
    rows, restorable, _ = app.version_rows()
    assert [r[0] for r in rows] == ["v0", "v1"] and rows[1][3] == CANDIDATE_F1[0] and restorable == [0]
    assert len(app.queue_rows()[0]) == len(DEMO_POSTINGS) - 2

    assert "**v0**" in app.rollback("v0") and "v0" in app.status()
    kinds = [entry[2] for entry in app.log]
    assert "automatic" in kinds and kinds[-1] == "manual"  # khôi phục ghi riêng với quyết định S2
    assert app.log_rows()[0][1] == "rollback"


def test_relabel_does_not_count_twice():
    app = _demo_app(threshold=3)
    post = app.queue_ids()[0]
    assert "counted as a new label" in app.label(post, "CLEAN")
    app.queue_rows()
    # Tin đã gán nhãn rời hàng đợi nhưng vẫn chọn lại được để sửa (use case bước 4, #62).
    assert post not in app.queue_ids() and (f"{post} (labelled CLEAN)", post) in app.choices()
    detail, current = app.describe(post)
    assert "confirmed label **CLEAN**" in detail and current == "CLEAN"
    assert "same label as before" in app.label(post, "CLEAN") and app.pending == 1
    assert "replaced the previous label" in app.label(post, "WARNING") and app.pending == 1


def test_rejected_candidate_is_shown_and_not_restorable():
    app = _app(threshold=1)
    app.score_demo()
    for expected in ("accepted", "accepted", "rejected"):  # CANDIDATE_F1 = 0.64, 0.68, 0.62
        app.queue_rows()  # làm mới hàng đợi như sau mỗi thao tác trên UI
        assert f"S2 update **{expected}**" in app.label(app.queue_ids()[0], "WARNING")
    rows, restorable, _ = app.version_rows()
    assert rows[-1][1] == "rejected" and rows[-1][2] == "" and 3 not in restorable
    assert "version_not_restorable" in app.rollback(3)
    assert "unknown_version" in app.rollback(99)


def test_errors_are_shown_per_step():
    assert "unknown_post" in _app().label("missing", "CLEAN")
    app = _demo_app()
    post = app.queue_ids()[0]
    assert "invalid_label" in app.label(post, "SPAM")
    assert app.label(None, "CLEAN").startswith("Error")
    app.service.fail_next("label")
    assert "service_unavailable" in app.label(post, "CLEAN") and post in app.queue_ids()
    app.service.fail_next("queue")
    rows, msg = app.queue_rows()
    assert rows == [] and "service_unavailable" in msg
    app.service.fail_next("versions")
    assert "service_unavailable" in app.status()


def test_failed_update_can_be_retried():
    app = _demo_app(threshold=1)
    app.service.fail_next("maybe_update")
    assert "service_unavailable" in app.label(app.queue_ids()[0], "CLEAN")
    assert "v0" in app.status()
    assert "S2 update **accepted**" in app.update()


def test_csv_import(tmp_path):
    app = _app()
    good = tmp_path / "good.csv"
    good.write_text("post_id,title,body\nx-1,Tiêu đề,Mô tả một\nx-2,Tiêu đề,Mô tả hai\n", encoding="utf-8")
    assert "Scored 2" in app.score_csv(good)
    assert {"x-1", "x-2"} == {s.post_id for s in app.service.queue()}
    bad = tmp_path / "bad.csv"
    bad.write_text("title,body,label\na,b,CLEAN\n", encoding="utf-8")
    assert "unknown CSV columns label" in app.score_csv(bad)
    empty_body = tmp_path / "empty.csv"
    empty_body.write_text("title,body\na,\n", encoding="utf-8")
    assert "Nothing was scored" in app.score_csv(empty_body) and len(app.service.queue()) == 2
    clash = tmp_path / "clash.csv"
    clash.write_text("post_id,title,body\nx-1,Khác,Tin khác\n", encoding="utf-8")
    assert "duplicate_post" in app.score_csv(clash)
    assert app.score_csv(None).startswith("Error")


def test_launcher_modes(tmp_path):
    assert ui.create_service(fake=True, checkpoint=None, threshold=4).threshold == 4
    with pytest.raises(ui.LaunchError, match="needs --checkpoint"):
        ui.create_service(fake=False, checkpoint=None, threshold=None)
    with pytest.raises(ui.LaunchError, match="Checkpoint not found"):
        ui.create_service(fake=False, checkpoint=tmp_path / "missing.pt", threshold=None)
    with pytest.raises(ui.LaunchError, match="only for --fake"):
        ui.create_service(fake=False, checkpoint=tmp_path, threshold=4)


def test_launcher_without_backend_fails_clearly(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ui, "BACKEND_MODULE", "lab03.app.not_a_backend")
    with pytest.raises(SystemExit) as exit_info:
        ui.main(["--checkpoint", str(tmp_path)])
    assert exit_info.value.code == 2 and "not installed" in capsys.readouterr().err


def test_launcher_uses_backend_factory(tmp_path, monkeypatch):
    calls = []

    class Backend:
        @staticmethod
        def create_service(*, checkpoint: Path):
            calls.append(checkpoint)
            return FakeAppService()

    monkeypatch.setattr(ui.importlib, "import_module", lambda name: Backend)
    assert isinstance(ui.create_service(fake=False, checkpoint=tmp_path, threshold=None), FakeAppService)
    assert calls == [tmp_path]


def test_build_ui_smoke():
    pytest.importorskip("gradio", reason="gradio is not installed (requirements-app.txt)")
    demo = ui.build_ui(_app())
    assert demo.title == "ViReCAX moderation queue"


# ---------------------------------------------------------------- review #78 (Đạt 29/11, Hiệp 01/12)
def test_fields_empty_after_k5_normalisation_are_rejected(tmp_path):
    app = _app()
    msg, probs = app.score_posting({"title": "<b></b>", "body": "Apply now"})
    assert "empty after normalisation" in msg and probs == {} and app.service.queue() == []
    path = tmp_path / "empty.csv"
    path.write_text("title,body\n<b></b>,<i></i>\n🔥,Apply\n", encoding="utf-8")
    msg = app.score_csv(path)
    assert msg.startswith("Nothing was scored") and "row 1" in msg and "row 2" in msg
    assert app.service.queue() == []


@pytest.mark.parametrize("content,match", [
    ("title,title,body\nA,B,C\n", "duplicated CSV columns title"),
    ("title,body\nOriginal,Apply,discarded\n", "row\\(s\\) 1 do not have 2 cells"),
    ("title,body\nOnly title\n", "row\\(s\\) 1 do not have 2 cells"),
    ("", "empty"),
])
def test_malformed_csv_changes_nothing(tmp_path, content, match):
    app = _app()
    app.score_posting(POSTING)
    before = app.service.queue()
    path = tmp_path / "bad.csv"
    path.write_text(content, encoding="utf-8")
    msg = app.score_csv(path)
    assert msg.startswith("Error") and re.search(match, msg)
    assert app.service.queue() == before


def test_rescoring_a_labelled_post_reports_real_status(tmp_path):
    app = _app(threshold=5)
    app.score_posting(POSTING)
    app.queue_rows()
    app.label(app.queue_ids()[0], "CLEAN")
    msg, _ = app.score_posting(POSTING)
    assert "not queued again" in msg and "now in the queue" not in msg and app.service.queue() == []
    path = tmp_path / "again.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:  # mô tả mẫu có dấu phẩy: phải có ngoặc kép
        csv.writer(handle).writerows([["title", "body"], [POSTING["title"], POSTING["body"]], ["Mới", "Tin khác"]])
    assert "1 in the queue, 1 already labelled and not queued again." in app.score_csv(path)


def test_backend_errors_become_launch_errors(tmp_path, monkeypatch):
    class CheckpointError(RuntimeError):  # như lab03.app.checkpoint của #73
        pass

    class Backend:
        @staticmethod
        def create_service(*, checkpoint):
            raise CheckpointError("meta.json is missing")

    monkeypatch.setattr(ui.importlib, "import_module", lambda name: Backend)
    with pytest.raises(ui.LaunchError, match="meta.json is missing"):
        ui.create_service(fake=False, checkpoint=tmp_path, threshold=None)
