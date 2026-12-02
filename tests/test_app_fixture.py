"""Fixture 127 -> 128 nhãn của #69 (bàn giao #25), chạy trên bản giả #66: không cần mô hình hay dữ liệu."""
import json

import pytest

from lab03.app import fixture
from lab03.app.fake import CANDIDATE_F1, FakeAppService
from lab03.app.moderation import DEMO_POSTINGS
from lab03.app.service import DEFAULT_THRESHOLD


def test_synthetic_rows_are_distinct_and_from_demo_templates():
    rows = fixture.synthetic_rows(130)
    assert len({r["post_id"] for r in rows}) == 130
    assert len({r["title"] for r in rows}) == 130
    titles = {d["title"] for d in DEMO_POSTINGS}
    assert all(r["title"].rsplit(" (mẫu", 1)[0] in titles for r in rows)


def test_preload_stops_one_label_before_the_batch():
    s = FakeAppService(DEFAULT_THRESHOLD)
    report = fixture.preload(s)
    assert (report.labelled, report.pending, report.threshold) == (127, 127, 128)
    assert not report.ready_for_update
    assert (report.duplicate_same, report.duplicate_changed) == ("unchanged", "replaced")
    assert report.next_post_id == "fixture-127"
    assert [v.version for v in s.versions()] == [0]  # chưa có lần cập nhật nào
    assert {p.post_id for p in s.queue()} == {"fixture-127", "fixture-128"}


def test_next_label_triggers_the_update_by_itself():
    s = FakeAppService(DEFAULT_THRESHOLD)
    result = fixture.complete_batch(s, fixture.preload(s))
    (new,) = result["new_versions"]
    assert new["version"] == 1 and new["n_labels_used"] == 128
    assert new["accepted"] and new["f1_dev"] == CANDIDATE_F1[0]  # bản giả: lần 1 được nhận
    assert result["served_version"] == 1 and "accepted" in result["message"]


def test_rerun_is_idempotent_before_the_update_and_refused_after():
    s = FakeAppService(8)
    first = fixture.preload(s)
    again = fixture.preload(s)
    assert again.pending == first.pending == 7 and again.notes
    fixture.complete_batch(s, again)
    queue, versions = s.queue(), s.versions()
    with pytest.raises(fixture.FixtureError, match="already used"):
        fixture.preload(s)
    assert (s.queue(), s.versions()) == (queue, versions)  # bị từ chối thì không ghi gì


def test_label_count_must_leave_room_for_the_live_label():
    with pytest.raises(ValueError):
        fixture.preload(FakeAppService(8), 8)


def test_complete_batch_refuses_when_the_next_label_is_not_the_last():
    s = FakeAppService(8)
    with pytest.raises(fixture.FixtureError, match="does not complete"):
        fixture.complete_batch(s, fixture.preload(s, 3))
    assert [v.version for v in s.versions()] == [0]


def test_cli_rejects_short_preload_with_an_update_run(capsys):
    assert fixture.main(["--fake", "--labels", "5"]) == 1
    assert "would not complete the batch" in capsys.readouterr().err


def test_cli_fake_runs_the_whole_scenario(tmp_path, capsys):
    out = tmp_path / "fixture.json"
    assert fixture.main(["--fake", "--measure", "3", "--json", str(out)]) == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["backend"].startswith("fake")
    assert result["preload"]["pending"] == 127
    assert result["update"]["served_version"] == 1
    assert result["c3_scoring"]["n_posts"] == 3


def test_cli_real_mode_without_backend_or_checkpoint_fails_cleanly(tmp_path, capsys):
    assert fixture.main(["--checkpoint", str(tmp_path / "missing")]) == 2
    assert "Checkpoint not found" in capsys.readouterr().err
