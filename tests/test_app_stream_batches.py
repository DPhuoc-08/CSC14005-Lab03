"""scripts/app_stream_batches.py (#69) on the fake backend: no model, no real data."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from lab03.app.fake import FakeAppService

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "app_stream_batches.py"
spec = importlib.util.spec_from_file_location("app_stream_batches", SCRIPT)
sb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sb)

TRAIN = pd.DataFrame({"id": list("abcdef"), "text": [f"synthetic {c}" for c in "abcdef"], "label": [0, 1, 2, 0, 1, 2]})
BATCHES = [["f", "e"], ["d", "c"], ["b", "a"]]


def test_runs_three_batches_then_rolls_back_to_v0_and_survives_reopen():
    service = FakeAppService(threshold=2)
    result = sb.run(service, TRAIN, BATCHES)
    assert [u["status"] for u in result["updates"]] == ["accepted", "accepted", "rejected"]
    assert result["rollback"]["from"] == 2 and result["rollback"]["to"] == 0
    assert [v["version"] for v in result["versions_final"] if v["served"]] == [0]
    assert sb.restart(service, result)["versions_match"]
    assert "synthetic" not in str(result)  # numbers only, no posting text


def test_refuses_a_state_with_updates_and_a_wrong_batch_size():
    service = FakeAppService(threshold=2)
    sb.run(service, TRAIN, BATCHES[:1])
    with pytest.raises(SystemExit):
        sb.feed(service, TRAIN, BATCHES[:1])
    with pytest.raises(SystemExit):
        sb.feed(FakeAppService(threshold=3), TRAIN, BATCHES[:1])
