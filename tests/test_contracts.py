import numpy as np
import pandas as pd
import pytest
import yaml

from lab03.contracts import Learner, RunLogger, Splits, Stream, VERSIONS_COLUMNS, run_id
from lab03.strategies import REGISTRY, register


class UniformLearner:
    """Learner tối thiểu để kiểm tra hợp đồng."""

    def __init__(self, n_classes):
        self.n_classes = n_classes
        self.steps = 0

    def fit(self, texts, labels, epochs=1):
        self.steps += epochs

    def predict_proba(self, texts):
        return np.full((len(texts), self.n_classes), 1 / self.n_classes)

    def snapshot(self):
        return {"steps": self.steps}

    def restore(self, state):
        self.steps = state["steps"]


def test_learner_protocol():
    assert isinstance(UniformLearner(3), Learner)


def test_splits_validate(toy_splits):
    toy_splits.validate()
    assert toy_splits.n_classes == 3


def test_splits_reject_test_labels(toy_splits):
    toy_splits.test["label"] = 0
    with pytest.raises(ValueError, match="test must not contain labels"):
        toy_splits.validate()


def test_stream_roundtrip(tmp_path):
    s = Stream("virecax", 0, init=["a", "b"], batches=[["c"], ["d", "e"]])
    path = s.save(tmp_path / "s.json")
    assert Stream.load(path) == s


@pytest.mark.parametrize("batches", [[["a"]], [["c", "c"]], [[]]])
def test_stream_rejects_overlap_and_empty(batches):
    with pytest.raises(ValueError):
        Stream("virecax", 0, init=["a", "b"], batches=batches).validate()


def test_run_id_deterministic():
    cfg = {"dataset": "virecax", "strategy": "s1", "learner": "dummy", "lr": 2e-5}
    assert run_id(cfg, 0) == run_id(dict(reversed(list(cfg.items()))), 0)
    assert run_id(cfg, 0) != run_id({**cfg, "lr": 3e-5}, 0)
    assert run_id(cfg, 0).startswith("virecax-s1-s0-")


def test_run_logger_writes_contract_files(tmp_path):
    cfg = {"dataset": "emscad", "strategy": "s2", "learner": "dummy"}
    log = RunLogger(cfg, seed=1, root=tmp_path)
    log.log_version(0, 100, True, 0.5, 1.2)
    log.save_probs("test", 0, np.full((3, 2), 0.5))
    versions = pd.read_csv(log.dir / "versions.csv")
    assert tuple(versions.columns) == VERSIONS_COLUMNS and len(versions) == 1
    assert yaml.safe_load((log.dir / "config.yaml").read_text())["seed"] == 1
    assert np.load(log.dir / "probs" / "test_v0.npy").shape == (3, 2)
    with pytest.raises(ValueError):
        log.save_probs("train", 0, np.zeros((1, 2)))
    with pytest.raises(FileExistsError):
        RunLogger(cfg, seed=1, root=tmp_path)


def test_register_rejects_duplicates():
    @register("_tmp_test_strategy")
    def _fn(*args):
        pass

    with pytest.raises(ValueError):
        register("_tmp_test_strategy")(_fn)
    REGISTRY.pop("_tmp_test_strategy")
