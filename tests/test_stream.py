"""Synthetic verification of stream membership, ordering, validation and CLI."""
from collections import Counter
import random

import numpy as np
import pandas as pd
import pytest

from lab03.contracts import Stream
from lab03.data import stream as module
from lab03.data.stream import make_stream


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ratio_stratification_coverage_and_roundtrip(stream_training, tmp_path, seed):
    ids, labels = stream_training
    original_ids, original_labels = ids[:], labels[:]
    s = make_stream("virecax", ids, labels, seed=seed, batch_size=12)
    assert len(s.init) == 20
    mapping = dict(zip(ids, labels))
    assert Counter(mapping[i] for i in s.init) == {0: 12, 1: 6, 2: 2}
    flat = s.init + [i for batch in s.batches for i in batch]
    assert len(flat) == len(set(flat)) == 92
    assert set(flat).issubset(ids) and len(set(ids) - set(flat)) == 8
    assert len(s.batches) == 80 // 12
    assert sum(map(len, s.batches)) == 72
    sizes = list(map(len, s.batches))
    assert set(sizes) == {12}
    seen = set(s.init)
    for batch in s.batches:
        assert seen.isdisjoint(batch)
        seen.update(batch)
    assert s == make_stream("virecax", ids, labels, seed=seed, batch_size=12)
    assert Stream.load(s.save(tmp_path / f"seed{seed}.json")) == s
    assert (ids, labels) == (original_ids, original_labels)


def test_seeds_change_membership_and_order_without_global_rng(stream_training):
    ids, labels = stream_training
    np.random.seed(791)
    random.seed(791)
    numpy_state = np.random.get_state()
    python_state = random.getstate()
    streams = [make_stream("virecax", ids, labels, seed=s, batch_size=16) for s in (0, 1, 2)]
    assert len({tuple(s.init) for s in streams}) == 3
    assert len({tuple(i for b in s.batches for i in b) for s in streams}) == 3
    after = np.random.get_state()
    assert numpy_state[0] == after[0] and np.array_equal(numpy_state[1], after[1])
    assert numpy_state[2:] == after[2:]
    assert random.getstate() == python_state


def test_floor_rounding_custom_fraction_and_batch_boundaries(stream_training):
    ids, labels = stream_training
    # N=103: floor(20.6)=20, never round up the initialization.
    ids = ids + ["extra-0", "extra-1", "extra-2"]
    labels = labels + [0, 1, 2]
    s = make_stream("virecax", ids, labels, seed=0, batch_size=1)
    assert len(s.init) == 20 and all(len(b) == 1 for b in s.batches)
    s = make_stream("virecax", ids, labels, seed=0, init_frac=0.3, batch_size=73)
    assert len(s.init) == 30 and len(s.batches[0]) == 73


@pytest.mark.parametrize("kwargs,match", [
    ({"dataset": "unknown"}, "dataset"),
    ({"seed": -1}, "seed"), ({"seed": 2**32}, "seed"),
    ({"seed": True}, "seed"), ({"seed": 0.5}, "seed"),
    ({"batch_size": 0}, "batch_size"), ({"batch_size": -1}, "batch_size"),
    ({"batch_size": True}, "batch_size"), ({"batch_size": 2.5}, "batch_size"),
    ({"init_frac": 0}, "init_frac"), ({"init_frac": 1}, "init_frac"),
    ({"init_frac": float("nan")}, "init_frac"),
    ({"init_frac": float("inf")}, "init_frac"), ({"init_frac": True}, "init_frac"),
])
def test_invalid_parameters(stream_training, kwargs, match):
    ids, labels = stream_training
    args = dict(dataset="virecax", ids=ids, labels=labels, seed=0, batch_size=16)
    with pytest.raises(ValueError, match=match):
        make_stream(**(args | kwargs))


@pytest.mark.parametrize("ids,labels,match", [
    ([], [], "nonzero length"), (["a"], [], "same nonzero length"),
    (["a"] * 10, [0] * 10, "unique"),
    (["", "b"], [0, 0], "nonempty"), ([None, "b"], [0, 0], "nonempty"),
    ([1, "b"], [0, 0], "nonempty"), ([" a", "b"], [0, 0], "whitespace"),
    (["a", "b"], [-1, 0], "nonnegative integers"),
    (["a", "b"], [0.0, 0], "nonnegative integers"),
    (["a", "b"], [True, 0], "nonnegative integers"),
    (["a", "b"], [None, 0], "nonnegative integers"),
    (["a", "b"], ["0", 0], "nonnegative integers"),
    ([str(i) for i in range(10)], [0] * 9 + [1], "Stratification"),
    ([str(i) for i in range(6)], [0, 0, 1, 1, 2, 2], "Stratification"),
    ([str(i) for i in range(100)], [0] * 98 + [1] * 2, "rounding omitted"),
])
def test_invalid_training_data(ids, labels, match):
    with pytest.raises(ValueError, match=match):
        make_stream("virecax", ids, labels, seed=0, batch_size=73)


def test_default_batch_size_allows_zero_complete_batches(stream_training):
    ids, labels = stream_training
    result = make_stream("virecax", ids, labels, seed=0)
    assert len(result.init) == 20 and result.batches == []


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_synthetic_paper_dimensions(seed):
    ids = [f"invented-{i}" for i in range(8437)]
    result = make_stream("virecax", ids, [i % 3 for i in range(8437)], seed=seed)
    assert len(result.init) == 1687
    assert len(result.batches) == 52
    assert all(len(batch) == 128 for batch in result.batches)
    flat = result.init + sum(result.batches, [])
    assert len(flat) == len(set(flat)) == 8437 - 94
    assert len(set(ids) - set(flat)) == 94


def test_cli_seeds_and_reproducible_files(data_roots, stream_training, monkeypatch, capsys):
    data, streams = data_roots
    ids, labels = stream_training
    (data / "virecax").mkdir(parents=True)
    path = data / "virecax/train.parquet"
    pd.DataFrame({"id": ids, "label": labels}).to_parquet(path, index=False)
    read_parquet = pd.read_parquet
    reads = []

    def read_train_only(path_arg, **kwargs):
        reads.append(path_arg)
        assert path_arg == path and kwargs == {"columns": ["id", "label"]}
        return read_parquet(path_arg, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", read_train_only)
    argv = ["--dataset", "virecax", "--batch-size", "12", "--seeds", "0", "1", "2"]
    module.main(argv)
    assert len(reads) == 1
    assert {p.name for p in streams.iterdir()} == {f"virecax_seed{s}.json" for s in (0, 1, 2)}
    before = {p.name: p.read_bytes() for p in streams.iterdir()}
    module.main(["--dataset", "virecax", "--batch-size", "12"])  # Default seeds are 0,1,2.
    assert before == {p.name: p.read_bytes() for p in streams.iterdir()}
    for seed in (0, 1, 2):
        assert Stream.load(streams / f"virecax_seed{seed}.json") == make_stream(
            "virecax", ids, labels, seed=seed, batch_size=12)
    with pytest.raises(SystemExit) as exc:
        module.main(["--dataset", "virecax", "--batch-size", "12", "--seeds", "3", "-1"])
    assert exc.value.code == 2 and "seed must" in capsys.readouterr().err
    assert not (streams / "virecax_seed3.json").exists()
