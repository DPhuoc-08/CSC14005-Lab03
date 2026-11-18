"""Deterministic stratified initialization and shuffled stream batches (issue #3)."""
from __future__ import annotations

import argparse
import math
from numbers import Integral, Real
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from lab03 import contracts
from lab03.contracts import Stream


def make_stream(dataset: str, ids: Sequence[str], labels: Sequence[int], *, seed: int,
                init_frac: float = 0.2, n_batches: int) -> Stream:
    """Use floor(init_frac * N) stratified init ids, then shuffle and balance batches.

    No paper default for n_batches: the reproduction value depends on issue #7.
    Reproducibility requires identical input order and dependency versions.
    """
    if dataset not in contracts.DATASETS:
        raise ValueError("Unknown dataset")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if isinstance(n_batches, (bool, np.bool_)) or not isinstance(n_batches, Integral) or n_batches < 1:
        raise ValueError("n_batches must be a positive integer")
    if (isinstance(init_frac, (bool, np.bool_)) or not isinstance(init_frac, Real)
            or not math.isfinite(init_frac) or not 0 < init_frac < 1):
        raise ValueError("init_frac must be a finite number strictly between 0 and 1")
    ids, labels = list(ids), list(labels)
    if not ids or len(ids) != len(labels):
        raise ValueError("ids and labels must have the same nonzero length")
    if any(not isinstance(i, str) or not i.strip() or i != i.strip() for i in ids):
        raise ValueError("ids must be nonempty strings without surrounding whitespace")
    if len(set(ids)) != len(ids):
        raise ValueError("ids must be unique")
    if any(isinstance(y, (bool, np.bool_)) or not isinstance(y, Integral) or y < 0 for y in labels):
        raise ValueError("labels must be nonnegative integers")
    labels = [int(y) for y in labels]
    n_init = math.floor(init_frac * len(ids))
    n_stream = len(ids) - n_init
    _, counts = np.unique(labels, return_counts=True)
    n_classes = len(counts)
    if counts.min() < 2 or min(n_init, n_stream) < n_classes:
        raise ValueError("Stratification requires at least two rows per class and room for every class on both sides")
    if n_batches > n_stream:
        raise ValueError("n_batches exceeds the number of stream rows")

    init_indices, rest = train_test_split(np.arange(len(ids)), train_size=n_init,
                                          stratify=labels, random_state=int(seed))
    # Very rare classes can be rounded out by sklearn's proportional allocation.
    if any(len({labels[i] for i in indices}) != n_classes for indices in (init_indices, rest)):
        raise ValueError("Stratified rounding omitted a class; increase its support or change init_frac")
    rest = np.random.default_rng(int(seed)).permutation(rest)
    stream = Stream(dataset, int(seed), [ids[i] for i in init_indices],
                    [[ids[i] for i in batch] for batch in np.array_split(rest, int(n_batches))])
    stream.validate()
    covered = stream.init + [i for batch in stream.batches for i in batch]
    if len(covered) != len(ids) or set(covered) != set(ids):
        raise ValueError("Stream must cover each training id exactly once")
    return stream


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate streams from training ids and labels only")
    parser.add_argument("--dataset", choices=contracts.DATASETS, required=True)
    parser.add_argument("--n-batches", type=int, required=True,
                        help="Explicit batch count; reproduction value is pending issue #7")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args(argv)
    try:
        train = pd.read_parquet(contracts.data_path(args.dataset, "train"), columns=["id", "label"])
        streams = [make_stream(args.dataset, train["id"], train["label"], seed=seed,
                               n_batches=args.n_batches) for seed in args.seeds]
        # Finish validation of every requested seed before saving anything.
        for stream in streams:
            stream.save()
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Saved {len(streams)} streams for {args.dataset}.")


if __name__ == "__main__":
    main()
