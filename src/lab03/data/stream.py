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
from lab03.data import manifest


def make_stream(dataset: str, ids: Sequence[str], labels: Sequence[int], *, seed: int,
                init_frac: float = 0.2, batch_size: int = 128) -> Stream:
    """Use stratified floor(init_frac * N) init, then full batches; discard the tail.

    Reproducibility requires identical input order and dependency versions.
    """
    if dataset not in contracts.DATASETS:
        raise ValueError("Unknown dataset")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, Integral) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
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

    init_indices, rest = train_test_split(np.arange(len(ids)), train_size=n_init,
                                          stratify=labels, random_state=int(seed))
    # Very rare classes can be rounded out by sklearn's proportional allocation.
    if any(len({labels[i] for i in indices}) != n_classes for indices in (init_indices, rest)):
        raise ValueError("Stratified rounding omitted a class; increase its support or change init_frac")
    rest = np.random.default_rng(int(seed)).permutation(rest)
    retained = n_stream // int(batch_size) * int(batch_size)
    stream = Stream(dataset, int(seed), [ids[i] for i in init_indices],
                    [[ids[i] for i in rest[start:start + int(batch_size)]]
                     for start in range(0, retained, int(batch_size))])
    stream.validate()
    covered = stream.init + [i for batch in stream.batches for i in batch]
    if (len(covered) != n_init + retained or len(set(covered)) != len(covered)
            or not set(covered).issubset(ids)):
        raise ValueError("Stream must contain the retained training ids exactly once")
    return stream


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate streams from training ids and labels only")
    parser.add_argument("--dataset", choices=contracts.DATASETS, required=True)
    parser.add_argument("--batch-size", type=int, default=128,
                        help="Rows per complete batch (default: 128); discard the remainder")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args(argv)
    try:
        train = pd.read_parquet(contracts.data_path(args.dataset, "train"), columns=["id", "label"])
        streams = [make_stream(args.dataset, train["id"], train["label"], seed=seed,
                               batch_size=args.batch_size) for seed in args.seeds]
        provenance = (manifest.for_stream(train, streams, args.batch_size)
                      if args.dataset == "virecax" else None)
        # Finish validation of every requested seed before saving anything.
        for stream in streams:
            stream.save()
            if provenance is not None:
                provenance["files"][f"streams/virecax_seed{stream.seed}.json"] = manifest.file_metadata(
                    contracts.stream_path(stream.dataset, stream.seed),
                    len(stream.init) + sum(map(len, stream.batches)))
        if provenance is not None:
            manifest.write(provenance)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Saved {len(streams)} streams for {args.dataset}.")


if __name__ == "__main__":
    main()
