"""#69, registry row L-O5-accepted: feed the first stream batches to the real app backend, then roll back and restart.

The output holds numbers only (no posting text). Only train and dev are used; test labels are never opened.

    PYTHONPATH=src python scripts/app_stream_batches.py --checkpoint CKPT --state-dir DIR --out run.json
    PYTHONPATH=src python scripts/app_stream_batches.py --checkpoint CKPT --state-dir DIR --out run.json --restart
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Sequence

from lab03 import contracts
from lab03.app.service import LABELS, AppService, Post
from lab03.strategies.common import dev_macro_f1, rows

N_BATCHES = 3  # fixed before the run: no extra batch, no reordering, no selection of posts


def feed(service: AppService, train, batches: Sequence[Sequence[str]]) -> list[dict]:
    """Score, label and update one batch at a time; `post_id` is the stream position, so id order is stream order."""
    if [v.version for v in service.versions()] != [0]:
        raise SystemExit("The app state already has updates; start from an empty state directory.")
    position, updates = 0, []
    for k, ids in enumerate(batches, start=1):
        if len(ids) != service.threshold:
            raise SystemExit(f"Batch {k} has {len(ids)} posts, the backend updates at {service.threshold}.")
        texts, labels = rows(train, ids)
        post_ids = [f"s{position + i:04d}" for i in range(len(ids))]
        position += len(ids)
        service.score([Post(p, t) for p, t in zip(post_ids, texts)])
        for p, y in zip(post_ids, labels):
            service.label(p, LABELS[y])
        updates.append({"batch": k, **service.maybe_update().to_dict()})
        updates[-1].pop("reason")
    return updates


def versions(service: AppService) -> list[dict]:
    return [v.to_dict() for v in service.versions()]


def run(service: AppService, train, batches, recompute: Callable[[], float] | None = None) -> dict:
    """The batches, then (only if some update was accepted) a rollback to v0."""
    result: dict = {"updates": feed(service, train, batches), "versions_after_updates": versions(service)}
    served = next(v for v in service.versions() if v.served)
    if recompute:
        result["served_before_rollback"] = {"version": served.version, "logged_f1_dev": served.f1_dev,
                                            "recomputed_f1_dev": recompute()}
    if served.version == 0:
        result["rollback"] = "not run: all updates rejected, no older accepted version"
    else:
        target = service.rollback(0)
        result["rollback"] = {"from": served.version, "to": target.version, "logged_f1_dev": target.f1_dev}
        if recompute:
            result["rollback"]["recomputed_f1_dev"] = recompute()
    result["versions_final"] = versions(service)
    return result


def restart(service: AppService, previous: dict, recompute: Callable[[], float] | None = None) -> dict:
    """Compare a reopened backend with the versions saved at the end of `run`."""
    now = versions(service)
    served = next(v for v in now if v["served"])
    out = {"versions_match": now == previous["versions_final"], "served_version": served["version"],
           "logged_f1_dev": served["f1_dev"]}
    if recompute:
        out["recomputed_f1_dev"] = recompute()
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--restart", action="store_true", help="second process: check the state saved by the first")
    args = parser.parse_args(argv)

    from lab03.app.backend import create_service

    service = create_service(args.checkpoint, state_dir=args.state_dir)

    def recompute() -> float:  # dev Macro F1 of the weights that are loaded right now
        return float(dev_macro_f1(service._learner.predict_proba(service._dev_texts), service._dev_y))

    if args.restart:
        result = json.loads(args.out.read_text(encoding="utf-8"))
        result["restart"] = restart(service, result, recompute)
    else:
        splits = contracts.Splits.load("virecax")
        stream = contracts.Stream.load(contracts.stream_path("virecax", 0))
        result = run(service, splits.train, stream.batches[:N_BATCHES], recompute)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
