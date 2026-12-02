"""Fixture tổng hợp cho kiểm thử đầu cuối và demo video (issue #69 bước 1, bàn giao cho #25).

    python -m lab03.app.fixture --fake                       # chạy trọn kịch bản trên bản giả #66 (kiểm nhanh)
    python -m lab03.app.fixture --checkpoint PATH            # nạp sẵn 127 nhãn vào app_state/ của backend thật
    python -m lab03.app.ui --checkpoint PATH                 # rồi mở UI: gán nhãn thứ 128 là thấy cập nhật S2
    python -m lab03.app.fixture --checkpoint PATH --through-update --measure 50   # chạy hết, không cần UI, đo C3

Mọi tin là TỔNG HỢP: biến thể của `moderation.DEMO_POSTINGS`, không lấy từ ViReCAX, EMSCAD hay tin thật, nên
quay màn hình được (#25). Nhãn cũng là nhãn tổng hợp theo mẫu tin, không phải nhãn thật. Không đọc nhãn test.

Tin được chấm qua `Moderation.score_rows`, tức đúng đường của nút "Score" trên UI (`build_text`, K5), và nhãn
được gán qua `AppService.label`. Ngoài 127 nhãn, fixture tạo sẵn hai ca nhãn trùng của `docs/app_e2e_test.md`
bước 3b: gán lại cùng nhãn (`unchanged`) và đổi nhãn (`replaced`); cả hai không làm tăng số nhãn chờ.

Với backend thật, trạng thái nằm trong `app_state/` nên UI mở sau đó thấy ngay 127 / 128. Chạy lại fixture
trên cùng trạng thái không đổi gì (nhãn trùng → `unchanged`). Nếu nhãn đã được dùng cho một lần cập nhật thì
fixture dừng và báo, vì khi đó không còn đúng ca 127 → 128; xóa thư mục trạng thái để làm lại.

Nhánh nhận hay từ chối: bản giả tất định (lần cập nhật 1 và 2 được nhận, lần 3 bị từ chối, `fake.CANDIDATE_F1`).
Với backend thật, nhánh phụ thuộc mô hình; ghi đúng nhánh quan sát được (`docs/app_e2e_test.md` bước 4).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

from lab03.app.moderation import DEMO_POSTINGS, Moderation, post_id_for
from lab03.app.service import DEFAULT_THRESHOLD, AppService, Post
from lab03.data import virecax

# Nhãn tổng hợp theo mẫu tin (chỉ số trong DEMO_POSTINGS). Chỉ để demo luồng, không phải nhãn thật.
TEMPLATE_LABELS = ("CLEAN", "WARNING", "CLEAN", "WARNING", "CLEAN", "SEEDING", "CLEAN", "SEEDING")
PREFIX = "fixture-"
SPARE = 2  # số tin để lại trong hàng đợi: tin thứ 128 gán trực tiếp trên UI, và một tin dự phòng


class FixtureError(RuntimeError):
    """Trạng thái hiện có không còn dựng được ca 127 → 128 (nhãn đã được dùng cho một lần cập nhật)."""


@dataclass
class PreloadReport:
    scored: int
    labelled: int
    pending: int
    threshold: int
    ready_for_update: bool
    duplicate_same: str            # trạng thái khi gán lại cùng nhãn (mong đợi `unchanged`)
    duplicate_changed: str         # trạng thái khi đổi nhãn (mong đợi `replaced`)
    next_post_id: str              # tin nên gán nhãn tiếp theo (thứ `threshold`) trên UI
    served_version: int
    notes: list[str] = field(default_factory=list)


def synthetic_rows(n: int) -> list[dict[str, str]]:
    """`n` tin tổng hợp khác nhau theo schema ViReCAX, `post_id` = `fixture-000`, `fixture-001`, ..."""
    rows = []
    for i in range(n):
        row = dict(DEMO_POSTINGS[i % len(DEMO_POSTINGS)])
        row["title"] = f"{row['title']} (mẫu {i:03d})"  # mỗi tin một văn bản riêng, nên một id riêng
        row["post_id"] = f"{PREFIX}{i:03d}"
        rows.append(row)
    return rows


def synthetic_label(i: int) -> str:
    return TEMPLATE_LABELS[i % len(TEMPLATE_LABELS)]


def _other_label(label: str) -> str:
    return "SEEDING" if label != "SEEDING" else "WARNING"


def preload(service: AppService, n_labels: int | None = None) -> PreloadReport:
    """Chấm `n_labels + SPARE` tin tổng hợp, gán `n_labels` nhãn (mặc định `threshold - 1`) và hai ca nhãn trùng.

    Không gọi `maybe_update`: lần cập nhật phải do nhãn thứ `threshold` kích hoạt (bước 3c).
    """
    threshold = service.threshold
    n = threshold - 1 if n_labels is None else n_labels
    if not 2 <= n < threshold:
        raise ValueError(f"n_labels must be in [2, {threshold - 1}] so that the next label completes the batch")
    # Kiểm trước khi chấm hay gán nhãn, để lần bị từ chối không ghi gì vào trạng thái của backend.
    updated = [v.version for v in service.versions() if v.version > 0]
    if updated:
        raise FixtureError(f"Labels were already used by an update (versions {updated} exist). "
                           "Delete the app state directory to rebuild the 127 -> 128 case.")
    moderation = Moderation.for_service(service)
    message = moderation.score_rows(synthetic_rows(n + SPARE), "fixture")
    if not message.startswith("Scored"):
        raise FixtureError(f"Scoring the synthetic postings failed: {message}")

    receipts = []
    for i in range(n):
        receipts.append(service.label(f"{PREFIX}{i:03d}", synthetic_label(i)))
    # Bước 3b: cùng tin, cùng nhãn → unchanged; cùng tin, nhãn khác rồi trả lại → replaced (không thêm mẫu).
    same = service.label(f"{PREFIX}000", synthetic_label(0))
    first = f"{PREFIX}001"
    changed = service.label(first, _other_label(synthetic_label(1)))
    last = service.label(first, synthetic_label(1))

    if last.pending != n or last.ready_for_update:
        raise FixtureError(f"Expected {n} pending labels after the fixture, found {last.pending}: some labels were "
                           "already used by an update. Delete the app state directory to rebuild the 127 -> 128 case.")
    if same.status != "unchanged" or changed.status != "replaced":
        raise FixtureError(f"Duplicate-label cases gave {same.status!r} and {changed.status!r}, "
                           "expected 'unchanged' and 'replaced'")
    served = next(v.version for v in service.versions() if v.served)
    notes = [f"{sum(r.status == 'unchanged' for r in receipts)} of {n} labels were already present (rerun)"] \
        if any(r.status == "unchanged" for r in receipts) else []
    return PreloadReport(n + SPARE, n, last.pending, threshold, last.ready_for_update, same.status,
                         changed.status, f"{PREFIX}{n:03d}", served, notes)


def complete_batch(service: AppService, report: PreloadReport) -> dict:
    """Bước 3c và 4 không cần UI: gán nhãn thứ `threshold` qua `Moderation.label`, như nút "Save label".

    `Moderation.label` tự gọi `maybe_update` khi đủ lô, nên đây cũng là cách UI kích hoạt cập nhật.
    """
    if report.pending + 1 != report.threshold:
        raise FixtureError(f"{report.pending} pending labels: the next label does not complete the batch of "
                           f"{report.threshold}, so no update would run. Preload threshold - 1 labels.")
    moderation = Moderation.for_service(service)
    before = [v.version for v in service.versions()]
    t0 = time.perf_counter()
    message = moderation.label(report.next_post_id, synthetic_label(int(report.next_post_id[len(PREFIX):])))
    seconds = time.perf_counter() - t0
    after = service.versions()
    new = [v for v in after if v.version not in before]
    return {"message": message, "label_and_update_sec": round(seconds, 3),
            "new_versions": [asdict(v) for v in new],
            "served_version": next(v.version for v in after if v.served)}


def measure_scoring(service: AppService, n: int) -> dict:
    """C3: độ trễ chấm MỘT tin ngoài cache, đo từng tin (n tin tổng hợp mới, chưa từng chấm)."""
    latencies = []
    for row in synthetic_rows(n):
        row = dict(row)
        row.pop("post_id")
        row["title"] = row["title"].replace("(mẫu", "(đo độ trễ")  # văn bản mới: không trùng tin đã chấm
        text = virecax.build_text(row)
        t0 = time.perf_counter()
        service.score([Post(post_id_for(text), text)])
        latencies.append((time.perf_counter() - t0) * 1000.0)
    ordered = sorted(latencies)
    p95 = ordered[min(len(ordered) - 1, max(0, round(0.95 * len(ordered)) - 1))]
    return {"n_posts": n, "p50_ms": round(statistics.median(latencies), 1), "p95_ms": round(p95, 1),
            "first_ms": round(latencies[0], 1), "note": "first call includes lazy loading of the encoder"}


def peak_rss_mb() -> float | None:
    """RAM đỉnh của tiến trình (MB) nếu đọc được: Linux/macOS qua `resource`, Windows cần `psutil`."""
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(peak / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0), 1)
    except ImportError:
        pass
    try:
        import psutil
        info = psutil.Process().memory_info()
        return round(getattr(info, "peak_wset", info.rss) / (1024.0 * 1024.0), 1)
    except ImportError:
        return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fake", action="store_true", help="run the whole scenario on the fake backend (#66)")
    mode.add_argument("--checkpoint", type=Path, help="v0 checkpoint of #73; preloads app_state/ of the real backend")
    parser.add_argument("--labels", type=int, help=f"labels to preload (default threshold - 1 = {DEFAULT_THRESHOLD - 1})")
    parser.add_argument("--through-update", action="store_true",
                        help="also confirm the next label, which triggers the S2 update (implied by --fake)")
    parser.add_argument("--measure", type=int, default=0, metavar="N",
                        help="C3: also score N new out-of-cache postings one by one and report p50/p95 latency")
    parser.add_argument("--json", type=Path, help="write the result to this JSON file")
    args = parser.parse_args(argv)

    from lab03.app.ui import LaunchError, create_service  # same backend selection as the UI launcher

    t0 = time.perf_counter()
    try:
        service = create_service(fake=args.fake, checkpoint=args.checkpoint, threshold=None)
    except LaunchError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    result: dict = {"backend": "fake (synthetic numbers, not results)" if args.fake else "real",
                    "checkpoint": str(args.checkpoint) if args.checkpoint else None,
                    # C3: thời gian dựng service (nạp checkpoint, cache, dev, trạng thái), chưa gồm dựng UI Gradio
                    "backend_startup_sec": round(time.perf_counter() - t0, 3)}
    through_update = args.fake or args.through_update
    if through_update and args.labels is not None and args.labels != service.threshold - 1:
        print(f"Error: --labels {args.labels} with an update run: the next label would not complete the batch of "
              f"{service.threshold}. Use --labels only without --through-update (and without --fake).",
              file=sys.stderr)
        return 1
    try:
        report = preload(service, args.labels)
    except (FixtureError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    result["preload"] = asdict(report)
    if through_update:
        result["update"] = complete_batch(service, report)
    if args.measure:
        result["c3_scoring"] = measure_scoring(service, args.measure)
    result["peak_rss_mb"] = peak_rss_mb()

    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    if not through_update:
        print(f"\nNext: python -m lab03.app.ui --checkpoint {args.checkpoint}  ->  label `{report.next_post_id}` "
              f"to complete the batch ({report.pending} / {report.threshold}).", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
