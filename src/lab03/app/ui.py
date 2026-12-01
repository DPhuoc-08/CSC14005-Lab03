"""Giao diện Gradio và launcher cục bộ của app kiểm duyệt (issue #68).

    python -m lab03.app.ui --fake [--threshold 4]       # bản giả #66, có nhãn FAKE trên mọi trang
    python -m lab03.app.ui --checkpoint PATH            # backend thật #67 với checkpoint v0 của #73

Logic nằm ở `moderation.py`; file này chỉ dựng bố cục và nối sự kiện. Gradio chỉ được import khi dựng UI,
nên test và môi trường Kaggle không cần cài nó (`requirements-app.txt`). Không dùng
`from __future__ import annotations`: Gradio đọc chú thích kiểu `gr.SelectData` của hàm xử lý sự kiện.
"""
import argparse
import importlib
from pathlib import Path
from typing import Callable

from lab03.app.moderation import CAPTIONS, LOG_COLUMNS, QUEUE_COLUMNS, REQUIRED_FIELDS, VERSION_COLUMNS, Moderation
from lab03.app.service import DEFAULT_THRESHOLD, LABELS, AppService

BACKEND_MODULE = "lab03.app.backend"  # #67 cung cấp create_service(checkpoint=Path) -> AppService
FORM_GROUPS = (  # bố cục form; mỗi trường ViReCAX xuất hiện đúng một lần
    ("Posting", ("title", "job_type", "body"), True),
    ("Requirements", ("experience", "education", "certification", "gender", "birth_year", "age",
                      "min_age", "max_age"), False),
    ("Offer", ("benefit", "salary_type", "min_salary", "max_salary", "contact_type", "vacancy"), False),
    ("Company and contact", ("company_name", "location", "phone", "contact_name"), False),
)


CSS = ".fake-banner { background: #fff3cd; color: #664d03; border: 2px solid #ffda6a; padding: 8px 12px; }"


class LaunchError(RuntimeError):
    """Lỗi cấu hình khi khởi động; launcher in ra rồi thoát mã 2."""


def create_service(*, fake: bool, checkpoint: str | Path | None, threshold: int | None) -> AppService:
    """Chọn backend. Chế độ thật không bao giờ âm thầm rơi về bản giả."""
    if fake:
        from lab03.app.fake import FakeAppService
        return FakeAppService(DEFAULT_THRESHOLD if threshold is None else threshold)
    if threshold is not None:
        raise LaunchError("--threshold is only for --fake; the real backend uses the S2 batch of "
                          f"{DEFAULT_THRESHOLD} labels")
    if checkpoint is None:
        raise LaunchError("Real mode needs --checkpoint PATH (the v0 checkpoint from #73). "
                          "Use --fake to try the interface without a model.")
    path = Path(checkpoint)
    if not path.exists():
        raise LaunchError(f"Checkpoint not found: {path}. Build it with the #73 command or pass the right path.")
    try:
        backend = importlib.import_module(BACKEND_MODULE)
    except ModuleNotFoundError as error:
        if error.name != BACKEND_MODULE:
            raise
        raise LaunchError(f"The real backend ({BACKEND_MODULE}, #67) is not installed in this checkout. "
                          "Use --fake until it is merged.") from None
    try:
        return backend.create_service(checkpoint=path)
    except (RuntimeError, OSError, ValueError) as error:  # gồm CheckpointError của #73 (RuntimeError)
        raise LaunchError(f"Cannot start the real backend: {error}") from error


def build_ui(moderation: Moderation):
    import gradio as gr

    def _queue_update(rows_msg=None):
        rows, msg = rows_msg or moderation.queue_rows()
        return (gr.update(value=rows), gr.update(choices=moderation.choices(), value=None), msg)

    def _versions_update():
        rows, restorable, msg = moderation.version_rows()
        return (gr.update(value=rows), gr.update(choices=[f"v{v}" for v in restorable], value=None),
                gr.update(value=moderation.log_rows()), msg)

    with gr.Blocks(title="ViReCAX moderation queue", css=CSS) as demo:
        gr.Markdown("## ViReCAX moderation queue\nScore new job postings, confirm labels in risk order, "
                    "and let every batch of confirmed labels update the model (S2) after a dev check.")
        gr.Markdown(moderation.banner(), elem_classes=["fake-banner"] if moderation.is_fake else None)
        status = gr.Markdown(moderation.status())

        with gr.Tabs():
            with gr.Tab("1. Score"):
                inputs: dict[str, gr.Textbox] = {}
                for title, names, is_open in FORM_GROUPS:
                    with gr.Accordion(title, open=is_open):
                        for name in names:
                            required = " (required)" if name in REQUIRED_FIELDS else ""
                            inputs[name] = gr.Textbox(label=f"{CAPTIONS[name]} · {name}{required}",
                                                      lines=5 if name == "body" else 1)
                score_btn = gr.Button("Score posting", variant="primary")
                score_msg = gr.Markdown()
                probs = gr.Label(label="Class probabilities", num_top_classes=3)
                with gr.Accordion("Score many postings", open=False):
                    gr.Markdown("CSV with the ViReCAX raw field names as columns (title, body, …) and an "
                                "optional post_id column. Every row goes through the same field template.")
                    csv_file = gr.File(label="CSV file", file_types=[".csv"], type="filepath")
                    with gr.Row():
                        csv_btn = gr.Button("Score CSV")
                        demo_btn = gr.Button("Load 8 synthetic demo postings")
                    batch_msg = gr.Markdown()

            with gr.Tab("2. Queue and labels"):
                queue_msg = gr.Markdown()
                queue_table = gr.Dataframe(headers=list(QUEUE_COLUMNS), interactive=False, wrap=True,
                                           label="Postings without a confirmed label, highest risk first")
                with gr.Row():
                    post = gr.Dropdown(label="Posting", choices=[], interactive=True)
                    label = gr.Radio(list(LABELS), label="Confirmed label")
                detail = gr.Markdown()
                with gr.Row():
                    save_btn = gr.Button("Save label", variant="primary")
                    refresh_q = gr.Button("Refresh queue")
                label_msg = gr.Markdown()

            with gr.Tab("3. Versions"):
                versions_msg = gr.Markdown()
                versions_table = gr.Dataframe(headers=list(VERSION_COLUMNS), interactive=False,
                                              label="Versions (dev Macro F1; rejected candidates are never served)")
                with gr.Row():
                    target = gr.Dropdown(label="Restore accepted version", choices=[], interactive=True)
                    rollback_btn = gr.Button("Roll back (manual)")
                    update_btn = gr.Button("Run S2 update")
                action_msg = gr.Markdown()
                log_table = gr.Dataframe(headers=list(LOG_COLUMNS), interactive=False,
                                         label="Action log (automatic S2 decisions and manual rollbacks)")

        queue_outputs = [queue_table, post, queue_msg]
        version_outputs = [versions_table, target, log_table, versions_msg]
        everything = [status, *queue_outputs, *version_outputs]

        def refresh_all():
            return (moderation.status(), *_queue_update(), *_versions_update())

        def after(fn: Callable[..., object]):
            """Bọc một thao tác: trả kết quả của nó rồi làm mới trạng thái, hàng đợi, phiên bản."""
            def run(*args):
                result = fn(*args)
                result = result if isinstance(result, tuple) else (result,)
                return (*result, *refresh_all())
            return run

        fields = list(inputs)
        score_btn.click(after(lambda *values: moderation.score_posting(dict(zip(fields, values)))),
                        inputs=[inputs[f] for f in fields], outputs=[score_msg, probs, *everything], api_name="score")
        csv_btn.click(after(moderation.score_csv), inputs=csv_file, outputs=[batch_msg, *everything],
                      api_name="score_csv")
        demo_btn.click(after(moderation.score_demo), outputs=[batch_msg, *everything], api_name="load_demo")

        def select_row(evt: gr.SelectData):  # bấm một dòng của bảng = chọn tin đó
            ids = moderation.queue_ids()
            post_id = ids[evt.index[0]] if ids and evt.index and evt.index[0] < len(ids) else None
            return gr.update(value=post_id)

        queue_table.select(select_row, outputs=post, api_name=False)
        post.change(moderation.describe, inputs=post, outputs=[detail, label], api_name="describe")
        save_btn.click(after(moderation.label), inputs=[post, label], outputs=[label_msg, *everything],
                       api_name="label")
        refresh_q.click(refresh_all, outputs=everything, api_name="refresh")
        rollback_btn.click(after(moderation.rollback), inputs=target, outputs=[action_msg, *everything],
                           api_name="rollback")
        update_btn.click(after(moderation.update), outputs=[action_msg, *everything], api_name="update")
        demo.load(refresh_all, outputs=everything, api_name=False)
    return demo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local moderation app for ViReCAX (issue #68).")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fake", action="store_true", help="use the deterministic fake backend (#66)")
    mode.add_argument("--checkpoint", type=Path, help="v0 checkpoint for the real backend (#73, #67)")
    parser.add_argument("--threshold", type=int, help=f"batch size for --fake (default {DEFAULT_THRESHOLD})")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args(argv)
    try:
        service = create_service(fake=args.fake, checkpoint=args.checkpoint, threshold=args.threshold)
    except (LaunchError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")
    moderation = Moderation.for_service(service)
    print(f"Starting moderation app ({'FAKE backend' if moderation.is_fake else 'real backend'}, "
          f"batch {service.threshold}) on http://{args.host}:{args.port}")
    build_ui(moderation).launch(server_name=args.host, server_port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
