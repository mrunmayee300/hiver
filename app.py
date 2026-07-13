"""
Email AI Suggested Response System — main entrypoint.

Usage:
  python app.py                  # start API server
  python app.py --bootstrap      # generate dataset + build index, then exit
  python app.py --validate 50    # run validation on N held-out emails
  python app.py --demo           # one-shot generate + evaluate demo
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import get_settings
from logging_utils import setup_logging

logger = setup_logging("app")


def cmd_bootstrap(rebuild_index: bool = False) -> None:
    from api.service import get_service

    service = get_service()
    service.initialize(rebuild_index=rebuild_index)
    logger.info("Bootstrap complete")


def cmd_demo() -> None:
    from api.service import get_service

    service = get_service()
    service.initialize()
    subject = "Refund request for order #55221"
    body = (
        "Hi,\n\nI was charged twice for order #55221 ($99). "
        "Please refund the duplicate charge and confirm when it will appear.\n\nThanks"
    )
    result = service.generate(
        subject=subject,
        body=body,
        top_k=5,
        response_style="empathetic",
        intent_hint="request_refund",
        evaluate=True,
        reference_reply=(
            "Hi,\n\nI've confirmed a duplicate charge on order #55221 and processed a $99 refund. "
            "Please allow 5–7 business days for it to appear. Reply if it hasn't posted after 7 days.\n\n"
            "Best regards"
        ),
    )
    print(json.dumps(result, indent=2, default=str))


def cmd_validate(n: int, skip_judge: bool) -> None:
    from api.service import get_service

    service = get_service()
    service.initialize()
    summary = service.run_validation(n_samples=n, skip_judge=skip_judge)
    print(json.dumps(summary, indent=2, default=str))


def cmd_serve() -> None:
    import uvicorn

    from api.app_factory import create_app

    settings = get_settings()
    app = create_app()
    uvicorn.run(
        app,
        host=settings.api_host,
        port=settings.api_port,
        log_level=settings.log_level.lower(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Email AI Suggested Response System")
    parser.add_argument("--bootstrap", action="store_true", help="Build dataset + index")
    parser.add_argument("--rebuild-index", action="store_true", help="Force rebuild FAISS index")
    parser.add_argument("--demo", action="store_true", help="Run one-shot demo")
    parser.add_argument(
        "--validate",
        type=int,
        nargs="?",
        const=200,
        default=None,
        help="Run validation on N emails (default 200)",
    )
    parser.add_argument(
        "--skip-judge",
        action="store_true",
        help="Skip LLM judge during validation (faster)",
    )
    args = parser.parse_args()

    if args.bootstrap:
        cmd_bootstrap(rebuild_index=args.rebuild_index)
        return
    if args.demo:
        cmd_demo()
        return
    if args.validate is not None:
        cmd_validate(n=args.validate, skip_judge=args.skip_judge)
        return
    cmd_serve()


if __name__ == "__main__":
    main()
