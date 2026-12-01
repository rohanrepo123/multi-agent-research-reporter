"""CLI entry point; import graph.build_graph for a future UI/API."""
import argparse
import logging
from pathlib import Path
import sys

from graph import build_graph
from reporting import save_markdown, save_pdf
from state import initial_state

logger = logging.getLogger(__name__)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Multi-Agent Research & Report Generator")
    parser.add_argument("topic", nargs="?", help="Research topic; prompts when omitted")
    parser.add_argument("-o", "--output", type=Path, help="Save Markdown report")
    parser.add_argument("--pdf", type=Path, help="Also export a text-first PDF")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing existing report files")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # Do not enable HTTP debug logging, which can include sensitive request metadata.
    for name in ("httpx", "httpcore", "openai"):
        logging.getLogger(name).setLevel(logging.WARNING)
    try:
        paths = [p.resolve() for p in (args.output, args.pdf) if p]
        if len(set(paths)) != len(paths):
            raise ValueError("Markdown and PDF destinations must be different.")
        for path in paths:
            if path.exists() and not args.overwrite:
                raise FileExistsError("Output already exists; use a new path or --overwrite.")
        topic = args.topic if args.topic is not None else input("Research topic: ")
        state = initial_state(topic)
        from config import Settings

        settings = Settings()
        graph = build_graph(settings)
        result = graph.invoke(state, config={"recursion_limit": 40})
        report = result["final_report"]
        if not report:
            raise RuntimeError("Workflow completed without a report.")
        if args.output:
            save_markdown(report, args.output, overwrite=args.overwrite)
        if args.pdf:
            save_pdf(report, args.pdf, overwrite=args.overwrite)
        print(report)
        return 0
    except KeyboardInterrupt:
        logger.error("Research cancelled.")
        return 130
    except (EOFError, ValueError, FileExistsError) as exc:
        # Validation errors may contain inputs; never dump their repr or API secrets.
        logger.error("Invalid input/configuration or existing output (%s). Check topic, .env, and output paths.", type(exc).__name__)
        return 2
    except Exception as exc:
        logger.error("Research failed (%s). Check provider access, network connectivity, and limits.", type(exc).__name__)
        return 1


if __name__ == "__main__":
    sys.exit(main())
