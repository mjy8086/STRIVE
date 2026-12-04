"""Command-line entry points that emit only the generated reports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import load_config
from .factory import build_batch_runner, build_pipeline
from .schemas import StudyRequest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="strive",
        description="Generate one longitudinal chest X-ray report with STRIVE.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to the configuration file.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Study-pair request file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Final report path. If omitted, the report is printed to stdout.",
    )
    parser.add_argument(
        "--state",
        type=Path,
        default=None,
        help="Optional path for the Structured Clinical State the report was written from.",
    )
    return parser


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main() -> None:
    args = _parser().parse_args()
    request = StudyRequest.model_validate_json(args.input.read_text(encoding="utf-8"))
    result = build_pipeline(load_config(args.config)).run(request)
    if args.state is not None:
        _write(args.state, result.state.model_dump_json(indent=2) + "\n")
    if args.output is None:
        sys.stdout.write(result.report + "\n")
        return
    _write(args.output, result.report + "\n")


def _batch_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="strive-batch",
        description="Generate longitudinal chest X-ray reports for a set of study pairs.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to the configuration file.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="JSONL file with one study-pair request per line.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="JSONL file receiving one study identifier and report per line.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append to an existing output file and skip the studies it already contains.",
    )
    return parser


def _read_requests(path: Path) -> list[StudyRequest]:
    requests = [
        StudyRequest.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    identifiers = [request.current.study_id for request in requests]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("the request file contains duplicate current study identifiers")
    return requests


def _completed_studies(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return {
        str(json.loads(line)["study_id"])
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def batch_main() -> None:
    args = _batch_parser().parse_args()
    requests = _read_requests(args.input)
    if args.resume:
        completed = _completed_studies(args.output)
        requests = [
            request
            for request in requests
            if request.current.study_id not in completed
        ]
    if not requests:
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    runner = build_batch_runner(load_config(args.config))
    with args.output.open("a" if args.resume else "w", encoding="utf-8") as handle:
        for request, result in zip(requests, runner.run(requests), strict=True):
            handle.write(
                json.dumps(
                    {
                        "study_id": request.current.study_id,
                        "report": result.report,
                    }
                )
                + "\n"
            )
            handle.flush()


if __name__ == "__main__":
    main()
