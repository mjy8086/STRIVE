"""Command-line interface for change-proposition extraction and LCC scoring."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..backends import OpenAICompatibleBackend
from ..config import load_config
from .lcc import (
    ChangeProposition,
    ChangePropositionExtractor,
    bootstrap_lcc,
    compute_lcc,
)


def _read_reports(path: Path) -> list[tuple[str, str]]:
    reports: list[tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        reports.append((str(record["study_id"]), str(record["report"])))
    return reports


def _read_propositions(path: Path) -> dict[str, list[ChangeProposition]]:
    propositions: dict[str, list[ChangeProposition]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        study_id = str(record["study_id"])
        if study_id in propositions:
            raise ValueError(f"duplicate study_id={study_id} in {path}")
        propositions[study_id] = [
            ChangeProposition.model_validate(item) for item in record["propositions"]
        ]
    return propositions


def _build_extractor(config_path: Path) -> ChangePropositionExtractor:
    config = load_config(config_path)
    if config.evaluation is None:
        raise ValueError(
            "the configuration file needs an evaluation.lcc_extractor section"
        )
    settings = config.evaluation.lcc_extractor
    backend = OpenAICompatibleBackend.from_environment(
        model=settings.model,
        base_url_variable=settings.base_url_environment,
        api_key_variable=settings.api_key_environment,
        extra_body=settings.extra_body,
    )
    return ChangePropositionExtractor(
        backend,
        max_new_tokens=settings.max_new_tokens,
        max_new_tokens_limit=settings.max_new_tokens_limit,
    )


def _extract(args: argparse.Namespace) -> None:
    extractor = _build_extractor(args.config)
    reports = _read_reports(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for study_id, report in reports:
            propositions = extractor.extract(report)
            handle.write(
                json.dumps(
                    {
                        "study_id": study_id,
                        "propositions": [
                            proposition.model_dump() for proposition in propositions
                        ],
                    }
                )
                + "\n"
            )
            handle.flush()


def _score(args: argparse.Namespace) -> None:
    references = _read_propositions(args.references)
    predictions = _read_propositions(args.predictions)
    score = compute_lcc(references, predictions)
    report: dict = {
        "studies": score.studies,
        "reference_propositions": score.reference_propositions,
        "LCC-C": round(score.coarse, 4),
        "LCC-F": round(score.fine, 4),
        "fine_per_label": {
            label: round(value, 4) for label, value in score.fine_per_label.items()
        },
        "coarse_per_label": {
            label: round(value, 4) for label, value in score.coarse_per_label.items()
        },
        "omission_rate": round(score.omission_rate, 4),
    }
    if args.bootstrap > 0:
        baseline = _read_propositions(args.baseline) if args.baseline else None
        intervals = bootstrap_lcc(
            references,
            predictions,
            resamples=args.bootstrap,
            seed=args.seed,
            baseline=baseline,
        )
        report["bootstrap"] = {
            "resamples": args.bootstrap,
            "seed": args.seed,
            **{
                name: {
                    "estimate": round(interval.estimate, 4),
                    "ci95": [round(interval.lower, 4), round(interval.upper, 4)],
                }
                for name, interval in intervals.items()
            },
        }
    serialized = json.dumps(report, indent=2)
    if args.output is None:
        sys.stdout.write(serialized + "\n")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(serialized + "\n", encoding="utf-8")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="strive-lcc",
        description="Extract change propositions and score Longitudinal Change Concordance.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract = subparsers.add_parser(
        "extract", help="Convert reports into change propositions."
    )
    extract.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    extract.add_argument(
        "--input",
        type=Path,
        required=True,
        help="JSONL file with a study identifier and a report per line.",
    )
    extract.add_argument(
        "--output",
        type=Path,
        required=True,
        help="JSONL file receiving the extracted propositions.",
    )
    extract.set_defaults(handler=_extract)

    score = subparsers.add_parser("score", help="Score propositions against references.")
    score.add_argument("--references", type=Path, required=True)
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--output", type=Path, default=None)
    score.add_argument(
        "--bootstrap",
        type=int,
        default=0,
        help="Number of study-level bootstrap resamples for 95%% intervals (0 disables).",
    )
    score.add_argument("--seed", type=int, default=0, help="Bootstrap seed.")
    score.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Propositions of a second system for a paired bootstrap of the difference.",
    )
    score.set_defaults(handler=_score)
    return parser


def main() -> None:
    args = _parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
