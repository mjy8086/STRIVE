"""Command-line interface for the supervised and reinforcement training stages."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..agents import TEMPORAL_MAX_NEW_TOKENS
from .data import (
    SupervisedExample,
    build_attribute_examples,
    build_diagnosis_examples,
    build_temporal_examples,
    build_temporal_reinforcement_examples,
)

AGENTS = ("diagnosis", "attribute", "temporal")


def _supervised_examples(
    agent: str, path: Path, augment: bool
) -> list[SupervisedExample]:
    if agent == "diagnosis":
        return build_diagnosis_examples(path)
    if agent == "attribute":
        return build_attribute_examples(path)
    return build_temporal_examples(path, augment=augment)


def _run_sft(args: argparse.Namespace) -> None:
    from .sft import SFTSettings, train_supervised

    settings = SFTSettings(
        base_checkpoint=args.base_checkpoint,
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=args.max_steps,
        eval_steps=args.eval_steps,
        max_length=args.max_length,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        seed=args.seed,
    )
    # The time-reversed copy is a training-only augmentation of the temporal pairs.
    train_supervised(
        _supervised_examples(args.agent, args.train, augment=True),
        _supervised_examples(args.agent, args.validation, augment=False),
        settings,
        vision=args.agent == "attribute",
    )


def _run_grpo(args: argparse.Namespace) -> None:
    from .grpo import GRPOSettings, train_reinforcement

    settings = GRPOSettings(
        base_checkpoint=args.base_checkpoint,
        adapter_checkpoint=args.adapter_checkpoint,
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=args.max_steps,
        eval_steps=args.eval_steps,
        num_generations=args.num_generations,
        temperature=args.temperature,
        beta=args.beta,
        max_completion_length=args.max_completion_length,
        seed=args.seed,
    )
    train_reinforcement(
        build_temporal_reinforcement_examples(args.train),
        build_temporal_reinforcement_examples(args.validation),
        settings,
    )


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="strive-train",
        description="Train the clinical decision agents of STRIVE.",
    )
    subparsers = parser.add_subparsers(dest="stage", required=True)

    sft = subparsers.add_parser("sft", help="Supervised fine-tuning of one agent.")
    _add_common_arguments(sft)
    sft.add_argument("--agent", choices=AGENTS, required=True)
    sft.add_argument("--learning-rate", type=float, default=1e-4)
    sft.add_argument("--gradient-accumulation-steps", type=int, default=1)
    sft.add_argument("--max-steps", type=int, default=3000)
    sft.add_argument("--max-length", type=int, default=2048)
    sft.add_argument("--lora-rank", type=int, default=16)
    sft.add_argument("--lora-alpha", type=int, default=32)
    sft.add_argument("--lora-dropout", type=float, default=0.05)
    sft.set_defaults(handler=_run_sft)

    grpo = subparsers.add_parser(
        "grpo", help="Progression-Aware GRPO for the Temporal Change Agent."
    )
    _add_common_arguments(grpo)
    grpo.add_argument("--adapter-checkpoint", type=Path, required=True)
    grpo.add_argument("--learning-rate", type=float, default=1e-5)
    grpo.add_argument("--gradient-accumulation-steps", type=int, default=3)
    grpo.add_argument("--max-steps", type=int, default=1000)
    grpo.add_argument("--num-generations", type=int, default=6)
    grpo.add_argument("--temperature", type=float, default=1.0)
    grpo.add_argument("--beta", type=float, default=0.1)
    grpo.add_argument(
        "--max-completion-length", type=int, default=TEMPORAL_MAX_NEW_TOKENS
    )
    grpo.set_defaults(handler=_run_grpo)
    return parser


def main() -> None:
    args = _parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
