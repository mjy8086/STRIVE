"""Progression-Aware GRPO for the Temporal Change Agent."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from datasets import Dataset
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from ..agents import TEMPORAL_MAX_NEW_TOKENS
from .data import ReinforcementExample
from .reward import temporal_reward


@dataclass
class GRPOSettings:
    base_checkpoint: Path
    adapter_checkpoint: Path
    output_dir: Path
    learning_rate: float = 1e-5
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 3
    max_steps: int = 1000
    eval_steps: int = 50
    num_generations: int = 6
    temperature: float = 1.0
    # KL anchor to the supervised policy the stage starts from.
    beta: float = 0.1
    # Samples are drawn under the budget the agent is given at inference time.
    max_completion_length: int = TEMPORAL_MAX_NEW_TOKENS
    seed: int = 42


def build_dataset(examples: list[ReinforcementExample]) -> Dataset:
    return Dataset.from_list(
        [
            {
                "prompt": [
                    {"role": "system", "content": example.system_prompt},
                    {"role": "user", "content": example.user_prompt},
                ],
                "target": json.dumps(
                    {
                        finding: state.value
                        for finding, state in example.target.items()
                    }
                ),
            }
            for example in examples
        ]
    )


def _grpo_config(settings: GRPOSettings) -> GRPOConfig:
    group_budget = (
        settings.per_device_train_batch_size * settings.gradient_accumulation_steps
    )
    if group_budget % settings.num_generations:
        raise ValueError(
            "per_device_train_batch_size times gradient_accumulation_steps must be "
            "a multiple of num_generations"
        )
    return GRPOConfig(
        output_dir=str(settings.output_dir),
        learning_rate=settings.learning_rate,
        per_device_train_batch_size=settings.per_device_train_batch_size,
        # Every evaluation prompt is scored over a complete group of samples.
        per_device_eval_batch_size=settings.num_generations,
        gradient_accumulation_steps=settings.gradient_accumulation_steps,
        max_steps=settings.max_steps,
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        bf16=True,
        gradient_checkpointing=True,
        num_generations=settings.num_generations,
        temperature=settings.temperature,
        beta=settings.beta,
        max_completion_length=settings.max_completion_length,
        logging_steps=settings.eval_steps,
        eval_strategy="steps",
        eval_steps=settings.eval_steps,
        save_strategy="steps",
        save_steps=settings.eval_steps,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_reward",
        greater_is_better=True,
        report_to=[],
        seed=settings.seed,
    )


def train_reinforcement(
    train_examples: list[ReinforcementExample],
    validation_examples: list[ReinforcementExample],
    settings: GRPOSettings,
) -> Path:
    """Post-train the supervised checkpoint and keep the best validation reward."""

    tokenizer = AutoTokenizer.from_pretrained(settings.base_checkpoint)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForImageTextToText.from_pretrained(
        settings.base_checkpoint, torch_dtype=torch.bfloat16
    )
    model.config.use_cache = False
    model = PeftModel.from_pretrained(
        model, settings.adapter_checkpoint, is_trainable=True
    )
    model.enable_input_require_grads()

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=temporal_reward,
        args=_grpo_config(settings),
        train_dataset=build_dataset(train_examples),
        eval_dataset=build_dataset(validation_examples),
        processing_class=tokenizer,
    )
    trainer.train()
    # load_best_model_at_end restores the best validation checkpoint before saving.
    trainer.save_model()
    tokenizer.save_pretrained(str(settings.output_dir))
    return settings.output_dir
