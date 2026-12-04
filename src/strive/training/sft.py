"""Supervised fine-tuning of the clinical decision agents."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, get_peft_model
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from .data import SupervisedExample

IGNORE_INDEX = -100


@dataclass
class SFTSettings:
    base_checkpoint: Path
    output_dir: Path
    learning_rate: float = 1e-4
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 1
    max_steps: int = 3000
    eval_steps: int = 50
    warmup_steps: int = 100
    max_length: int = 2048
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    seed: int = 42


def _chat_messages(example: SupervisedExample) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": example.system_prompt},
        {"role": "user", "content": example.user_prompt},
    ]


def _vision_messages(
    example: SupervisedExample, image: Image.Image
) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": [{"type": "text", "text": example.system_prompt}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": example.user_prompt},
            ],
        },
    ]


class TextSupervisionDataset(Dataset):
    """Tokenized prompt/target pairs with the prompt masked out of the loss."""

    def __init__(
        self, examples: list[SupervisedExample], tokenizer: Any, max_length: int
    ):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        example = self.examples[index]
        prompt = self.tokenizer.apply_chat_template(
            _chat_messages(example), tokenize=False, add_generation_prompt=True
        )
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        completion_ids = self.tokenizer(
            example.completion + self.tokenizer.eos_token, add_special_tokens=False
        )["input_ids"]
        if len(prompt_ids) + len(completion_ids) > self.max_length:
            raise ValueError(
                "prompt and target exceed max_length; raise it so that the target "
                "is never truncated"
            )
        return {
            "input_ids": prompt_ids + completion_ids,
            "labels": [IGNORE_INDEX] * len(prompt_ids) + completion_ids,
        }


@dataclass
class TextCollator:
    pad_token_id: int

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        width = max(len(feature["input_ids"]) for feature in features)
        input_ids, labels, attention_mask = [], [], []
        for feature in features:
            padding = width - len(feature["input_ids"])
            input_ids.append(feature["input_ids"] + [self.pad_token_id] * padding)
            labels.append(feature["labels"] + [IGNORE_INDEX] * padding)
            attention_mask.append([1] * len(feature["input_ids"]) + [0] * padding)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


class VisionSupervisionDataset(Dataset):
    def __init__(self, examples: list[SupervisedExample]):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> SupervisedExample:
        return self.examples[index]


@dataclass
class VisionCollator:
    processor: Any
    max_length: int

    def __call__(self, examples: list[SupervisedExample]) -> dict[str, torch.Tensor]:
        tokenizer = self.processor.tokenizer
        texts, images, completion_lengths = [], [], []
        for example in examples:
            if example.image_path is None:
                raise ValueError("the Attribute Agent needs an image for every example")
            image = Image.open(example.image_path).convert("RGB")
            prompt = self.processor.apply_chat_template(
                _vision_messages(example, image),
                add_generation_prompt=True,
                tokenize=False,
            )
            completion = example.completion + tokenizer.eos_token
            texts.append(prompt + completion)
            images.append([image])
            completion_lengths.append(
                len(tokenizer(completion, add_special_tokens=False)["input_ids"])
            )
        batch = self.processor(
            text=texts,
            images=images,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        if batch["input_ids"].shape[-1] > self.max_length:
            raise ValueError(
                "prompt and target exceed max_length; raise it so that the target "
                "is never truncated"
            )
        labels = batch["input_ids"].clone()
        labels[batch["attention_mask"] == 0] = IGNORE_INDEX
        # Image placeholders expand, so the target is located from the row end.
        for row, completion_length in enumerate(completion_lengths):
            end = int(batch["attention_mask"][row].sum())
            labels[row, : end - completion_length] = IGNORE_INDEX
        batch["labels"] = labels
        return batch


def _lora_config(settings: SFTSettings) -> LoraConfig:
    return LoraConfig(
        r=settings.lora_rank,
        lora_alpha=settings.lora_alpha,
        lora_dropout=settings.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )


def _training_arguments(settings: SFTSettings) -> TrainingArguments:
    return TrainingArguments(
        output_dir=str(settings.output_dir),
        learning_rate=settings.learning_rate,
        per_device_train_batch_size=settings.per_device_train_batch_size,
        per_device_eval_batch_size=settings.per_device_train_batch_size,
        gradient_accumulation_steps=settings.gradient_accumulation_steps,
        max_steps=settings.max_steps,
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        warmup_steps=settings.warmup_steps,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=settings.eval_steps,
        eval_strategy="steps",
        eval_steps=settings.eval_steps,
        save_strategy="steps",
        save_steps=settings.eval_steps,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        remove_unused_columns=False,
        report_to=[],
        seed=settings.seed,
    )


def train_supervised(
    train_examples: list[SupervisedExample],
    validation_examples: list[SupervisedExample],
    settings: SFTSettings,
    vision: bool = False,
) -> Path:
    """Fine-tune one agent and keep the checkpoint with the best validation loss."""

    model = AutoModelForImageTextToText.from_pretrained(
        settings.base_checkpoint, torch_dtype=torch.bfloat16
    )
    model.config.use_cache = False
    model.enable_input_require_grads()
    model = get_peft_model(model, _lora_config(settings))

    processing_class = (
        AutoProcessor.from_pretrained(settings.base_checkpoint)
        if vision
        else AutoTokenizer.from_pretrained(settings.base_checkpoint)
    )
    tokenizer = processing_class.tokenizer if vision else processing_class
    # The target is the suffix of every row, so padding has to stay on the right.
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if vision:
        collator: Any = VisionCollator(processing_class, settings.max_length)
        train_dataset: Dataset = VisionSupervisionDataset(train_examples)
        eval_dataset: Dataset = VisionSupervisionDataset(validation_examples)
    else:
        collator = TextCollator(tokenizer.pad_token_id)
        train_dataset = TextSupervisionDataset(
            train_examples, tokenizer, settings.max_length
        )
        eval_dataset = TextSupervisionDataset(
            validation_examples, tokenizer, settings.max_length
        )

    trainer = Trainer(
        model=model,
        args=_training_arguments(settings),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        processing_class=processing_class,
    )
    trainer.train()
    # load_best_model_at_end restores the best validation checkpoint before saving.
    trainer.save_model()
    processing_class.save_pretrained(str(settings.output_dir))
    return settings.output_dir
