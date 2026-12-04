"""Configuration loading with relative-path resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class LocalModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_checkpoint: Path
    adapter_checkpoint: Path | None = None
    dtype: str = "bfloat16"
    device_map: str = "auto"


class ChatModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1)
    base_url_environment: str = Field(min_length=1)
    api_key_environment: str = Field(min_length=1)
    extra_body: dict[str, Any] = Field(default_factory=dict)


class LCCExtractorConfig(ChatModelConfig):
    max_new_tokens: int = Field(gt=0, default=1024)
    max_new_tokens_limit: int = Field(gt=0, default=4096)


class EvaluationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lcc_extractor: LCCExtractorConfig


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    diagnosis_agent: LocalModelConfig
    attribute_agent: LocalModelConfig
    temporal_change_agent: LocalModelConfig
    writer_and_validator: ChatModelConfig


class ResourceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expert_evidence: Path
    base_drafts: Path
    retrieval_corpus: Path


class ValidationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chexbert_url_environment: str = Field(min_length=1)
    chexbert_timeout_seconds: int = Field(gt=0, default=600)
    removal_threshold: float = Field(ge=0.0, le=1.0, default=0.3)


class RetrievalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    top_k: int = Field(gt=0, default=3)


class STRIVEConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_root: Path
    models: ModelConfig
    resources: ResourceConfig
    validation: ValidationConfig
    retrieval: RetrievalConfig
    evaluation: EvaluationConfig | None = None

    @field_validator("project_root")
    @classmethod
    def validate_root(cls, value: Path) -> Path:
        return value.resolve()


def load_config(path: Path) -> STRIVEConfig:
    config_path = path.resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError("configuration root must be a mapping")

    root_value = Path(raw.get("project_root", ".."))
    project_root = (
        root_value
        if root_value.is_absolute()
        else (config_path.parent / root_value).resolve()
    )
    raw["project_root"] = project_root

    def resolve(value: str | Path) -> Path:
        candidate = Path(value)
        return (
            candidate
            if candidate.is_absolute()
            else (project_root / candidate).resolve()
        )

    for model_name in (
        "diagnosis_agent",
        "attribute_agent",
        "temporal_change_agent",
    ):
        model = raw["models"][model_name]
        model["base_checkpoint"] = resolve(model["base_checkpoint"])
        if model.get("adapter_checkpoint"):
            model["adapter_checkpoint"] = resolve(model["adapter_checkpoint"])
    for resource_name in (
        "expert_evidence",
        "base_drafts",
        "retrieval_corpus",
    ):
        raw["resources"][resource_name] = resolve(raw["resources"][resource_name])
    return STRIVEConfig.model_validate(raw)
