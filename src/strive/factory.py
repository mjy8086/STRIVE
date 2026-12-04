"""Construct the STRIVE pipeline from configuration."""

from __future__ import annotations

from typing import Any

from .agents import AttributeAgent, DiagnosisAgent, TemporalChangeAgent, Writer
from .backends import (
    OpenAICompatibleBackend,
    TransformersTextBackend,
    TransformersVisionBackend,
)
from .batch import BatchRunner
from .config import STRIVEConfig
from .graph import STRIVEPipeline
from .resources import FileResourceProvider
from .validation import CheXbertHTTPLabeler, ValidationAgent


def _build_components(config: STRIVEConfig) -> dict[str, Any]:
    diagnosis_backend = TransformersTextBackend(
        base_checkpoint=config.models.diagnosis_agent.base_checkpoint,
        adapter_checkpoint=config.models.diagnosis_agent.adapter_checkpoint,
        dtype=config.models.diagnosis_agent.dtype,
        device_map=config.models.diagnosis_agent.device_map,
    )
    attribute_backend = TransformersVisionBackend(
        base_checkpoint=config.models.attribute_agent.base_checkpoint,
        adapter_checkpoint=config.models.attribute_agent.adapter_checkpoint,
        dtype=config.models.attribute_agent.dtype,
        device_map=config.models.attribute_agent.device_map,
    )
    temporal_backend = TransformersTextBackend(
        base_checkpoint=config.models.temporal_change_agent.base_checkpoint,
        adapter_checkpoint=config.models.temporal_change_agent.adapter_checkpoint,
        dtype=config.models.temporal_change_agent.dtype,
        device_map=config.models.temporal_change_agent.device_map,
    )
    chat_config = config.models.writer_and_validator
    chat_backend = OpenAICompatibleBackend.from_environment(
        model=chat_config.model,
        base_url_variable=chat_config.base_url_environment,
        api_key_variable=chat_config.api_key_environment,
        extra_body=chat_config.extra_body,
    )
    labeler = CheXbertHTTPLabeler.from_environment(
        config.validation.chexbert_url_environment,
        timeout_seconds=config.validation.chexbert_timeout_seconds,
    )
    resources = FileResourceProvider(
        project_root=config.project_root,
        expert_evidence_path=config.resources.expert_evidence,
        base_drafts_path=config.resources.base_drafts,
        retrieval_corpus_path=config.resources.retrieval_corpus,
        top_k=config.retrieval.top_k,
    )
    return {
        "diagnosis_agent": DiagnosisAgent(diagnosis_backend),
        "attribute_agent": AttributeAgent(attribute_backend),
        "temporal_change_agent": TemporalChangeAgent(temporal_backend),
        "writer": Writer(chat_backend),
        "validation_agent": ValidationAgent(
            backend=chat_backend,
            labeler=labeler,
            removal_threshold=config.validation.removal_threshold,
        ),
        "resources": resources,
    }


def build_pipeline(config: STRIVEConfig) -> STRIVEPipeline:
    return STRIVEPipeline(**_build_components(config))


def build_batch_runner(config: STRIVEConfig) -> BatchRunner:
    return BatchRunner(**_build_components(config))
