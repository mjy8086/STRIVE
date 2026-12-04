"""Clinical decision agents and the state-grounded Writer."""

from __future__ import annotations

from typing import Generic, TypeVar

from .backends import TextGenerationBackend, VisionGenerationBackend
from .constants import DISEASE_FINDINGS
from .parsing import (
    normalize_report,
    parse_attribute_response,
    parse_diagnosis_response,
    parse_temporal_response,
)
from .prompts import (
    ATTRIBUTE_SYSTEM_PROMPT,
    DIAGNOSIS_SYSTEM_PROMPT,
    TEMPORAL_SYSTEM_PROMPT,
    WRITER_SYSTEM_PROMPT,
    build_attribute_user,
    build_diagnosis_user,
    build_temporal_user,
    build_writer_user,
)
from .schemas import (
    AttributeCharacterization,
    ChangeState,
    DiagnosisState,
    StructuredClinicalState,
    StudyEvidence,
    StudyRequest,
)

# Set above the longest response each agent can produce.
DIAGNOSIS_MAX_NEW_TOKENS = 512
ATTRIBUTE_MAX_NEW_TOKENS = 24
TEMPORAL_MAX_NEW_TOKENS = 512
REPORT_MAX_NEW_TOKENS = 512

Backend = TypeVar("Backend")


class AdaptedAgent(Generic[Backend]):
    """Agent backed by a locally adapted checkpoint that can free its weights."""

    def __init__(self, backend: Backend):
        self.backend = backend

    def release(self) -> None:
        release = getattr(self.backend, "release", None)
        if release is not None:
            release()


class DiagnosisAgent(AdaptedAgent[TextGenerationBackend]):
    def predict(self, evidence: StudyEvidence) -> dict[str, DiagnosisState]:
        response = self.backend.generate(
            DIAGNOSIS_SYSTEM_PROMPT,
            build_diagnosis_user(evidence),
            max_new_tokens=DIAGNOSIS_MAX_NEW_TOKENS,
        )
        return parse_diagnosis_response(response)


class AttributeAgent(AdaptedAgent[VisionGenerationBackend]):
    def predict(
        self,
        evidence: StudyEvidence,
        diagnosis: dict[str, DiagnosisState],
    ) -> dict[str, AttributeCharacterization]:
        """One query per positive finding; a finding the agent declines to modify is left bare."""

        attributes: dict[str, AttributeCharacterization] = {}
        for finding in DISEASE_FINDINGS:
            if diagnosis[finding] != DiagnosisState.POS:
                continue
            response = self.backend.generate(
                ATTRIBUTE_SYSTEM_PROMPT,
                build_attribute_user(finding),
                image_path=evidence.image_path,
                max_new_tokens=ATTRIBUTE_MAX_NEW_TOKENS,
            )
            parsed = parse_attribute_response(response)
            if parsed is not None:
                attributes[finding] = parsed
        return attributes


class TemporalChangeAgent(AdaptedAgent[TextGenerationBackend]):
    def predict(
        self,
        request: StudyRequest,
        prior_evidence: StudyEvidence,
        current_evidence: StudyEvidence,
        prior_diagnosis: dict[str, DiagnosisState],
        current_diagnosis: dict[str, DiagnosisState],
    ) -> dict[str, ChangeState]:
        response = self.backend.generate(
            TEMPORAL_SYSTEM_PROMPT,
            build_temporal_user(
                request,
                prior_evidence,
                current_evidence,
                prior_diagnosis,
                current_diagnosis,
            ),
            max_new_tokens=TEMPORAL_MAX_NEW_TOKENS,
        )
        return parse_temporal_response(response)


class Writer:
    def __init__(self, backend: TextGenerationBackend):
        self.backend = backend

    def generate_report(
        self,
        request: StudyRequest,
        scs: StructuredClinicalState,
        base_draft: str,
        style_references: list[str],
    ) -> str:
        response = self.backend.generate(
            WRITER_SYSTEM_PROMPT,
            build_writer_user(request, scs, base_draft, style_references),
            max_new_tokens=REPORT_MAX_NEW_TOKENS,
        )
        return normalize_report(response)
