"""Stage-major execution of the pipeline over a list of study pairs."""

from __future__ import annotations

from typing import Iterator

from .agents import AttributeAgent, DiagnosisAgent, TemporalChangeAgent, Writer
from .consistency import build_structured_clinical_state
from .resources import ResourceProvider
from .schemas import PipelineResult, StudyRequest
from .validation import ValidationAgent


class BatchRunner:
    """Apply the pipeline to many study pairs, one resident agent at a time.

    Each adapted agent is loaded once, applied to every study, and released before
    the next is loaded. The per-study decisions match the single-study graph.
    """

    def __init__(
        self,
        diagnosis_agent: DiagnosisAgent,
        attribute_agent: AttributeAgent,
        temporal_change_agent: TemporalChangeAgent,
        writer: Writer,
        validation_agent: ValidationAgent,
        resources: ResourceProvider,
    ):
        self.diagnosis_agent = diagnosis_agent
        self.attribute_agent = attribute_agent
        self.temporal_change_agent = temporal_change_agent
        self.writer = writer
        self.validation_agent = validation_agent
        self.resources = resources

    def run(self, requests: list[StudyRequest]) -> Iterator[PipelineResult]:
        bundles = [self.resources.hydrate(request) for request in requests]

        try:
            diagnoses = [
                (
                    self.diagnosis_agent.predict(bundle.current_evidence),
                    self.diagnosis_agent.predict(bundle.prior_evidence),
                )
                for bundle in bundles
            ]
        finally:
            self.diagnosis_agent.release()

        try:
            attributes = [
                self.attribute_agent.predict(bundle.current_evidence, current)
                for bundle, (current, _) in zip(bundles, diagnoses, strict=True)
            ]
        finally:
            self.attribute_agent.release()

        try:
            temporal_changes = [
                self.temporal_change_agent.predict(
                    request,
                    bundle.prior_evidence,
                    bundle.current_evidence,
                    prior,
                    current,
                )
                for request, bundle, (current, prior) in zip(
                    requests, bundles, diagnoses, strict=True
                )
            ]
        finally:
            self.temporal_change_agent.release()

        retriever = self.resources.get_retriever()
        for request, bundle, (current, _), attribute, changes in zip(
            requests, bundles, diagnoses, attributes, temporal_changes, strict=True
        ):
            scs = build_structured_clinical_state(
                current,
                attribute,
                changes,
                bundle.current_evidence,
                bundle.prior_evidence,
            )
            report = self.writer.generate_report(
                request,
                scs,
                bundle.base_draft,
                retriever.retrieve(scs.positive_findings),
            )
            report = self.validation_agent.validate_presence(report, scs)
            yield PipelineResult(
                report=self.validation_agent.validate_changes(report, scs),
                state=scs,
            )
