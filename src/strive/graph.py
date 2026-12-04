"""LangGraph orchestration for one complete STRIVE inference run."""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .agents import AttributeAgent, DiagnosisAgent, TemporalChangeAgent, Writer
from .consistency import build_structured_clinical_state
from .resources import ResourceProvider
from .schemas import (
    AttributeCharacterization,
    ChangeState,
    DiagnosisState,
    PipelineResult,
    StructuredClinicalState,
    StudyEvidence,
    StudyRequest,
)
from .validation import ValidationAgent


class PipelineState(TypedDict, total=False):
    request: StudyRequest
    current_evidence: StudyEvidence
    prior_evidence: StudyEvidence
    base_draft: str
    current_diagnosis: dict[str, DiagnosisState]
    prior_diagnosis: dict[str, DiagnosisState]
    attributes: dict[str, AttributeCharacterization]
    temporal_changes: dict[str, ChangeState]
    scs: StructuredClinicalState
    style_references: list[str]
    writer_report: str
    presence_validated_report: str
    final_report: str


class STRIVEPipeline:
    """Compose every decision and both verification stages, releasing each agent after its node."""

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
        self.graph = self._compile_graph()

    def _compile_graph(self):
        builder = StateGraph(PipelineState)
        builder.add_node("load_resources", self._load_resources)
        builder.add_node("diagnosis", self._diagnosis)
        builder.add_node("attribute", self._attribute)
        builder.add_node("temporal_change", self._temporal_change)
        builder.add_node("consistency_gate", self._consistency_gate)
        builder.add_node("retrieve_style", self._retrieve_style)
        builder.add_node("writer", self._writer)
        builder.add_node("validate_presence", self._validate_presence)
        builder.add_node("validate_change", self._validate_change)
        builder.add_edge(START, "load_resources")
        builder.add_edge("load_resources", "diagnosis")
        builder.add_edge("diagnosis", "attribute")
        builder.add_edge("attribute", "temporal_change")
        builder.add_edge("temporal_change", "consistency_gate")
        builder.add_edge("consistency_gate", "retrieve_style")
        builder.add_edge("retrieve_style", "writer")
        builder.add_edge("writer", "validate_presence")
        builder.add_edge("validate_presence", "validate_change")
        builder.add_edge("validate_change", END)
        return builder.compile()

    def _load_resources(self, state: PipelineState) -> PipelineState:
        bundle = self.resources.hydrate(state["request"])
        return {
            "current_evidence": bundle.current_evidence,
            "prior_evidence": bundle.prior_evidence,
            "base_draft": bundle.base_draft,
        }

    def _diagnosis(self, state: PipelineState) -> PipelineState:
        try:
            current = self.diagnosis_agent.predict(state["current_evidence"])
            prior = self.diagnosis_agent.predict(state["prior_evidence"])
            return {
                "current_diagnosis": current,
                "prior_diagnosis": prior,
            }
        finally:
            self.diagnosis_agent.release()

    def _attribute(self, state: PipelineState) -> PipelineState:
        try:
            attributes = self.attribute_agent.predict(
                state["current_evidence"], state["current_diagnosis"]
            )
            return {"attributes": attributes}
        finally:
            self.attribute_agent.release()

    def _temporal_change(self, state: PipelineState) -> PipelineState:
        try:
            changes = self.temporal_change_agent.predict(
                state["request"],
                state["prior_evidence"],
                state["current_evidence"],
                state["prior_diagnosis"],
                state["current_diagnosis"],
            )
            return {"temporal_changes": changes}
        finally:
            self.temporal_change_agent.release()

    def _consistency_gate(self, state: PipelineState) -> PipelineState:
        return {
            "scs": build_structured_clinical_state(
                state["current_diagnosis"],
                state["attributes"],
                state["temporal_changes"],
                state["current_evidence"],
                state["prior_evidence"],
            )
        }

    def _retrieve_style(self, state: PipelineState) -> PipelineState:
        return {
            "style_references": self.resources.get_retriever().retrieve(
                state["scs"].positive_findings
            )
        }

    def _writer(self, state: PipelineState) -> PipelineState:
        return {
            "writer_report": self.writer.generate_report(
                state["request"],
                state["scs"],
                state["base_draft"],
                state["style_references"],
            )
        }

    def _validate_presence(self, state: PipelineState) -> PipelineState:
        return {
            "presence_validated_report": self.validation_agent.validate_presence(
                state["writer_report"], state["scs"]
            )
        }

    def _validate_change(self, state: PipelineState) -> PipelineState:
        return {
            "final_report": self.validation_agent.validate_changes(
                state["presence_validated_report"], state["scs"]
            )
        }

    def run(self, request: StudyRequest) -> PipelineResult:
        state = self.graph.invoke({"request": request})
        return PipelineResult(report=state["final_report"], state=state["scs"])
