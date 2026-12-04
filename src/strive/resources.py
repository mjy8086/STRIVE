"""Lazy loaders for study evidence, base drafts, and the retrieval corpus."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from .retrieval import IDFReportRetriever
from .schemas import (
    RetrievalRecord,
    StudyEvidence,
    StudyReference,
    StudyRequest,
)


class ResourceBundle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    current_evidence: StudyEvidence
    prior_evidence: StudyEvidence
    base_draft: str


class ResourceProvider(Protocol):
    def hydrate(self, request: StudyRequest) -> ResourceBundle:
        ...

    def get_retriever(self) -> IDFReportRetriever:
        ...


class _JsonlIndex:
    def __init__(self, path: Path, key: str):
        self.path = path
        self.key = key
        self._records: dict[str, dict] | None = None

    def _load(self) -> dict[str, dict]:
        if not self.path.is_file():
            raise FileNotFoundError(f"required resource file not found: {self.path}")
        records: dict[str, dict] = {}
        with self.path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                value = json.loads(line)
                record_key = str(value[self.key])
                if record_key in records:
                    raise ValueError(
                        f"duplicate {self.key}={record_key} in {self.path}:{line_number}"
                    )
                records[record_key] = value
        return records

    def get(self, key: str) -> dict:
        if self._records is None:
            self._records = self._load()
        try:
            return self._records[key]
        except KeyError as exc:
            raise KeyError(f"{key} not found in {self.path}") from exc


class FileResourceProvider:
    """Resolve study IDs against JSONL resource files."""

    def __init__(
        self,
        project_root: Path,
        expert_evidence_path: Path,
        base_drafts_path: Path,
        retrieval_corpus_path: Path,
        top_k: int = 3,
    ):
        self.project_root = project_root
        self.evidence = _JsonlIndex(expert_evidence_path, "study_id")
        self.base_drafts = _JsonlIndex(base_drafts_path, "study_id")
        self.retrieval_corpus_path = retrieval_corpus_path
        self.top_k = top_k
        self._retriever: IDFReportRetriever | None = None

    def _resolve_image(self, path: Path) -> Path:
        return path if path.is_absolute() else (self.project_root / path).resolve()

    def _hydrate_study(self, reference: StudyReference) -> StudyEvidence:
        if reference.is_hydrated():
            return StudyEvidence(
                study_id=reference.study_id,
                view=reference.view,
                image_path=self._resolve_image(reference.image_path),
                expert_evidence=reference.expert_evidence,
                report_stance=reference.report_stance,
            )
        record = self.evidence.get(reference.study_id)
        merged = {
            **record,
            "study_id": reference.study_id,
            "image_path": reference.image_path or record.get("image_path"),
            "view": reference.view or record.get("view"),
            "expert_evidence": reference.expert_evidence
            or record.get("expert_evidence"),
            "report_stance": reference.report_stance or record.get("report_stance"),
        }
        evidence = StudyEvidence.model_validate(merged)
        return evidence.model_copy(
            update={"image_path": self._resolve_image(evidence.image_path)}
        )

    def hydrate(self, request: StudyRequest) -> ResourceBundle:
        current = self._hydrate_study(request.current)
        prior = self._hydrate_study(request.prior)
        if prior.report_stance is None:
            raise ValueError(
                f"prior study {prior.study_id} needs a report stance for the "
                "Temporal Change Agent"
            )
        base_draft = request.base_draft
        if not base_draft:
            base_record = self.base_drafts.get(request.current.study_id)
            base_draft = str(base_record["report"])
        if not base_draft.strip():
            raise ValueError("base draft must not be empty")
        return ResourceBundle(
            current_evidence=current,
            prior_evidence=prior,
            base_draft=base_draft.strip(),
        )

    def get_retriever(self) -> IDFReportRetriever:
        if self._retriever is None:
            if not self.retrieval_corpus_path.is_file():
                raise FileNotFoundError(
                    f"required retrieval corpus not found: {self.retrieval_corpus_path}"
                )
            records: list[RetrievalRecord] = []
            with self.retrieval_corpus_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        records.append(RetrievalRecord.model_validate_json(line))
            self._retriever = IDFReportRetriever(records, top_k=self.top_k)
        return self._retriever


class InMemoryResourceProvider:
    """Resolve study identifiers against bundles that are already in memory."""

    def __init__(
        self,
        bundles: dict[str, ResourceBundle],
        retrieval_records: list[RetrievalRecord],
        top_k: int = 3,
    ):
        self.bundles = bundles
        self.retriever = IDFReportRetriever(retrieval_records, top_k=top_k)

    def hydrate(self, request: StudyRequest) -> ResourceBundle:
        try:
            return self.bundles[request.current.study_id]
        except KeyError as exc:
            raise KeyError(f"no resources for study {request.current.study_id}") from exc

    def get_retriever(self) -> IDFReportRetriever:
        return self.retriever
