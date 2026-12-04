import json
from pathlib import Path

import pytest

from strive.constants import CHEXPERT_FINDINGS, DISEASE_FINDINGS
from strive.resources import FileResourceProvider
from strive.schemas import StudyReference, StudyRequest


def _evidence_record(study_id: str, with_stance: bool) -> dict:
    record = {
        "study_id": study_id,
        "image_path": f"images/{study_id}.jpg",
        "view": "AP",
        "expert_evidence": {
            finding: {
                "convnext": 0.1,
                "rad_dino": 0.2,
                "chexfound": 0.3,
                "medgemma": 0.0,
                "priorrg": 0.0,
                "chexagent": 0.0,
                "maira2": 0.0,
            }
            for finding in CHEXPERT_FINDINGS
        },
    }
    if with_stance:
        record["report_stance"] = {finding: "UNM" for finding in DISEASE_FINDINGS}
    return record


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )


def test_file_resources_hydrate_study_ids_and_retrieval(tmp_path):
    evidence_path = tmp_path / "expert_evidence.jsonl"
    drafts_path = tmp_path / "base_drafts.jsonl"
    corpus_path = tmp_path / "retrieval_corpus.jsonl"
    _write_jsonl(
        evidence_path,
        [
            _evidence_record("current-study", with_stance=False),
            _evidence_record("prior-study", with_stance=True),
        ],
    )
    _write_jsonl(
        drafts_path,
        [{"study_id": "current-study", "report": "Base draft."}],
    )
    _write_jsonl(
        corpus_path,
        [
            {"report": "Style one.", "positive_findings": ["Cardiomegaly"]},
            {"report": "Style two.", "positive_findings": ["Edema"]},
            {"report": "Style three.", "positive_findings": ["Atelectasis"]},
        ],
    )
    provider = FileResourceProvider(
        project_root=tmp_path,
        expert_evidence_path=evidence_path,
        base_drafts_path=drafts_path,
        retrieval_corpus_path=corpus_path,
        top_k=3,
    )
    request = StudyRequest(
        current=StudyReference(study_id="current-study"),
        prior=StudyReference(study_id="prior-study"),
        prior_report="No acute disease.",
        time_gap_days=2,
    )
    bundle = provider.hydrate(request)
    assert bundle.current_evidence.image_path == (tmp_path / "images/current-study.jpg")
    assert bundle.prior_evidence.report_stance is not None
    assert bundle.base_draft == "Base draft."
    assert len(provider.get_retriever().retrieve(["Cardiomegaly"])) == 3


def test_a_prior_without_a_report_stance_fails_before_any_agent_runs(tmp_path):
    evidence_path = tmp_path / "expert_evidence.jsonl"
    drafts_path = tmp_path / "base_drafts.jsonl"
    corpus_path = tmp_path / "retrieval_corpus.jsonl"
    _write_jsonl(
        evidence_path,
        [
            _evidence_record("current-study", with_stance=False),
            _evidence_record("prior-study", with_stance=False),
        ],
    )
    _write_jsonl(drafts_path, [{"study_id": "current-study", "report": "Base draft."}])
    _write_jsonl(
        corpus_path,
        [
            {"report": "Style one.", "positive_findings": ["Cardiomegaly"]},
            {"report": "Style two.", "positive_findings": ["Edema"]},
            {"report": "Style three.", "positive_findings": ["Atelectasis"]},
        ],
    )
    provider = FileResourceProvider(
        project_root=tmp_path,
        expert_evidence_path=evidence_path,
        base_drafts_path=drafts_path,
        retrieval_corpus_path=corpus_path,
    )
    request = StudyRequest(
        current=StudyReference(study_id="current-study"),
        prior=StudyReference(study_id="prior-study"),
        prior_report="No acute disease.",
        time_gap_days=2,
    )
    with pytest.raises(ValueError, match="report stance"):
        provider.hydrate(request)
