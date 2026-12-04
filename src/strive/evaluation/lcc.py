"""Longitudinal Change Concordance: change-proposition extraction and scoring."""

from __future__ import annotations

import random
from typing import Iterable, Mapping, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..parsing import load_json_fragment

# No Finding is excluded: it cannot carry a change of its own.
LCC_FINDINGS: tuple[str, ...] = (
    "Atelectasis",
    "Cardiomegaly",
    "Enlarged Cardiomediastinum",
    "Consolidation",
    "Edema",
    "Lung Lesion",
    "Lung Opacity",
    "Pleural Effusion",
    "Pleural Other",
    "Pneumonia",
    "Pneumothorax",
    "Fracture",
    "Support Devices",
)
SCORED_FINDINGS: tuple[str, ...] = tuple(
    finding for finding in LCC_FINDINGS if finding != "Support Devices"
)

FINE_LABELS: tuple[str, ...] = (
    "new",
    "increased",
    "decreased",
    "resolved",
    "stable",
)
COARSE_LABELS: tuple[str, ...] = ("increased", "decreased", "stable")
COARSE_OF: dict[str, str] = {
    "new": "increased",
    "increased": "increased",
    "decreased": "decreased",
    "resolved": "decreased",
    "stable": "stable",
}
UNMATCHED = "none"

COMPARISON_CUES: tuple[str, ...] = (
    "compared",
    "comparison",
    "prior",
    "previous",
    "interval",
    "since",
    "earlier",
    "again",
    "redemonstrat",
    "change",
    "stable",
    "persist",
    "new",
    "increase",
    "decrease",
    "worsen",
    "improve",
    "progress",
    "resolv",
    "cleared",
    "no longer",
    "similar",
    "developed",
    "residual",
    "recurrent",
)

LCC_SYSTEM_PROMPT = """You extract longitudinal change propositions from chest radiology reports.

Return compact JSON only: a list of objects. Each object must have exactly these keys:
- finding: one of the allowed findings
- label: one of new, increased, decreased, resolved, stable
- evidence_span: the exact sentence or clause supporting the proposition
- change_cue: the exact temporal/change phrase
- mention: the finding phrase
- laterality: left, right, bilateral, or empty string
- region: upper, mid, lower, hilar, mediastinal, or empty string

Rules:
- Extract only explicit comparison/progression statements.
- Do not infer change from current findings alone.
- stable includes unchanged, stable, similar, persistent, redemonstrated, no new, no significant change.
- new means newly present/interval development.
- increased means worsened/progressed/larger/more extensive.
- decreased means improved/smaller/less extensive/resolving/partial clearing.
- resolved means absent now after previously present/no longer seen/cleared.
- Ignore non-clinical dates and comparison boilerplate unless a finding change is stated.
- If no explicit finding-level change exists, return [].
- Do not include explanations, markdown, confidence, or extra keys."""


def build_lcc_user(report: str) -> str:
    return "\n".join(
        [
            f"Allowed findings: {', '.join(LCC_FINDINGS)}",
            f"Allowed labels: {', '.join(FINE_LABELS)}",
            "",
            "Report:",
            report.strip(),
            "",
            "JSON:",
        ]
    )


class ChangeProposition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    finding: str
    label: str
    evidence_span: str = ""
    change_cue: str = ""
    mention: str = ""
    laterality: str = ""
    region: str = ""

    @field_validator("finding")
    @classmethod
    def validate_finding(cls, value: str) -> str:
        if value not in LCC_FINDINGS:
            raise ValueError(f"unexpected LCC finding: {value}")
        return value

    @field_validator("label")
    @classmethod
    def validate_label(cls, value: str) -> str:
        if value not in FINE_LABELS:
            raise ValueError(f"unexpected LCC label: {value}")
        return value

    @property
    def coarse_label(self) -> str:
        return COARSE_OF[self.label]


class CompletionBackend(Protocol):
    def complete(
        self, system_prompt: str, user_prompt: str, max_new_tokens: int
    ) -> tuple[str, str | None]:
        ...


def mentions_comparison(report: str) -> bool:
    lowered = report.lower()
    return any(cue in lowered for cue in COMPARISON_CUES)


def parse_propositions(text: str) -> list[ChangeProposition]:
    """Read the extracted propositions, keeping those on an allowed finding."""

    value = load_json_fragment(text, "[", "]")
    if not isinstance(value, list):
        raise ValueError("the extractor response must contain a JSON array")
    propositions: list[ChangeProposition] = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError("each extracted proposition must be a JSON object")
        finding = str(item.get("finding", "")).strip()
        if finding not in LCC_FINDINGS:
            continue
        label = str(item.get("label", "")).strip().lower()
        if label not in FINE_LABELS:
            raise ValueError(f"unexpected LCC label: {label}")
        normalized = {
            key: ("" if item.get(key) is None else str(item.get(key, "")).strip())
            for key in (
                "evidence_span",
                "change_cue",
                "mention",
                "laterality",
                "region",
            )
        }
        propositions.append(
            ChangeProposition(finding=finding, label=label, **normalized)
        )
    return propositions


class ChangePropositionExtractor:
    """Convert a report into change propositions with one greedy generation."""

    def __init__(
        self,
        backend: CompletionBackend,
        max_new_tokens: int = 1024,
        max_new_tokens_limit: int = 4096,
    ):
        if max_new_tokens_limit < max_new_tokens:
            raise ValueError("max_new_tokens_limit must not be below max_new_tokens")
        self.backend = backend
        self.max_new_tokens = max_new_tokens
        self.max_new_tokens_limit = max_new_tokens_limit

    def extract(self, report: str) -> list[ChangeProposition]:
        if not mentions_comparison(report):
            return []
        budget = self.max_new_tokens
        while True:
            text, finish_reason = self.backend.complete(
                LCC_SYSTEM_PROMPT, build_lcc_user(report), budget
            )
            # Grow the budget so a long report is not read as a short list.
            if finish_reason == "length" and budget < self.max_new_tokens_limit:
                budget = min(budget * 2, self.max_new_tokens_limit)
                continue
            return parse_propositions(text)


class LCCScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    coarse: float = Field(ge=0.0, le=1.0)
    fine: float = Field(ge=0.0, le=1.0)
    studies: int = Field(ge=0)
    reference_propositions: int = Field(ge=0)
    fine_per_label: dict[str, float] = Field(default_factory=dict)
    coarse_per_label: dict[str, float] = Field(default_factory=dict)
    omission_rate: float = Field(ge=0.0, le=1.0, default=0.0)


class LCCInterval(BaseModel):
    """Bootstrap percentile interval of a score or of a paired difference."""

    model_config = ConfigDict(extra="forbid")

    estimate: float
    lower: float
    upper: float


def align_propositions(
    reference: list[ChangeProposition],
    candidate: list[ChangeProposition],
) -> list[tuple[str, str]]:
    """Assign one candidate label to every reference proposition.

    A candidate must share the finding, an exact label beats an agreeing coarse
    direction, and each candidate is consumed at most once.
    """

    available = list(range(len(candidate)))
    aligned: list[tuple[str, str]] = []
    for proposition in reference:
        compatible = [
            index
            for index in available
            if candidate[index].finding == proposition.finding
        ]
        if not compatible:
            aligned.append((proposition.label, UNMATCHED))
            continue
        exact = [
            index for index in compatible if candidate[index].label == proposition.label
        ]
        coarse = [
            index
            for index in compatible
            if candidate[index].coarse_label == proposition.coarse_label
        ]
        chosen = (exact or coarse or compatible)[0]
        available.remove(chosen)
        aligned.append((proposition.label, candidate[chosen].label))
    return aligned


def per_label_f1(
    pairs: Iterable[tuple[str, str]], labels: Iterable[str]
) -> dict[str, float]:
    """F1 of every label, where an unmatched reference change is a false negative."""

    materialized = list(pairs)
    scores: dict[str, float] = {}
    for label in labels:
        true_positive = sum(
            1 for target, predicted in materialized if target == label == predicted
        )
        false_positive = sum(
            1
            for target, predicted in materialized
            if predicted == label and target != label
        )
        false_negative = sum(
            1
            for target, predicted in materialized
            if target == label and predicted != label
        )
        denominator = 2 * true_positive + false_positive + false_negative
        scores[label] = 0.0 if denominator == 0 else 2 * true_positive / denominator
    return scores


def macro_f1(pairs: Iterable[tuple[str, str]], labels: Iterable[str]) -> float:
    """Average the per-class F1 over the full label set."""

    scores = per_label_f1(pairs, labels)
    return sum(scores.values()) / len(scores) if scores else 0.0


def _in_scope(
    propositions: list[ChangeProposition], scope: tuple[str, ...]
) -> list[ChangeProposition]:
    return [
        proposition for proposition in propositions if proposition.finding in scope
    ]


def align_studies(
    references: Mapping[str, list[ChangeProposition]],
    predictions: Mapping[str, list[ChangeProposition]],
    scope: tuple[str, ...] = SCORED_FINDINGS,
) -> dict[str, list[tuple[str, str]]]:
    """Align every reference study; a study without predictions has none to match."""

    return {
        study_id: align_propositions(
            _in_scope(reference, scope),
            _in_scope(predictions.get(study_id, []), scope),
        )
        for study_id, reference in references.items()
    }


def _coarse_pairs(fine_pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    return [
        (
            COARSE_OF[target],
            UNMATCHED if predicted == UNMATCHED else COARSE_OF[predicted],
        )
        for target, predicted in fine_pairs
    ]


def _lcc_of(fine_pairs: list[tuple[str, str]]) -> tuple[float, float]:
    return (
        macro_f1(_coarse_pairs(fine_pairs), COARSE_LABELS),
        macro_f1(fine_pairs, FINE_LABELS),
    )


def compute_lcc(
    references: Mapping[str, list[ChangeProposition]],
    predictions: Mapping[str, list[ChangeProposition]],
    scope: tuple[str, ...] = SCORED_FINDINGS,
) -> LCCScore:
    """Score predicted reports against the change propositions of the references."""

    aligned = align_studies(references, predictions, scope)
    fine_pairs = [pair for pairs in aligned.values() for pair in pairs]
    coarse_pairs = _coarse_pairs(fine_pairs)
    fine_scores = per_label_f1(fine_pairs, FINE_LABELS)
    coarse_scores = per_label_f1(coarse_pairs, COARSE_LABELS)
    omitted = sum(1 for _, predicted in fine_pairs if predicted == UNMATCHED)

    return LCCScore(
        coarse=sum(coarse_scores.values()) / len(coarse_scores),
        fine=sum(fine_scores.values()) / len(fine_scores),
        studies=len(references),
        reference_propositions=len(fine_pairs),
        fine_per_label=fine_scores,
        coarse_per_label=coarse_scores,
        omission_rate=omitted / len(fine_pairs) if fine_pairs else 0.0,
    )


def _percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    position = int(round(quantile * (len(ordered) - 1)))
    return ordered[max(0, min(len(ordered) - 1, position))]


def bootstrap_lcc(
    references: Mapping[str, list[ChangeProposition]],
    predictions: Mapping[str, list[ChangeProposition]],
    resamples: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
    baseline: Mapping[str, list[ChangeProposition]] | None = None,
    scope: tuple[str, ...] = SCORED_FINDINGS,
) -> dict[str, LCCInterval]:
    """Percentile intervals over study-level resamples with replacement.

    LCC is a corpus-level macro-F1, so it is recomputed on every resample. With
    a baseline, the same resamples also give the paired difference
    (predictions minus baseline).
    """

    if resamples < 1:
        raise ValueError("resamples must be positive")
    aligned = align_studies(references, predictions, scope)
    aligned_baseline = (
        align_studies(references, baseline, scope) if baseline is not None else None
    )
    study_ids = sorted(aligned)
    if not study_ids:
        raise ValueError("no reference studies to resample")

    def pooled(source: dict[str, list[tuple[str, str]]], ids: list[str]):
        return _lcc_of([pair for study_id in ids for pair in source[study_id]])

    point = pooled(aligned, study_ids)
    point_baseline = (
        pooled(aligned_baseline, study_ids) if aligned_baseline is not None else None
    )
    draws: dict[str, list[float]] = {"LCC-C": [], "LCC-F": []}
    if aligned_baseline is not None:
        draws.update({"delta LCC-C": [], "delta LCC-F": []})

    rng = random.Random(seed)
    count = len(study_ids)
    for _ in range(resamples):
        sample = [study_ids[rng.randrange(count)] for _ in range(count)]
        coarse, fine = pooled(aligned, sample)
        draws["LCC-C"].append(coarse)
        draws["LCC-F"].append(fine)
        if aligned_baseline is not None:
            base_coarse, base_fine = pooled(aligned_baseline, sample)
            draws["delta LCC-C"].append(coarse - base_coarse)
            draws["delta LCC-F"].append(fine - base_fine)

    estimates = {"LCC-C": point[0], "LCC-F": point[1]}
    if point_baseline is not None:
        estimates["delta LCC-C"] = point[0] - point_baseline[0]
        estimates["delta LCC-F"] = point[1] - point_baseline[1]
    tail = (1.0 - confidence) / 2
    return {
        name: LCCInterval(
            estimate=estimates[name],
            lower=_percentile(values, tail),
            upper=_percentile(values, 1.0 - tail),
        )
        for name, values in draws.items()
    }
