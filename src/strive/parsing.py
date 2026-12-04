"""Strict parsers for the structured agent responses."""

from __future__ import annotations

import json
import re
from typing import Any

from .constants import CHEXPERT_FINDINGS, DISEASE_FINDINGS
from .schemas import AttributeCharacterization, ChangeState, DiagnosisState

_SEVERITY_WORDS = {
    "minimal",
    "trace",
    "tiny",
    "small",
    "mild",
    "mildly",
    "moderate",
    "moderately",
    "large",
    "severe",
    "severely",
    "massive",
    "extensive",
    "marked",
    "slight",
}
_LATERALITY_WORDS = {
    "left",
    "right",
    "bilateral",
    "bilaterally",
    "bibasilar",
    "bibasal",
}


def _strip_fence(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def load_json_fragment(text: str, opening: str, closing: str) -> Any:
    cleaned = _strip_fence(text)
    start = cleaned.find(opening)
    end = cleaned.rfind(closing)
    if start < 0 or end < start:
        raise ValueError("model response does not contain the expected JSON value")
    return json.loads(cleaned[start : end + 1])


def parse_diagnosis_response(text: str) -> dict[str, DiagnosisState]:
    value = load_json_fragment(text, "{", "}")
    if not isinstance(value, dict):
        raise ValueError("Diagnosis Agent response must be a JSON object")
    if set(value) != set(CHEXPERT_FINDINGS):
        missing = sorted(set(CHEXPERT_FINDINGS) - set(value))
        extra = sorted(set(value) - set(CHEXPERT_FINDINGS))
        raise ValueError(
            f"diagnosis response mismatch; missing={missing}, extra={extra}"
        )
    parsed: dict[str, DiagnosisState] = {}
    for finding in CHEXPERT_FINDINGS:
        try:
            parsed[finding] = DiagnosisState(str(value[finding]).upper())
        except ValueError as exc:
            raise ValueError(f"invalid diagnosis state for {finding}") from exc
    return parsed


def parse_attribute_response(text: str) -> AttributeCharacterization | None:
    """Preserve the complete modifier phrase while exposing optional fields."""

    cleaned = _strip_fence(text).strip().strip("\"'").lower()
    cleaned = re.sub(r"^(characterization|answer)\s*:\s*", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .;,")
    if not cleaned or cleaned == "none":
        return None
    if "\n" in cleaned or len(cleaned.split()) > 12:
        raise ValueError("Attribute Agent response must be a short modifier phrase")

    tokens = re.findall(r"[a-z][a-z-]*", cleaned)
    severity_tokens = [token for token in tokens if token in _SEVERITY_WORDS]
    laterality_tokens = [token for token in tokens if token in _LATERALITY_WORDS]
    residual = [
        token
        for token in tokens
        if token not in _SEVERITY_WORDS and token not in _LATERALITY_WORDS
    ]
    return AttributeCharacterization(
        text=cleaned,
        severity=" ".join(severity_tokens) or None,
        laterality=" ".join(laterality_tokens) or None,
        region=" ".join(residual) or None,
    )


def parse_temporal_response(text: str) -> dict[str, ChangeState]:
    """Read the answer block, where an unlisted finding means no change state."""

    match = re.search(r"<answer>(.*?)</answer>", text, flags=re.IGNORECASE | re.DOTALL)
    payload = match.group(1) if match else text
    value = load_json_fragment(payload, "[", "]")
    if not isinstance(value, list):
        raise ValueError("Temporal Change Agent response must contain a JSON array")

    changes = {finding: ChangeState.NONE for finding in DISEASE_FINDINGS}
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, dict):
            raise ValueError("each temporal prediction must be a JSON object")
        finding = str(item.get("finding", "")).strip()
        direction = str(item.get("direction", "")).strip().lower()
        if finding not in DISEASE_FINDINGS:
            raise ValueError(f"unexpected temporal finding: {finding}")
        if finding in seen:
            raise ValueError(f"duplicate temporal finding: {finding}")
        try:
            change = ChangeState(direction)
        except ValueError as exc:
            raise ValueError(f"invalid temporal direction for {finding}") from exc
        if change == ChangeState.NONE:
            raise ValueError("listed temporal predictions cannot use the none label")
        changes[finding] = change
        seen.add(finding)
    return changes


def normalize_report(text: str) -> str:
    report = _strip_fence(text)
    report = re.sub(
        r"^(edited\s+report|report|findings|impression)\s*:\s*", "", report, flags=re.I
    )
    report = re.sub(r"\s+", " ", report).strip()
    if not report:
        raise ValueError("report-generation backend returned an empty response")
    return report
