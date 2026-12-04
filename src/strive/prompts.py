"""Prompt templates and deterministic prompt builders."""

from __future__ import annotations

from .constants import (
    CHEXPERT_FINDINGS,
    DIAGNOSIS_PROMPT_KEYS,
    DISEASE_FINDINGS,
    TEMPORAL_DYNAMICS,
)
from .schemas import (
    ChangeState,
    DiagnosisState,
    ReportStance,
    StructuredClinicalState,
    StudyEvidence,
    StudyRequest,
    TemporalDirection,
)

DIAGNOSIS_SYSTEM_PROMPT = """You are the orchestrator of a chest X-ray diagnosis system. The CURRENT study is represented by a SINGLE chest X-ray image of a stated view (PA, AP, or LATERAL). SEVEN experts scored THIS image:
  - cn (convnext), rd (rad_dino), cf (chexfound): image models -> probability 0..1
  - mg (medgemma), pr (priorrg), cx (chexagent), mr (maira2): vision-language readers -> CheXbert read (1=present, 0.5=uncertain, 0=absent)
Experts disagree, and each is more reliable for some findings than others. The VIEW matters -- a finding can be clearer or harder to see on a given view (e.g. a small effusion is clearer on lateral; a retrocardiac opacity can be obscured on a frontal view), so calibrate confidence to what this single view can show. For EACH of the 14 findings, integrate the seven expert reads for THIS image and assign a STATE:
  POS = confidently present on this image
  UNC = uncertain / equivocal -- a radiologist would hedge
  NEG = absent, or not applicable
Most findings are NEG. Use POS only when the evidence is convincing; use UNC when the experts disagree or the signal is borderline. Output ONLY a JSON object mapping each finding to "POS"|"UNC"|"NEG". No prose."""

ATTRIBUTE_SYSTEM_PROMPT = """You are an expert thoracic radiologist writing the findings section of a chest X-ray report. You are given the current radiograph and a finding that IS present. Output ONLY how you would characterize that finding in the report: its severity/extent, its laterality (left, right, bilateral, or a bilateral form such as bibasilar), and its region (for example upper, mid, lower, base/basilar, apical, hilar, perihilar, retrocardiac, costophrenic, or lingular) - using the exact words and the natural order a radiologist writes (e.g. 'small right', 'moderate', 'left basilar', 'mild bibasilar', 'left retrocardiac', 'small bilateral', 'patchy right lower'). The lists above are examples, not a closed vocabulary: if the radiograph calls for a different anatomical descriptor, write the one a radiologist would use. Radiologists frequently OMIT modifiers when a finding is not prominent or not localized; in that case output exactly 'none'. Output only the modifier words (or 'none'), nothing else."""

TEMPORAL_SYSTEM_PROMPT = """You are an expert thoracic radiologist predicting how each chest X-ray finding CHANGED between two studies of the same patient. You are given the DIRECTION, one study's report, the TIME GAP, and, per finding, the prior report stance, prior and current diagnosis-model presence, prior and current image probability with interval delta, and temporal dynamics.
Integrate these signals to determine presence, then assign new, increased, decreased, resolved, or stable relative to the stated direction. Use the interval delta for magnitude and the time gap with the finding's dynamics to judge plausibility.
First reason briefly inside <think>...</think>. Then output ONLY a JSON array inside <answer>...</answer>: {"finding":<allowed finding>,"direction":<change label>}.
Report only clinically notable changes; any finding you do not list is assumed unchanged."""

WRITER_SYSTEM_PROMPT = """You are a radiologist writing a chest-radiograph report as ONE continuous prose paragraph in natural MIMIC-CXR style (no headers, no colons, no 'Findings:'/'Impression:' labels, no preamble).

CONTENT (authoritative = the structured clinical state):
- Report EVERY positive finding so a radiologist would recognize it; hedge uncertain findings; never mention an absent finding as present. Draw devices, measurements, laterality and specific detail from the Base Draft, but the set of present findings MUST equal the positive set of the state.
- Name findings unambiguously, but use the NATURAL phrasings of the Style References.

REGISTER (write like the Style References, NOT a checklist):
- Do NOT use the phrase 'is present'. Integrate findings into flowing sentences.
- Attach a severity word (mild/moderate/severe) ONLY to a genuinely prominent (new or clearly worsening) finding; MOST findings need NO severity word.
- For stable or chronic findings use continuity language ('again seen', 'unchanged', 'stable', 'persistent', 'redemonstrated', 'as before').
- Vary sentence openings; do NOT begin most sentences with 'there is'. Match the references' brevity, connectives, and ordering. Emulate their STYLE only; their findings are not yours."""

PRESENCE_VALIDATION_SYSTEM_PROMPT = """You are a minimal-diff chest X-ray report editor. Apply ONLY the listed corrections; keep every other sentence VERBATIM (same wording, order, style). Make each correction in as few words as possible and read naturally like a radiologist. Output ONLY the edited report as one continuous paragraph, no headers."""

CHANGE_VALIDATION_SYSTEM_PROMPT = """You are a radiologist minimally editing a chest X-ray report to make each finding's temporal change explicit versus the prior study, using ONE CONCISE word only. For EVERY finding listed, add the single change word (unchanged/stable, new, increased, decreased, or resolved) DIRECTLY to that finding's EXISTING mention as a one-word modifier. Do NOT add 'compared to the prior study', 'from prior', or any long comparison clause -- just the single word. Examples: 'severe cardiomegaly' -> 'stable severe cardiomegaly'; 'small pleural effusion' -> 'increased small pleural effusion'; 'atelectasis' -> 'new atelectasis'. Never remove the disease name or its severity. Only if a finding is not mentioned at all, add ONE very short sentence (e.g. 'New pleural effusion.'). Keep all other sentences verbatim. Do not add findings that are not listed. Output ONLY the edited report as one continuous paragraph."""


def build_diagnosis_user(evidence: StudyEvidence) -> str:
    lines = [
        "CURRENT study: 1 image(s).",
        "",
        "Per-finding expert reads for EACH image/view (cn rd cf = prob 0-1; mg pr cx mr = score 0/0.5/1):",
    ]
    for finding in CHEXPERT_FINDINGS:
        reading = evidence.expert_evidence[finding]
        cells = " ".join(
            f"{short}={getattr(reading, full):.4f}"
            for full, short in DIAGNOSIS_PROMPT_KEYS.items()
        )
        lines.append(f"- {finding}: [{evidence.view}] {cells}")
    lines.extend(["", 'JSON (each finding -> "POS"|"UNC"|"NEG"):'])
    return "\n".join(lines)


def build_attribute_user(finding: str) -> str:
    return f"Finding: {finding}. Characterization:"


def _belief_marker(state: DiagnosisState) -> str:
    if state == DiagnosisState.POS:
        return "+"
    if state == DiagnosisState.NEG:
        return "-"
    return "?"


def _stance_marker(stance: ReportStance) -> str:
    return {
        ReportStance.POS: "report+",
        ReportStance.NEG: "report-",
        ReportStance.UNC: "report?",
        ReportStance.UNM: "report?",
    }[stance]


def build_directed_temporal_user(
    source_evidence: StudyEvidence,
    target_evidence: StudyEvidence,
    source_diagnosis: dict[str, DiagnosisState],
    target_diagnosis: dict[str, DiagnosisState],
    source_report: str,
    time_gap_days: float,
    direction: TemporalDirection = TemporalDirection.FORWARD,
) -> str:
    if source_evidence.report_stance is None:
        raise ValueError(
            "the source-study report stance is required for the Temporal Change Agent"
        )
    source_prob = source_evidence.probabilities()
    target_prob = target_evidence.probabilities()
    source_label = direction.source_label
    target_label = direction.target_label
    rows: list[str] = []
    for finding in DISEASE_FINDINGS:
        sp = source_prob[finding]
        tp = target_prob[finding]
        rate, constraint = TEMPORAL_DYNAMICS[finding]
        stance = source_evidence.report_stance.get(finding, ReportStance.UNM)
        rows.append(
            f"- {finding}: "
            f"{source_label}[{_stance_marker(stance)} belief{_belief_marker(source_diagnosis[finding])} {sp:.2f}] "
            f"{target_label}[belief{_belief_marker(target_diagnosis[finding])} {tp:.2f}] "
            f"Delta{tp - sp:+.2f} | {rate}, {constraint}"
        )
    return "\n".join(
        [
            f"DIRECTION: {direction.value}",
            f"Allowed findings: {', '.join(DISEASE_FINDINGS)}",
            f"TIME GAP: ~{time_gap_days:g} days",
            f'{source_label.upper()}-STUDY REPORT: "{source_report.strip()}"',
            f"PER-FINDING SIGNALS [{source_label} report stance | {source_label} and {target_label} diagnosis-model presence | {source_label} and {target_label} image probability, interval delta | temporal dynamics]:",
            *rows,
            "Predict the notable interval changes, with direction:",
        ]
    )


def build_temporal_user(
    request: StudyRequest,
    prior_evidence: StudyEvidence,
    current_evidence: StudyEvidence,
    prior_diagnosis: dict[str, DiagnosisState],
    current_diagnosis: dict[str, DiagnosisState],
) -> str:
    return build_directed_temporal_user(
        source_evidence=prior_evidence,
        target_evidence=current_evidence,
        source_diagnosis=prior_diagnosis,
        target_diagnosis=current_diagnosis,
        source_report=request.prior_report,
        time_gap_days=request.time_gap_days,
    )


def _join_findings(findings: list[str]) -> str:
    return ", ".join(findings) if findings else "none"


def build_writer_user(
    request: StudyRequest,
    scs: StructuredClinicalState,
    base_draft: str,
    style_references: list[str],
) -> str:
    positive: list[str] = []
    uncertain: list[str] = []
    absent: list[str] = []
    attribute_lines: list[str] = []
    change_lines: list[str] = []
    for finding, cell in scs.findings.items():
        if cell.diagnosis == DiagnosisState.POS:
            positive.append(finding)
            if finding in DISEASE_FINDINGS:
                phrase = cell.attribute.text if cell.attribute else "none"
                attribute_lines.append(f"- {finding}: {phrase}")
        elif cell.diagnosis == DiagnosisState.UNC:
            uncertain.append(finding)
        else:
            absent.append(finding)
        if cell.change != ChangeState.NONE:
            change_lines.append(f"- {finding}: {cell.change.value}")

    attrs = "\n".join(attribute_lines) if attribute_lines else "- none"
    changes = "\n".join(change_lines) if change_lines else "- none"
    refs = "\n".join(
        f"{index}. {report}" for index, report in enumerate(style_references, start=1)
    )
    views = request.views or "current study view"
    context = request.clinical_context.strip() or "Not provided."
    return f"""## Clinical Context & Patient History
{context}

## Views Examined
{views}

## Structured Clinical Findings (Current Study)
REQUIRED MENTIONS (POS): {_join_findings(positive)}
UNCERTAIN: {_join_findings(uncertain)}
ABSENT: {_join_findings(absent)}

## Attributes (severity / location / laterality per positive finding)
{attrs}

## Changes from Prior Study
{changes}

## Base Draft Report (image detail; carry over devices, measurements, laterality)
{base_draft.strip()}

## Style References (real reports with a similar finding profile; STYLE ONLY)
{refs}"""


def build_presence_validation_user(
    report: str,
    additions: list[str],
    removals: list[str],
    removal_threshold: float = 0.3,
) -> str:
    corrections = [
        f"- ADD {finding}: stated in the clinical state but missing from the report"
        for finding in additions
    ]
    corrections.extend(
        f"- REMOVE {finding}: asserted in the report, absent from the clinical state, image probability <{removal_threshold:g}"
        for finding in removals
    )
    return f"""## CURRENT REPORT
{report}

## CORRECTIONS TO APPLY (apply ONLY these; keep everything else verbatim)
{chr(10).join(corrections)}

Output ONLY the edited report as one continuous paragraph."""


def build_change_validation_user(
    report: str, corrections: dict[str, ChangeState]
) -> str:
    lines = "\n".join(
        f"- {finding}: {change.value}" for finding, change in corrections.items()
    )
    return f"""## REPORT
{report}

## FINDINGS -- make each finding's temporal change explicit
{lines}

Edited report:"""
