"""Shared clinical vocabularies used by the inference pipeline."""

from __future__ import annotations

CHEXPERT_FINDINGS: tuple[str, ...] = (
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
    "No Finding",
)

DISEASE_FINDINGS: tuple[str, ...] = CHEXPERT_FINDINGS[:-2]

CLASSIFICATION_EXPERTS: tuple[str, ...] = (
    "convnext",
    "rad_dino",
    "chexfound",
)

GENERATIVE_EXPERTS: tuple[str, ...] = (
    "medgemma",
    "priorrg",
    "chexagent",
    "maira2",
)

DIAGNOSIS_PROMPT_KEYS: dict[str, str] = {
    "convnext": "cn",
    "rad_dino": "rd",
    "chexfound": "cf",
    "medgemma": "mg",
    "priorrg": "pr",
    "chexagent": "cx",
    "maira2": "mr",
}

# Growth rate and the shortest interval over which a finding can resolve.
TEMPORAL_DYNAMICS: dict[str, tuple[str, str]] = {
    "Enlarged Cardiomediastinum": ("slow", "no-resolve"),
    "Cardiomegaly": ("slow", "no-resolve"),
    "Lung Opacity": ("moderate", "resolve>=14d"),
    "Lung Lesion": ("slow", "resolve>=90d"),
    "Edema": ("fast", "resolve>=0.5d"),
    "Consolidation": ("moderate", "resolve>=14d"),
    "Pneumonia": ("moderate", "resolve>=14d"),
    "Atelectasis": ("fast", "resolve>=0.5d"),
    "Pneumothorax": ("fast", "resolve>=0.5d"),
    "Pleural Effusion": ("moderate", "resolve>=1d"),
    "Pleural Other": ("slow", "no-resolve"),
    "Fracture": ("slow", "no-resolve"),
}

# Report surface forms used to locate the sentence a committed change belongs to.
FINDING_SYNONYMS: dict[str, tuple[str, ...]] = {
    "Enlarged Cardiomediastinum": (
        "enlarged cardiomediastinum",
        "widened mediastinum",
        "cardiomediastinal silhouette",
    ),
    "Cardiomegaly": (
        "cardiomegaly",
        "enlarged cardiac silhouette",
        "enlarged heart",
        "heart size",
        "cardiac silhouette",
    ),
    "Lung Opacity": (
        "lung opacity",
        "pulmonary opacity",
        "opacity",
        "opacities",
        "opacification",
    ),
    "Lung Lesion": (
        "lung lesion",
        "pulmonary nodule",
        "lung nodule",
        "nodule",
        "pulmonary mass",
        "mass",
    ),
    "Edema": ("edema", "pulmonary edema", "vascular congestion"),
    "Consolidation": ("consolidation",),
    "Pneumonia": ("pneumonia",),
    "Atelectasis": ("atelectasis", "subsegmental opacity"),
    "Pneumothorax": ("pneumothorax",),
    "Pleural Effusion": ("pleural effusion", "pleural effusions", "pleural fluid"),
    "Pleural Other": ("pleural thickening", "pleural plaque", "pleural scarring"),
    "Fracture": ("fracture", "fractures"),
}

# A change cue governed by one of these does not assert the change.
NEGATION_CUES: frozenset[str] = frozenset(
    {"no", "not", "without", "never", "absent", "free", "negative"}
)

CHANGE_CUES: dict[str, tuple[str, ...]] = {
    "new": ("new", "newly developed", "interval development"),
    "increased": (
        "increased",
        "interval increase",
        "worsened",
        "worsening",
        "progressed",
    ),
    "stable": (
        "stable",
        "unchanged",
        "persistent",
        "persists",
        "again seen",
        "redemonstrated",
        "as before",
    ),
    "decreased": (
        "decreased",
        "interval decrease",
        "improved",
        "interval improvement",
        "improving",
        "less",
    ),
    "resolved": ("resolved", "cleared", "no longer seen"),
}
