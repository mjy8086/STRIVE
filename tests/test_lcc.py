import json

import pytest

from strive.constants import CHEXPERT_FINDINGS
from strive.evaluation.lcc import (
    LCC_FINDINGS,
    SCORED_FINDINGS,
    ChangeProposition,
    ChangePropositionExtractor,
    bootstrap_lcc,
    compute_lcc,
    mentions_comparison,
    parse_propositions,
)


def _proposition(finding, label, **fields):
    return ChangeProposition(finding=finding, label=label, **fields)


def test_the_extractor_covers_the_chexpert_findings_that_can_change():
    assert set(LCC_FINDINGS) == set(CHEXPERT_FINDINGS) - {"No Finding"}
    assert set(SCORED_FINDINGS) == set(LCC_FINDINGS) - {"Support Devices"}


class ExtractorBackend:
    def __init__(self, responses):
        self.responses = list(responses)
        self.budgets = []

    def complete(self, system_prompt, user_prompt, max_new_tokens):
        self.budgets.append(max_new_tokens)
        return self.responses.pop(0)


def test_reports_without_a_comparison_cue_are_not_sent_to_the_model():
    backend = ExtractorBackend([])
    extractor = ChangePropositionExtractor(backend)
    assert extractor.extract("The heart size is normal.") == []
    assert backend.budgets == []


def test_truncated_extraction_is_retried_with_a_larger_budget():
    payload = json.dumps(
        [
            {
                "finding": "Pleural Effusion",
                "label": "increased",
                "evidence_span": "increased pleural effusion",
                "change_cue": "increased",
                "mention": "pleural effusion",
                "laterality": "right",
                "region": "",
            }
        ]
    )
    backend = ExtractorBackend([("[", "length"), (payload, "stop")])
    extractor = ChangePropositionExtractor(backend, max_new_tokens=1024)
    propositions = extractor.extract("Increased right pleural effusion since the prior study.")
    assert backend.budgets == [1024, 2048]
    assert [(p.finding, p.label) for p in propositions] == [
        ("Pleural Effusion", "increased")
    ]


def test_extraction_keeps_only_the_allowed_findings_and_rejects_unknown_labels():
    payload = json.dumps(
        [
            {"finding": "Pleural Effusion", "label": "stable"},
            {"finding": "Pulmonary Embolism", "label": "new"},
        ]
    )
    assert [p.finding for p in parse_propositions(payload)] == ["Pleural Effusion"]
    with pytest.raises(ValueError):
        parse_propositions(json.dumps([{"finding": "Edema", "label": "bigger"}]))


def test_comparison_screen_accepts_change_language():
    assert mentions_comparison("Unchanged cardiomegaly.")
    assert mentions_comparison("Pulmonary edema persists.")
    assert mentions_comparison("No significant change.")
    assert not mentions_comparison("Lungs are clear.")


def test_an_omitted_change_counts_as_a_miss():
    references = {
        "a": [_proposition("Edema", "increased"), _proposition("Atelectasis", "stable")]
    }
    predictions = {"a": [_proposition("Edema", "new")]}
    score = compute_lcc(references, predictions)
    # new and increased share the worsening direction, so only the coarse level agrees.
    assert score.coarse == pytest.approx(1 / 3)
    assert score.fine == pytest.approx(0.0)
    assert score.reference_propositions == 2


def _every_label():
    return [
        _proposition("Edema", "new"),
        _proposition("Atelectasis", "increased"),
        _proposition("Pleural Effusion", "decreased"),
        _proposition("Pneumothorax", "resolved"),
        _proposition("Cardiomegaly", "stable"),
    ]


def test_exact_agreement_scores_one_at_both_levels():
    references = {"a": _every_label()}
    predictions = {"a": _every_label()}
    score = compute_lcc(references, predictions)
    assert score.coarse == pytest.approx(1.0)
    assert score.fine == pytest.approx(1.0)


def test_support_devices_are_outside_the_scored_findings():
    references = {"a": [_proposition("Support Devices", "new")]}
    score = compute_lcc(references, {"a": []})
    assert score.reference_propositions == 0


def test_each_candidate_is_consumed_once():
    references = {
        "a": [_proposition("Edema", "increased"), _proposition("Edema", "stable")]
    }
    predictions = {"a": [_proposition("Edema", "increased")]}
    score = compute_lcc(references, predictions)
    assert score.fine == pytest.approx(1 / 5)


def test_a_study_without_a_prediction_scores_every_reference_as_a_miss():
    score = compute_lcc({"a": _every_label()}, {})
    assert score.coarse == pytest.approx(0.0)
    assert score.fine == pytest.approx(0.0)
    assert score.reference_propositions == 5


def _worked_example():
    references = {
        "s1": [
            _proposition("Pleural Effusion", "increased"),
            _proposition("Edema", "new"),
            _proposition("Cardiomegaly", "stable"),
        ],
        "s2": [_proposition("Pneumothorax", "resolved")],
    }
    predictions = {
        "s1": [
            _proposition("Pleural Effusion", "increased"),
            _proposition("Edema", "increased"),
        ],
        "s2": [_proposition("Pneumothorax", "decreased")],
    }
    return references, predictions


def test_per_label_scores_and_omission_rate_follow_the_worked_example():
    score = compute_lcc(*_worked_example())

    assert score.fine == pytest.approx(2 / 15)
    assert score.coarse == pytest.approx(2 / 3)
    assert score.fine_per_label == pytest.approx(
        {"new": 0.0, "increased": 2 / 3, "decreased": 0.0, "resolved": 0.0, "stable": 0.0}
    )
    assert score.coarse_per_label == pytest.approx(
        {"increased": 1.0, "decreased": 1.0, "stable": 0.0}
    )
    assert score.omission_rate == pytest.approx(1 / 4)


def test_bootstrap_is_reproducible_and_brackets_the_point_estimate():
    references, predictions = _worked_example()
    baseline = {study_id: [] for study_id in references}

    first = bootstrap_lcc(references, predictions, resamples=200, seed=3, baseline=baseline)
    second = bootstrap_lcc(references, predictions, resamples=200, seed=3, baseline=baseline)

    assert first == second
    assert set(first) == {"LCC-C", "LCC-F", "delta LCC-C", "delta LCC-F"}
    for interval in first.values():
        assert interval.lower <= interval.upper
    assert first["LCC-C"].estimate == pytest.approx(2 / 3)
    assert first["delta LCC-C"].estimate == pytest.approx(2 / 3)
