import json

from strive.constants import CHEXPERT_FINDINGS, DISEASE_FINDINGS
from strive.training.data import (
    build_attribute_examples,
    build_diagnosis_examples,
    build_temporal_examples,
    build_temporal_reinforcement_examples,
)
from strive.schemas import ChangeState


def _evidence(study_id, positive):
    return {
        "study_id": study_id,
        "view": "PA",
        "image_path": f"images/{study_id}.jpg",
        "expert_evidence": {
            finding: {
                "convnext": 0.8 if finding in positive else 0.1,
                "rad_dino": 0.8 if finding in positive else 0.1,
                "chexfound": 0.8 if finding in positive else 0.1,
                "medgemma": 1.0 if finding in positive else 0.0,
                "priorrg": 1.0 if finding in positive else 0.0,
                "chexagent": 1.0 if finding in positive else 0.0,
                "maira2": 1.0 if finding in positive else 0.0,
            }
            for finding in CHEXPERT_FINDINGS
        },
        "report_stance": {
            finding: ("POS" if finding in positive else "NEG")
            for finding in DISEASE_FINDINGS
        },
    }


def _diagnosis(positive):
    return {
        finding: ("POS" if finding in positive else "NEG")
        for finding in CHEXPERT_FINDINGS
    }


def _temporal_record():
    return {
        "prior": _evidence("prior-study", {"Cardiomegaly"}),
        "current": _evidence("current-study", {"Cardiomegaly", "Edema"}),
        "prior_report": "Stable cardiomegaly.",
        "current_report": "Cardiomegaly and pulmonary edema.",
        "time_gap_days": 7,
        "prior_diagnosis": _diagnosis({"Cardiomegaly"}),
        "current_diagnosis": _diagnosis({"Cardiomegaly", "Edema"}),
        "changes": {"Edema": "new", "Cardiomegaly": "stable"},
    }


def _write(path, records):
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )


def test_diagnosis_targets_cover_every_finding(tmp_path):
    path = tmp_path / "diagnosis.jsonl"
    _write(
        path,
        [{"study": _evidence("s", {"Edema"}), "states": _diagnosis({"Edema"})}],
    )
    example = build_diagnosis_examples(path)[0]
    assert json.loads(example.completion)["Edema"] == "POS"
    assert len(json.loads(example.completion)) == len(CHEXPERT_FINDINGS)
    assert "- Edema: [PA] cn=0.8000" in example.user_prompt


def test_attribute_targets_keep_the_modifier_phrase(tmp_path):
    path = tmp_path / "attribute.jsonl"
    _write(
        path,
        [
            {
                "image_path": "images/s.jpg",
                "finding": "Pleural Effusion",
                "characterization": "Small Right",
            },
            {
                "image_path": "images/s.jpg",
                "finding": "Cardiomegaly",
                "characterization": "none",
            },
        ],
    )
    examples = build_attribute_examples(path)
    assert examples[0].completion == "small right"
    assert examples[0].image_path.name == "s.jpg"
    assert examples[1].completion == "none"


def test_time_reversed_augmentation_swaps_the_direction_and_the_labels(tmp_path):
    path = tmp_path / "temporal.jsonl"
    _write(path, [_temporal_record()])

    forward = build_temporal_examples(path, augment=False)
    assert len(forward) == 1
    assert "DIRECTION: PRIOR -> CURRENT" in forward[0].user_prompt
    assert 'PRIOR-STUDY REPORT: "Stable cardiomegaly."' in forward[0].user_prompt
    assert '{"finding":"Edema","direction":"new"}' in forward[0].completion

    augmented = build_temporal_examples(path, augment=True)
    assert len(augmented) == 2
    reversed_example = augmented[1]
    assert "DIRECTION: CURRENT -> PRIOR" in reversed_example.user_prompt
    assert (
        'CURRENT-STUDY REPORT: "Cardiomegaly and pulmonary edema."'
        in reversed_example.user_prompt
    )
    assert '{"finding":"Edema","direction":"resolved"}' in reversed_example.completion
    assert '{"finding":"Cardiomegaly","direction":"stable"}' in reversed_example.completion


def test_rationale_states_each_committed_change_without_contradiction(tmp_path):
    path = tmp_path / "temporal.jsonl"
    _write(path, [_temporal_record()])
    completion = build_temporal_examples(path, augment=False)[0].completion
    rationale = completion.split("<think>")[1].split("</think>")[0]
    assert "which reads as new." in rationale
    assert "which reads as stable." in rationale
    assert "over 7 days" in rationale
    for label in ("increased", "decreased", "resolved"):
        assert f"reads as {label}." not in rationale


def test_reinforcement_examples_carry_the_target_states(tmp_path):
    path = tmp_path / "temporal.jsonl"
    _write(path, [_temporal_record()])
    examples = build_temporal_reinforcement_examples(path)
    assert len(examples) == 1
    assert examples[0].target["Edema"] == ChangeState.NEW
    assert examples[0].target["Pneumonia"] == ChangeState.NONE
