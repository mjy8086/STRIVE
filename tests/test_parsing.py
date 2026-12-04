import json

from strive.constants import CHEXPERT_FINDINGS
from strive.parsing import (
    parse_attribute_response,
    parse_diagnosis_response,
    parse_temporal_response,
)
from strive.schemas import ChangeState, DiagnosisState


def test_diagnosis_parser_requires_all_findings():
    response = json.dumps(
        {
            finding: "POS" if finding == "Cardiomegaly" else "NEG"
            for finding in CHEXPERT_FINDINGS
        }
    )
    parsed = parse_diagnosis_response(response)
    assert parsed["Cardiomegaly"] == DiagnosisState.POS
    assert parsed["Edema"] == DiagnosisState.NEG


def test_attribute_parser_preserves_open_vocabulary():
    parsed = parse_attribute_response("subtle left juxtaphrenic")
    assert parsed is not None
    assert parsed.text == "subtle left juxtaphrenic"
    assert parsed.laterality == "left"
    assert parsed.region == "subtle juxtaphrenic"


def test_attribute_parser_accepts_none():
    assert parse_attribute_response("none") is None


def test_temporal_parser_fills_unlisted_findings_with_none():
    response = (
        "<think>Interval evidence supports a new opacity.</think><answer>"
        '[{"finding":"Lung Opacity","direction":"new"}]</answer>'
    )
    parsed = parse_temporal_response(response)
    assert parsed["Lung Opacity"] == ChangeState.NEW
    assert parsed["Edema"] == ChangeState.NONE
