from strive.prompts import (
    ATTRIBUTE_SYSTEM_PROMPT,
    DIAGNOSIS_SYSTEM_PROMPT,
    TEMPORAL_SYSTEM_PROMPT,
    WRITER_SYSTEM_PROMPT,
)


def test_diagnosis_prompt_uses_seven_experts_and_fourteen_findings():
    assert "SEVEN experts" in DIAGNOSIS_SYSTEM_PROMPT
    assert "For EACH of the 14 findings" in DIAGNOSIS_SYSTEM_PROMPT
    assert '"POS"|"UNC"|"NEG"' in DIAGNOSIS_SYSTEM_PROMPT


def test_attribute_prompt_keeps_anatomical_terms_unrestricted():
    assert "not a closed vocabulary" in ATTRIBUTE_SYSTEM_PROMPT
    assert "left retrocardiac" in ATTRIBUTE_SYSTEM_PROMPT
    assert "output exactly 'none'" in ATTRIBUTE_SYSTEM_PROMPT


def test_temporal_and_writer_prompts_preserve_the_input_contract():
    assert "any finding you do not list is assumed unchanged" in TEMPORAL_SYSTEM_PROMPT
    assert "structured clinical state" in WRITER_SYSTEM_PROMPT
    assert "Emulate their STYLE only" in WRITER_SYSTEM_PROMPT
