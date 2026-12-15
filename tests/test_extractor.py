import pytest

from triage.keyword_extractor import detect_condition, extract_keywords, parse_answer


@pytest.mark.parametrize("text,expected", [
    ("can only say two or three words", {"can_speak_full_sentences": False}),
    ("the oximeter says 89%", {"spo2_percent": 89}),
    ("used inhaler three times in the last 4 hours", {"reliever_doses_last_4h": 3}),
    ("isn't vomiting but feels sick", {"vomiting": False}),
    ("vomiting since lunch and ketones are 2.1", {"vomiting": True, "ketones_mmol": 2.1}),
    ("high readings all day, 18-19", {"blood_glucose_mmol": 18.5}),
    ("sugar reading 3.2, awake and talking", {"blood_glucose_mmol": 3.2, "drowsy_or_confused": False}),
    ("no ketones, totally alert", {"ketones_mmol": 0.0, "drowsy_or_confused": False}),
])
def test_extracts(text, expected):
    got = extract_keywords(text)
    assert {k: got.get(k) for k in expected} == expected


def test_condition():
    assert detect_condition("blue inhaler") == "asthma"
    assert detect_condition("T1D son") == "t1d"
    assert detect_condition("my child is unwell") is None


@pytest.mark.parametrize("field,answer,value", [
    ("vomiting", "Yes.", True), ("vomiting", "No.", False), ("vomiting", "I don't know.", None),
    ("spo2_percent", "93.", 93), ("reliever_doses_last_4h", "three", 3),
    ("blood_glucose_mmol", "5.8.", 5.8), ("condition", "Type 1 diabetes.", "t1d"),
])
def test_parse_answer(field, answer, value):
    assert parse_answer(field, answer) == value
