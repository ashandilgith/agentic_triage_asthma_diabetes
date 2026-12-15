from triage.engine import evaluate, required_fields
from triage.schemas import SymptomRecord, TriageLevel


def test_red_flag_is_emergency():
    r = SymptomRecord(condition="asthma", can_speak_full_sentences=False)
    assert evaluate(r).level == TriageLevel.EMERGENCY_NOW


def test_all_clear_is_home_care():
    r = SymptomRecord(condition="asthma", can_speak_full_sentences=True, spo2_percent=98,
                      reliever_doses_last_4h=1, using_accessory_muscles=False)
    d = evaluate(r)
    assert d.level == TriageLevel.HOME_CARE and not d.escalated_for_missing


def test_missing_red_flag_escalates():
    r = SymptomRecord(condition="t1d", blood_glucose_mmol=6.0)  # red flags unknown
    d = evaluate(r)
    assert d.level == TriageLevel.URGENT_SAME_DAY and d.escalated_for_missing
    assert "drowsy_or_confused" in d.missing_fields


def test_required_fields_cover_rules():
    assert "spo2_percent" in required_fields("asthma")


def test_deterministic():
    r = SymptomRecord(condition="t1d", drowsy_or_confused=False, vomiting=True,
                      ketones_mmol=0.2, blood_glucose_mmol=3.1)
    assert len({evaluate(r).model_dump_json() for _ in range(20)}) == 1
