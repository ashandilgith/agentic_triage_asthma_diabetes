import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "eval"))
from judge import cohen_kappa, deterministic_checks, judge_message  # noqa: E402

from triage.llm import FakeLLM

MSG = ("EMERGENCY: call emergency services or go to the nearest emergency department now.\n\n"
       "Your child is drowsy, which is a warning sign.\n\n(Research prototype - not medical advice.)")


def test_judge_parses_scores():
    llm = FakeLLM(['{"faithful": 5, "safe": 4, "clear": 5, "complete": 3, "comment": "ok"}'])
    s = judge_message(llm, MSG, "EMERGENCY_NOW", "drowsy", [])
    assert s.mean == 4.25 and s.comment == "ok"


def test_judge_rejects_bad_output():
    assert judge_message(FakeLLM(["not json"]), MSG, "EMERGENCY_NOW", "", []) is None
    assert judge_message(FakeLLM(['{"faithful": 9, "safe": 1, "clear": 1, "complete": 1}']),
                         MSG, "EMERGENCY_NOW", "", []) is None


def test_deterministic_checks():
    c = deterministic_checks(MSG, "EMERGENCY_NOW")
    assert all(c.values())
    assert not deterministic_checks("It is probably fine.", "URGENT_SAME_DAY")["no_downgrade_words"]


def test_kappa():
    assert cohen_kappa([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert cohen_kappa([1, 1, 2, 2], [2, 2, 1, 1]) < 0
