import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "eval"))
from metrics import mcnemar_exact, summarise  # noqa: E402


def test_under_triage_counted():
    rows = [{"case_id": "c1", "system": "X", "run": 0, "pred": 1, "gold": 3},
            {"case_id": "c1", "system": "X", "run": 1, "pred": 3, "gold": 3}]
    s = summarise(rows, "X")
    assert s["under_triage"] == 0.5 and s["consistency"] == 0.0


def test_mcnemar_identical_is_one():
    assert mcnemar_exact([True, False], [True, False]) == 1.0
