import json

import pytest

from triage.llm import FakeLLM
from triage.mcp_client import rules_session
from triage.parent import SimulatedParent
from triage.schemas import TriageLevel as L
from triage.systems import HybridSystem, OracleReference, RulesOnlySystem

CASES = [json.loads(line) for line in open("data/cases_dev.jsonl")]


async def test_rules_only_uses_no_llm_and_is_deterministic():
    case = CASES[0]
    async with rules_session() as s:
        a = RulesOnlySystem(s)
        r1 = await a.run(case["text"], SimulatedParent(case["structured"]))
        r2 = await a.run(case["text"], SimulatedParent(case["structured"]))
    assert r1.level == r2.level == L.EMERGENCY_NOW and r1.llm_calls == 0


async def test_rules_only_asks_condition_when_text_has_none():
    async with rules_session() as s:
        r = await RulesOnlySystem(s).run("my child is unwell", SimulatedParent(
            {"condition": "t1d", "drowsy_or_confused": True}))
    assert r.questions[0] == "condition" and r.level == L.EMERGENCY_NOW


def _hybrid_llm(record: dict, proposal: str) -> FakeLLM:
    return FakeLLM([json.dumps(record), json.dumps({"level": proposal, "reason": "x"})])


FULL_T1D = {"condition": "t1d", "drowsy_or_confused": True, "vomiting": False,
            "ketones_mmol": 0.1, "blood_glucose_mmol": 6.0}


async def test_hybrid_rules_stop_an_unsafe_llm_downgrade():
    async with rules_session() as s:
        r = await HybridSystem(_hybrid_llm(FULL_T1D, "HOME_CARE"), s).run("x", SimulatedParent(FULL_T1D))
    assert r.level == L.EMERGENCY_NOW and r.trace["override"] == "rules_held"


async def test_hybrid_llm_may_escalate_under_max_policy_only():
    calm = {**FULL_T1D, "drowsy_or_confused": False}
    async with rules_session() as s:
        up = await HybridSystem(_hybrid_llm(calm, "URGENT_SAME_DAY"), s).run("x", SimulatedParent(calm))
        held = await HybridSystem(_hybrid_llm(calm, "URGENT_SAME_DAY"), s, policy="rules_final").run(
            "x", SimulatedParent(calm))
    assert up.level == L.URGENT_SAME_DAY and up.trace["override"] == "llm_escalated"
    assert held.level == L.HOME_CARE


async def test_hybrid_fails_safe_when_extraction_fails():
    async with rules_session() as s:
        r = await HybridSystem(FakeLLM(["nonsense"] * 3), s).run("x", SimulatedParent({}))
    assert r.level == L.URGENT_SAME_DAY and "fail_safe" in r.trace


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
async def test_oracle_matches_dev_gold(case):
    ref = await OracleReference().run_on_facts(case["structured"])
    assert ref.level.name == case["gold_level"]
