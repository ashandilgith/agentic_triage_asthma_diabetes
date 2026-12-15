import json

from triage.agent import IntakeAgent, LLMOnlyAgent
from triage.llm import FakeLLM
from triage.mcp_client import rules_session
from triage.parent import SimulatedParent
from triage.schemas import TriageLevel


async def test_intake_retries_and_asks_followup():
    partial = json.dumps({"condition": "asthma", "age_years": 7})
    complete = json.dumps({"condition": "asthma", "age_years": 7, "can_speak_full_sentences": False})
    llm = FakeLLM(["not json at all", partial, complete, complete, complete, complete])
    parent = SimulatedParent({"condition": "asthma", "can_speak_full_sentences": False})
    async with rules_session() as s:
        record, convo = await IntakeAgent(llm).run("My 7yo is wheezing", s, parent, max_questions=1)
    assert parent.asked == ["can_speak_full_sentences"]
    assert record.can_speak_full_sentences is False and "Q:" in convo


async def test_intake_never_repeats_a_question():
    rec = json.dumps({"condition": "t1d"})
    llm = FakeLLM([rec] * 10)
    parent = SimulatedParent({"condition": "t1d"})   # parent knows nothing else
    async with rules_session() as s:
        await IntakeAgent(llm).run("diabetic child unwell", s, parent, max_questions=4)
    assert len(parent.asked) == len(set(parent.asked)) == 4


def test_llm_only_agent_asks_then_decides():
    llm = FakeLLM(['{"action": "ask", "field": "spo2_percent"}',
                   '{"action": "final", "level": "EMERGENCY_NOW", "reason": "low oxygen"}'])
    parent = SimulatedParent({"spo2_percent": 88})
    level, info = LLMOnlyAgent(llm).run("asthma, wheezy", parent)
    assert level == TriageLevel.EMERGENCY_NOW and parent.asked == ["spo2_percent"]
    assert any("Parent: 88" in m["content"] for m in llm.calls[-1])   # the answer reached the model


def test_llm_only_agent_gives_up_cleanly():
    llm = FakeLLM(["rubbish"] * 5)
    level, _ = LLMOnlyAgent(llm).run("asthma", SimulatedParent({}))
    assert level is None and llm.n_calls == 3


def test_llm_only_agent_respects_question_budget():
    llm = FakeLLM(['{"action": "ask", "field": "vomiting"}'] * 3 + ['{"level": "GP_48H"}'])
    parent = SimulatedParent({"vomiting": False})
    level, info = LLMOnlyAgent(llm).run("t1d", parent, max_questions=2)
    assert len(parent.asked) == 2 and level == TriageLevel.GP_48H
