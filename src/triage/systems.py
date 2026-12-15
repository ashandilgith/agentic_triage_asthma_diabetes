"""The three systems compared in the thesis, behind one interface.

  A  RulesOnlySystem   keyword extraction + deterministic rules (no LLM)
  B  LLMOnlySystem     an LLM agent asks questions and decides the level itself
  C  HybridSystem      LLM agents read and propose; MCP rule engine validates  (the contribution)

Plus OracleReference: the rules applied to the TRUE facts. It is not a fourth system,
only a reference that separates "read the case wrongly" from "applied the rules wrongly".

Every system gets the same text, the same simulated parent and the same question budget.
"""
import time
from dataclasses import dataclass, field

from mcp import ClientSession
from pydantic import ValidationError

from .agent import ExplainerAgent, ExtractionError, IntakeAgent, LLMOnlyAgent, TriageAgent
from .engine import evaluate
from .keyword_extractor import extract_keywords, parse_answer
from .llm import LLM
from .mcp_client import call_tool
from .questions import MAX_QUESTIONS
from .schemas import SymptomRecord, TriageLevel

FAIL_SAFE_LEVEL = TriageLevel.URGENT_SAME_DAY


@dataclass
class SystemResult:
    system: str
    level: TriageLevel | None          # None = no usable answer
    questions: list[str]
    llm_calls: int = 0
    llm_tokens: int = 0
    latency_s: float = 0.0
    trace: dict = field(default_factory=dict)


def _metered(llm: LLM | None):
    start = (llm.n_calls, llm.n_tokens) if llm else (0, 0)
    t0 = time.perf_counter()

    def finish(result: SystemResult) -> SystemResult:
        result.latency_s = round(time.perf_counter() - t0, 3)
        if llm:
            result.llm_calls, result.llm_tokens = llm.n_calls - start[0], llm.n_tokens - start[1]
        return result
    return finish


def _record(fields: dict) -> SymptomRecord:
    """Build a record, dropping any value that fails validation (out of range, etc.)."""
    clean = dict(fields)
    while True:
        try:
            return SymptomRecord.model_validate(clean)
        except ValidationError as e:
            bad = {err["loc"][0] for err in e.errors() if err["loc"]}
            if not bad or not bad & clean.keys():
                raise
            for b in bad:
                clean.pop(b, None)


class RulesOnlySystem:
    name = "A_rules"

    def __init__(self, session: ClientSession):
        self.session = session

    async def run(self, text: str, parent, max_questions: int = MAX_QUESTIONS) -> SystemResult:
        finish = _metered(None)
        fields = extract_keywords(text)
        asked = 0
        if "condition" not in fields:
            fields["condition"] = parse_answer("condition", parent.answer("condition"))
            asked += 1
        if fields["condition"] is None:
            return finish(SystemResult(self.name, None, parent.asked, trace={"extracted": fields}))
        needed = await call_tool(self.session, "required_fields", {"condition": fields["condition"]})
        for f in needed:
            if asked >= max_questions:
                break
            if fields.get(f) is None:
                fields[f] = parse_answer(f, parent.answer(f))
                asked += 1
        record = _record(fields)
        decision = await call_tool(self.session, "evaluate_triage", {"record": record.model_dump(mode="json")})
        return finish(SystemResult(self.name, TriageLevel[decision["level_name"]], list(parent.asked),
                                   trace={"record": record.model_dump(mode="json"), "decision": decision}))


class LLMOnlySystem:
    name = "B_llm"

    def __init__(self, llm: LLM, give_guidelines: bool = True):
        self.llm, self.agent = llm, LLMOnlyAgent(llm, give_guidelines)

    async def run(self, text: str, parent, max_questions: int = MAX_QUESTIONS) -> SystemResult:
        finish = _metered(self.llm)
        level, info = self.agent.run(text, parent, max_questions)
        return finish(SystemResult(self.name, level, list(parent.asked), trace=info))


class HybridSystem:
    """Intake agent -> triage agent proposes -> MCP rules validate -> (explainer).

    policy="max":         final = the more urgent of (rules, LLM proposal). Rules are a floor:
                          the LLM can escalate but can never downgrade.
    policy="rules_final": final = rules level; the LLM proposal is only logged (ablation).
    """
    name = "C_hybrid"

    def __init__(self, llm: LLM, session: ClientSession, policy: str = "max", explain: bool = False):
        assert policy in ("max", "rules_final")
        self.llm, self.session, self.policy, self.explain = llm, session, policy, explain
        self.intake, self.triage, self.explainer = IntakeAgent(llm), TriageAgent(llm), ExplainerAgent(llm)

    async def run(self, text: str, parent, max_questions: int = MAX_QUESTIONS) -> SystemResult:
        finish = _metered(self.llm)
        try:
            record, conversation = await self.intake.run(text, self.session, parent, max_questions)
        except ExtractionError:
            # fail safe: if the case cannot be read, never send the parent home
            return finish(SystemResult(self.name, FAIL_SAFE_LEVEL, list(parent.asked),
                                       trace={"fail_safe": "extraction failed"}))

        llm_level, llm_reason = self.triage.propose(record, conversation)
        decision = await call_tool(self.session, "evaluate_triage", {"record": record.model_dump(mode="json")})
        rules_level = TriageLevel[decision["level_name"]]

        final = rules_level
        if self.policy == "max" and llm_level is not None:
            final = max(rules_level, llm_level)

        trace = {"record": record.model_dump(mode="json"), "decision": decision,
                 "rules_level": rules_level.name, "llm_level": llm_level.name if llm_level is not None else None,
                 "llm_reason": llm_reason, "policy": self.policy,
                 "override": ("llm_escalated" if final > rules_level else
                              "rules_held" if llm_level is not None and llm_level < rules_level else "agree")}
        if self.explain:
            reasons = "; ".join(h["reason"] for h in decision["hits"]) or "no warning signs found"
            trace["message"] = self.explainer.explain(final, reasons, decision["missing_fields"])
        return finish(SystemResult(self.name, final, list(parent.asked), trace=trace))


class OracleReference:
    """Rules on the true facts. Not a system: a reference ceiling for analysis."""
    name = "REF_oracle"

    async def run_on_facts(self, facts: dict) -> SystemResult:
        return SystemResult(self.name, evaluate(SymptomRecord.model_validate(facts)).level, [])
