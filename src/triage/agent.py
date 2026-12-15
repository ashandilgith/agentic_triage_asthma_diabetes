"""LLM agents used by Systems B and C.

Agents (each a separate prompt with one job):
  IntakeAgent      - free text -> typed SymptomRecord; asks follow-ups for missing fields   (C)
  TriageAgent      - proposes a triage level from a record + text                          (C)
  LLMOnlyAgent     - converses with the parent and decides the level on its own            (B)
  ExplainerAgent   - explains a FIXED decision to the parent                               (C, CLI)
The rule engine is reached only through MCP tools (required_fields, evaluate_triage).
"""
import json
import re

from mcp import ClientSession
from pydantic import ValidationError

from .llm import LLM
from .mcp_client import call_tool
from .questions import MAX_QUESTIONS, QUESTIONS
from .rules import rules_as_text
from .schemas import SymptomRecord, TriageLevel

LEVELS = ", ".join(lvl.name for lvl in sorted(TriageLevel, reverse=True))

ACTION = {  # authoritative wording, chosen by the final level - never written by the LLM
    TriageLevel.EMERGENCY_NOW: "EMERGENCY: call emergency services or go to the nearest emergency department now.",
    TriageLevel.URGENT_SAME_DAY: "URGENT: your child needs to be seen by a doctor today.",
    TriageLevel.GP_48H: "See your GP within 48 hours.",
    TriageLevel.HOME_CARE: "Care at home is appropriate for now. Seek help if anything gets worse.",
}


class ExtractionError(Exception):
    pass


def _json(raw: str) -> dict | None:
    """Parse a JSON object, tolerating code fences or text around it."""
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def _level(name) -> TriageLevel | None:
    try:
        return TriageLevel[str(name).strip().upper()]
    except KeyError:
        return None


# --------------------------------------------------------------------------- System C agents
class IntakeAgent:
    SYSTEM = ("You extract facts about a child from a parent's messages. Return ONLY a JSON object "
              "that matches this JSON schema. Use null for anything not clearly stated. Never guess.\n"
              "Schema: {schema}")

    def __init__(self, llm: LLM, max_retries: int = 2):
        self.llm, self.max_retries = llm, max_retries

    def extract(self, text: str) -> SymptomRecord:
        schema = json.dumps(SymptomRecord.model_json_schema())
        messages = [{"role": "system", "content": self.SYSTEM.format(schema=schema)},
                    {"role": "user", "content": text}]
        for _ in range(self.max_retries + 1):
            raw = self.llm.chat(messages, json_mode=True)
            try:
                return SymptomRecord.model_validate_json(raw)
            except ValidationError as e:
                messages += [{"role": "assistant", "content": raw},
                             {"role": "user", "content": f"That JSON was invalid: {e.errors(include_url=False)}. "
                                                         "Return corrected JSON only."}]
        raise ExtractionError("LLM did not return a valid SymptomRecord")

    async def run(self, text: str, session: ClientSession, parent,
                  max_questions: int = MAX_QUESTIONS) -> tuple[SymptomRecord, str]:
        record = self.extract(text)
        needed = await call_tool(session, "required_fields", {"condition": record.condition})
        asked: set[str] = set()
        for _ in range(max_questions):
            missing = [f for f in needed if getattr(record, f) is None and f not in asked]
            if not missing:
                break
            field = missing[0]
            asked.add(field)
            text += f"\nQ: {QUESTIONS[field]}\nA: {parent.answer(field)}"
            record = self.extract(text)
        return record, text


class TriageAgent:
    SYSTEM = ("You are a pediatric triage assistant for children with asthma or type 1 diabetes. "
              f"Choose exactly one urgency level from: {LEVELS}.\nGuidance:\n{{guide}}\n"
              'Return JSON only: {{"level": "<LEVEL>", "reason": "<one sentence>"}}')

    def __init__(self, llm: LLM):
        self.llm = llm

    def propose(self, record: SymptomRecord, conversation: str) -> tuple[TriageLevel | None, str]:
        raw = self.llm.chat([
            {"role": "system", "content": self.SYSTEM.format(guide=rules_as_text(record.condition))},
            {"role": "user", "content": f"Conversation:\n{conversation}\n\nExtracted facts: "
                                        f"{record.model_dump_json(exclude_none=True)}"}], json_mode=True)
        data = _json(raw) or {}
        return _level(data.get("level")), str(data.get("reason", ""))


class ExplainerAgent:
    def __init__(self, llm: LLM):
        self.llm = llm

    def explain(self, level: TriageLevel, reasons: str, missing: list[str]) -> str:
        text = self.llm.chat([
            {"role": "system", "content": "Explain the triage outcome to a worried parent in 2-3 short, "
                                          f"calm sentences. The outcome is FIXED as {level.name}. Do not "
                                          "change it or suggest a less urgent option."},
            {"role": "user", "content": f"Reasons: {reasons}. Missing info: {missing}."}])
        return f"{ACTION[level]}\n\n{text}\n\n(Research prototype - not medical advice.)"


# --------------------------------------------------------------------------- System B agent
class LLMOnlyAgent:
    """Decides by itself. It may 'call' one tool, ask_parent(field), through a JSON protocol
    that works with any chat model (including small local ones without native tool calling)."""

    SYSTEM = ("You are a pediatric triage assistant for children with asthma or type 1 diabetes. "
              f"Decide one urgency level from: {LEVELS}.\n{{guide}}"
              "You may ask the parent up to {n} questions, one per turn, by choosing a field:\n{fields}\n"
              'Reply with JSON only, either {{"action": "ask", "field": "<field>"}} or '
              '{{"action": "final", "level": "<LEVEL>", "reason": "<one sentence>"}}.')

    def __init__(self, llm: LLM, give_guidelines: bool = True):
        self.llm, self.give_guidelines = llm, give_guidelines

    def run(self, text: str, parent, max_questions: int = MAX_QUESTIONS) -> tuple[TriageLevel | None, dict]:
        guide = f"Guidance:\n{rules_as_text()}\n" if self.give_guidelines else ""
        fields = "\n".join(f"- {f}: {q}" for f, q in QUESTIONS.items())
        messages = [{"role": "system", "content": self.SYSTEM.format(guide=guide, n=max_questions, fields=fields)},
                    {"role": "user", "content": text}]
        asked, bad = 0, 0
        while True:
            raw = self.llm.chat(messages, json_mode=True)
            messages.append({"role": "assistant", "content": raw})
            data = _json(raw) or {}
            if data.get("action") == "final" or "level" in data:
                level = _level(data.get("level"))
                if level is not None:
                    return level, {"reason": data.get("reason", ""), "questions": asked}
            elif data.get("action") == "ask" and data.get("field") in QUESTIONS and asked < max_questions:
                asked += 1
                messages.append({"role": "user", "content": f"Parent: {parent.answer(data['field'])}"})
                continue
            bad += 1
            if bad > 2:
                return None, {"reason": "no valid final answer", "questions": asked}
            hint = ("No more questions allowed. " if asked >= max_questions else "") + \
                   'Give your final answer now as JSON: {"action": "final", "level": "<LEVEL>", "reason": "..."}'
            messages.append({"role": "user", "content": hint})
