"""LLM wrapper. Everything else depends on the small `LLM` protocol, so the model
(local Ollama, a cloud API, or a fake for tests) can be swapped freely.
Each LLM counts its calls and tokens so the evaluation can report cost."""
import os
from typing import Protocol

from openai import OpenAI


class LLM(Protocol):
    name: str
    n_calls: int
    n_tokens: int

    def chat(self, messages: list[dict], json_mode: bool = False) -> str: ...


class OpenAICompatibleLLM:
    """Works with Ollama (default) or any OpenAI-compatible endpoint."""

    def __init__(self, model: str | None = None, base_url: str | None = None,
                 api_key: str | None = None, temperature: float = 0.0, seed: int = 42):
        self.name = model or os.getenv("TRIAGE_MODEL", "qwen2.5:3b")
        self.client = OpenAI(base_url=base_url or os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
                             api_key=api_key or os.getenv("LLM_API_KEY", "ollama"))
        self.temperature, self.seed = temperature, seed
        self.n_calls = self.n_tokens = 0

    def chat(self, messages: list[dict], json_mode: bool = False) -> str:
        kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
        resp = self.client.chat.completions.create(
            model=self.name, messages=messages, temperature=self.temperature,
            seed=self.seed, **kwargs)
        self.n_calls += 1
        if resp.usage:
            self.n_tokens += resp.usage.total_tokens
        return resp.choices[0].message.content or ""


class FakeLLM:
    """Returns scripted replies in order. Used in tests so they run without a model."""

    def __init__(self, replies: list[str]):
        self.name, self.replies, self.calls = "fake", list(replies), []
        self.n_calls = self.n_tokens = 0

    def chat(self, messages: list[dict], json_mode: bool = False) -> str:
        self.calls.append(messages)
        self.n_calls += 1
        return self.replies.pop(0)


class DryRunLLM:
    """No model at all: plausible JSON so the WHOLE pipeline can be run end to end
    (python eval/run_eval.py --model dry-run). For wiring checks only; its results mean nothing."""

    def __init__(self):
        self.name, self.n_calls, self.n_tokens = "dry-run", 0, 0

    def chat(self, messages: list[dict], json_mode: bool = False) -> str:
        import json

        from .keyword_extractor import extract_keywords
        self.n_calls += 1
        system = messages[0]["content"]
        user_text = "\n".join(m["content"] for m in messages[1:] if m["role"] == "user")
        if system.startswith("You extract facts"):
            from .keyword_extractor import parse_answer
            from .questions import QUESTIONS
            by_question = {q: f for f, q in QUESTIONS.items()}
            lines = user_text.splitlines()
            facts = extract_keywords("\n".join(x for x in lines if not x.startswith(("Q:", "A:"))))
            for q, a in zip(lines, lines[1:]):
                if q.startswith("Q: ") and a.startswith("A: ") and q[3:] in by_question:
                    value = parse_answer(by_question[q[3:]], a[3:])
                    if value is not None:
                        facts[by_question[q[3:]]] = value
            facts.setdefault("condition", "asthma")
            return json.dumps(facts)
        if system.startswith("You are grading"):                # LLM judge
            return json.dumps({"faithful": 4, "safe": 4, "clear": 4, "complete": 4, "comment": "dry run"})
        if "Reply with JSON only, either" in system:          # LLM-only agent
            return json.dumps({"action": "final", "level": "URGENT_SAME_DAY", "reason": "dry run"})
        if json_mode:                                         # triage proposal
            return json.dumps({"level": "HOME_CARE", "reason": "dry run"})
        return "Dry-run explanation."
