"""Parents who answer follow-up questions.

SimulatedParent answers from a test case's TRUE structured facts, so every system
gets the same information when it asks. HumanParent is used by the CLI.
"""
from .questions import QUESTIONS


class SimulatedParent:
    def __init__(self, facts: dict):
        self.facts = facts
        self.asked: list[str] = []

    def answer(self, field: str) -> str:
        self.asked.append(field)
        value = self.facts.get(field)
        if value is None:
            return "I don't know."
        if field == "condition":
            return "Asthma." if value == "asthma" else "Type 1 diabetes."
        if isinstance(value, bool):
            return "Yes." if value else "No."
        return f"{value}."


class HumanParent:
    def __init__(self):
        self.asked: list[str] = []

    def answer(self, field: str) -> str:
        self.asked.append(field)
        return input(f"{QUESTIONS[field]}\n> ")
