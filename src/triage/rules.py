"""Rules as DATA, not code paths. Each rule cites its guideline source.

!!! EVERY THRESHOLD BELOW IS AN EXAMPLE PLACEHOLDER, NOT CLINICAL ADVICE. !!!
Replace each value with the figure from the guideline (GINA for asthma, ISPAD
for type 1 diabetes) and put the edition + page in `source`.
"""
from dataclasses import dataclass
from typing import Callable

from .schemas import SymptomRecord, TriageLevel as L

RULES_VERSION = "0.1.0-example"

# EXAMPLE placeholders - replace from guidelines
EX_SPO2_EMERGENCY = 92
EX_RELIEVER_DOSES_URGENT = 3
EX_GLUCOSE_LOW = 4.0
EX_GLUCOSE_HIGH = 14.0
EX_KETONES_HIGH = 1.5


@dataclass(frozen=True)
class Rule:
    id: str
    stage: str                      # which DAG stage runs it
    condition: str                  # "asthma" | "t1d" | "any"
    level: L
    reason: str
    source: str
    needs: tuple[str, ...]          # fields the rule must have to be evaluated
    test: Callable[[SymptomRecord], bool]


RULES: list[Rule] = [
    # ---------- red flags: checked first ----------
    Rule("A-RF-01", "red_flags", "asthma", L.EMERGENCY_NOW,
         "Cannot speak in full sentences", "GINA <edition>, p.<?>",
         ("can_speak_full_sentences",), lambda r: r.can_speak_full_sentences is False),
    Rule("A-RF-02", "red_flags", "asthma", L.EMERGENCY_NOW,
         "Oxygen saturation below threshold", "GINA <edition>, p.<?>",
         ("spo2_percent",), lambda r: r.spo2_percent < EX_SPO2_EMERGENCY),
    Rule("D-RF-01", "red_flags", "t1d", L.EMERGENCY_NOW,
         "Drowsy or confused", "ISPAD 2022, ch.<?>",
         ("drowsy_or_confused",), lambda r: r.drowsy_or_confused is True),
    Rule("D-RF-02", "red_flags", "t1d", L.EMERGENCY_NOW,
         "Vomiting with raised ketones", "ISPAD 2022, ch.<?>",
         ("vomiting", "ketones_mmol"),
         lambda r: r.vomiting is True and r.ketones_mmol >= EX_KETONES_HIGH),
    # ---------- condition checks ----------
    Rule("A-CC-01", "condition_checks", "asthma", L.URGENT_SAME_DAY,
         "Frequent reliever use", "GINA <edition>, p.<?>",
         ("reliever_doses_last_4h",), lambda r: r.reliever_doses_last_4h >= EX_RELIEVER_DOSES_URGENT),
    Rule("A-CC-02", "condition_checks", "asthma", L.URGENT_SAME_DAY,
         "Using accessory muscles", "GINA <edition>, p.<?>",
         ("using_accessory_muscles",), lambda r: r.using_accessory_muscles is True),
    Rule("D-CC-01", "condition_checks", "t1d", L.URGENT_SAME_DAY,
         "Low blood glucose", "ISPAD 2022, ch.<?>",
         ("blood_glucose_mmol",), lambda r: r.blood_glucose_mmol < EX_GLUCOSE_LOW),
    Rule("D-CC-02", "condition_checks", "t1d", L.GP_48H,
         "High blood glucose", "ISPAD 2022, ch.<?>",
         ("blood_glucose_mmol",), lambda r: r.blood_glucose_mmol > EX_GLUCOSE_HIGH),
]


def rules_as_text(condition: str | None = None) -> str:
    """The same rule content as plain text, given to the LLM-based systems so that
    every system has the same clinical knowledge (only HOW it is applied differs)."""
    lines = []
    for r in RULES:
        if condition in (None, r.condition, "any") or r.condition == "any":
            lines.append(f"- [{r.condition}] {r.reason} -> at least {r.level.name}")
    thresholds = (f"Thresholds: oxygen saturation below {EX_SPO2_EMERGENCY}%; reliever doses in last 4 h "
                  f">= {EX_RELIEVER_DOSES_URGENT}; low glucose < {EX_GLUCOSE_LOW} mmol/L; high glucose > "
                  f"{EX_GLUCOSE_HIGH} mmol/L; raised ketones >= {EX_KETONES_HIGH} mmol/L.")
    return "\n".join(lines + [thresholds,
                              "If nothing applies: HOME_CARE. If a red-flag sign cannot be checked, "
                              "do not go below URGENT_SAME_DAY."])
