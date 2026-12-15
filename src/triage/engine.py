"""Deterministic rule engine. Pure functions: same input -> same output, no I/O."""
from graphlib import TopologicalSorter

from .rules import RULES, RULES_VERSION, Rule
from .schemas import RuleHit, SymptomRecord, TriageDecision, TriageLevel

# The DAG: stage -> stages that must run before it.
STAGES: dict[str, set[str]] = {
    "red_flags": set(),
    "condition_checks": {"red_flags"},
}
STAGE_ORDER = list(TopologicalSorter(STAGES).static_order())

# Safety net: if a red flag could not be checked, never go below this level.
MISSING_RED_FLAG_FLOOR = TriageLevel.URGENT_SAME_DAY


def rules_for(condition: str) -> list[Rule]:
    return [r for r in RULES if r.condition in (condition, "any")]


def required_fields(condition: str) -> list[str]:
    """Every field any rule for this condition needs (asked as follow-ups)."""
    return sorted({f for r in rules_for(condition) for f in r.needs})


def evaluate(record: SymptomRecord) -> TriageDecision:
    hits: list[RuleHit] = []
    missing: set[str] = set()
    red_flag_unchecked = False

    for stage in STAGE_ORDER:
        for rule in (r for r in rules_for(record.condition) if r.stage == stage):
            absent = [f for f in rule.needs if getattr(record, f) is None]
            if absent:
                missing.update(absent)
                red_flag_unchecked |= stage == "red_flags"
                continue
            if rule.test(record):
                hits.append(RuleHit(rule_id=rule.id, level=rule.level,
                                    reason=rule.reason, source=rule.source))
        if any(h.level == TriageLevel.EMERGENCY_NOW for h in hits):
            break  # short-circuit: nothing can be more urgent

    level = max((h.level for h in hits), default=TriageLevel.HOME_CARE)
    escalated = False
    if red_flag_unchecked and level < MISSING_RED_FLAG_FLOOR:
        level, escalated = MISSING_RED_FLAG_FLOOR, True

    return TriageDecision(level=level, level_name=level.name, hits=hits,
                          missing_fields=sorted(missing), escalated_for_missing=escalated,
                          rules_version=RULES_VERSION)
