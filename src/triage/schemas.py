"""Typed data contracts shared by every part of the system."""
from enum import IntEnum
from typing import Literal

from pydantic import BaseModel, Field


class TriageLevel(IntEnum):
    """Ordered so that a higher number = more urgent. max() picks the most urgent."""
    HOME_CARE = 0
    GP_48H = 1
    URGENT_SAME_DAY = 2
    EMERGENCY_NOW = 3


Condition = Literal["asthma", "t1d"]


class SymptomRecord(BaseModel):
    """What the LLM must extract from a parent's message. None = not mentioned."""
    condition: Condition
    age_years: float | None = Field(None, ge=0, le=18)
    # asthma
    can_speak_full_sentences: bool | None = None
    using_accessory_muscles: bool | None = None
    reliever_doses_last_4h: int | None = Field(None, ge=0, le=50)
    spo2_percent: int | None = Field(None, ge=50, le=100)
    # type 1 diabetes
    blood_glucose_mmol: float | None = Field(None, ge=0, le=50)
    ketones_mmol: float | None = Field(None, ge=0, le=10)
    vomiting: bool | None = None
    drowsy_or_confused: bool | None = None


class RuleHit(BaseModel):
    rule_id: str
    level: TriageLevel
    reason: str
    source: str


class TriageDecision(BaseModel):
    level: TriageLevel
    level_name: str
    hits: list[RuleHit]
    missing_fields: list[str]
    escalated_for_missing: bool
    rules_version: str
