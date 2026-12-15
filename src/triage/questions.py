"""Follow-up questions, keyed by the SymptomRecord field they fill.

All three systems ask questions BY FIELD NAME, so the simulated parent in the
evaluation can answer every system from the same true facts (a fair comparison),
and a human user in the CLI sees the plain-language question.
"""

QUESTIONS: dict[str, str] = {
    "condition": "Does your child have asthma or type 1 diabetes?",
    "age_years": "How old is your child?",
    # asthma
    "can_speak_full_sentences": "Can your child speak in full sentences right now?",
    "using_accessory_muscles": "Are the muscles in their neck or between the ribs pulling in when they breathe?",
    "reliever_doses_last_4h": "How many puffs or doses of the reliever inhaler in the last 4 hours?",
    "spo2_percent": "If you have a pulse oximeter, what is the oxygen reading (%)?",
    # type 1 diabetes
    "blood_glucose_mmol": "What is the latest blood glucose reading (mmol/L)?",
    "ketones_mmol": "What is the latest ketone reading (mmol/L)?",
    "vomiting": "Has your child been vomiting?",
    "drowsy_or_confused": "Is your child unusually drowsy or confused?",
}

# Same question budget for every system (a controlled variable in the experiments).
MAX_QUESTIONS = 4
