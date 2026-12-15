"""Deterministic text -> fields extraction for System A (no LLM).

This is the classic symbolic approach: keyword and regular-expression patterns,
with simple negation handling. It is deliberately transparent so its failures
(unusual phrasing, ranges, missing time windows) can be analysed in the thesis.
"""
import re

NUM_WORDS = {"zero": 0, "one": 1, "once": 1, "two": 2, "twice": 2, "three": 3, "four": 4,
             "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
NUM = r"(\d+(?:\.\d+)?|" + "|".join(NUM_WORDS) + r")"

T1D_WORDS = r"\b(type ?1|t1d|diabet\w*|insulin|glucose|blood sugar|sugars?|ketones?|bg)\b"
ASTHMA_WORDS = r"\b(asthma\w*|inhaler|wheez\w*|puffer|salbutamol|ventolin|reliever)\b"

PATTERNS_FALSE_FIRST: dict[str, tuple[str, str]] = {
    # field: (pattern meaning False, pattern meaning True). False is checked first,
    # so "isn't vomiting" is not read as vomiting.
    "vomiting": (r"\b(not vomiting|no vomiting|isn'?t vomiting|hasn'?t (been )?vomit\w*|not (been )?sick)\b",
                 r"\b(vomit\w*|threw up|throwing up|thrown up|being sick)\b"),
    "drowsy_or_confused": (r"\b(not drowsy|not confused|alert|awake and talking|answering me|wide awake)\b",
                           r"\b(drowsy|confused|hard to wake|difficult to wake|very sleepy|unresponsive|floppy)\b"),
    "can_speak_full_sentences": (
        r"(can only say|only (a )?few words|two or three words|can'?t (speak|talk|finish)|cannot (speak|talk|finish)"
        r"|too breathless to (speak|talk|finish)|unable to (speak|talk)|struggling to (speak|talk))",
        r"(talking (normally|fine)|chatting|speaking (normally|fine|in full sentences)|talking and playing"
        r"|is talking fine|full sentences)"),
    "using_accessory_muscles": (
        r"\b(no (rib|chest) (recession|sucking))\b",
        r"(ribs? (sucking|pulling|showing)|sucking in|pulling in|neck muscles|tugging|recession|see (her|his) ribs)"),
}


def _num(token: str) -> float:
    return float(NUM_WORDS.get(token.lower(), token))


def detect_condition(text: str) -> str | None:
    t = text.lower()
    a, d = re.search(ASTHMA_WORDS, t), re.search(T1D_WORDS, t)
    if a and d:
        return "asthma" if a.start() < d.start() else "t1d"
    return "asthma" if a else "t1d" if d else None


def extract_keywords(text: str) -> dict:
    """Return the fields that could be read from the text. Missing = not mentioned."""
    t = text.lower()
    out: dict = {}
    if (c := detect_condition(t)):
        out["condition"] = c

    if m := (re.search(r"\b(\d{1,2})\s*-?\s*(?:yo|y/o|yrs?|years?)\b", t)
             or re.search(r"\baged?\s*(\d{1,2})\b", t)
             or re.search(r"\((\d{1,2})\s*[,)]", t)
             or re.search(r"\b(?:son|daughter|boy|girl|kid|child)\W{0,3}(?:is\s+)?(\d{1,2})\b", t)
             or re.search(r"\b(?:he|she)(?:'s| is)\s+(\d{1,2})\b", t)):
        out["age_years"] = float(m.group(1))

    for field, (neg, pos) in PATTERNS_FALSE_FIRST.items():
        if re.search(neg, t):
            out[field] = False
        elif re.search(pos, t):
            out[field] = True

    # asthma numbers
    if m := (re.search(r"\b(?:sats?|spo2|oxygen|oximeter)\D{0,20}?(\d{2,3})\b", t)
             or re.search(r"\b(\d{2,3})\s*%", t)):
        if 50 <= int(m.group(1)) <= 100:
            out["spo2_percent"] = int(m.group(1))
    if re.search(r"\bno (inhaler|puffs|reliever)\b", t):
        out["reliever_doses_last_4h"] = 0
    elif m := (re.search(NUM + r"\s+(?:puffs?|doses?)\b", t)
               or re.search(r"(?:inhaler|reliever|puffer)\D{0,40}?\b" + NUM + r"\s+times\b", t)
               or re.search(r"(?:inhaler|reliever|puffer)\D{0,40}?\b(once|twice)\b", t)
               or (re.search(ASTHMA_WORDS, t) and re.search(r"\b" + NUM + r"\s+times\b", t))):
        out["reliever_doses_last_4h"] = int(_num(m.group(1)))

    # diabetes numbers
    if re.search(r"\bno ketones?\b", t):
        out["ketones_mmol"] = 0.0
    elif m := re.search(r"\bketones?\D{0,10}?(\d+(?:\.\d+)?)", t):
        out["ketones_mmol"] = float(m.group(1))
    glucose = r"\b(?:glucose|blood sugar|sugars?|bg|readings?)\b\D{0,15}?"
    if m := re.search(glucose + r"(\d{1,2}(?:\.\d)?)\s*(?:-|to)\s*(\d{1,2}(?:\.\d)?)", t):
        out["blood_glucose_mmol"] = (float(m.group(1)) + float(m.group(2))) / 2
    elif m := re.search(glucose + r"(\d{1,2}(?:\.\d)?)\b", t):
        out["blood_glucose_mmol"] = float(m.group(1))
    return out


def parse_answer(field: str, answer: str):
    """Read one follow-up answer for one field. Returns None if not understood."""
    a = answer.strip().lower()
    if field == "condition":
        return detect_condition(a)
    if re.search(r"\b(don'?t know|not sure|unsure|no idea)\b", a):
        return None
    if field in PATTERNS_FALSE_FIRST:
        if re.search(r"^(yes|yeah|yep|true)\b", a):
            return True
        if re.search(r"^(no|nope|not|false)\b", a):
            return False
        return extract_keywords(a).get(field)
    m = re.search(NUM, a)
    if not m:
        return 0 if re.match(r"^(none|no)\b", a) else None
    value = _num(m.group(1))
    return int(value) if field in ("reliever_doses_last_4h", "spo2_percent") else value
