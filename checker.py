"""The checker: turns a model's answer into a score.

    reward = fields right / fields asked        (0.0 to 1.0)
    all_right = True only when every field is right

Rules
  - The answer must contain one JSON object. Text around it is ignored.
    If there are several objects, only the first one counts.
  - A field is right when the answer equals the key: every digit must match.
    (Every key can be read exactly from the statement text, so no slack is
    needed. An older version allowed 0.1%, which accepted answers with only the
    first 4 digits right. REL_TOL below only absorbs float rounding in per-share
    amounts.)
  - A value must be ONE number: a JSON number, or a string holding one number
    ("1,234", "$1,234", "(1,234)" and "-1234" are accepted).
    Lists, ranges, words and missing keys are wrong.
  - No JSON object at all -> reward 0.

The checker never looks at anything except the answer text and the hidden key,
so the same answer always gets the same score.
"""
import json
import math
import re

REL_TOL = 1e-9

_NUM = re.compile(r"^-?\d+(\.\d+)?([eE][+-]?\d+)?$")
_THINK = re.compile(r"<think>.*?</think>", re.S)


def parse_answer(text):
    """Return the first JSON object found in the text, or None."""
    if not isinstance(text, str):
        return None
    text = _THINK.sub("", text)
    if "<think>" in text:          # thinking was cut off before any answer
        return None
    dec = json.JSONDecoder()
    start = text.find("{")
    tries = 0
    while start != -1 and tries < 20:
        try:
            obj, _ = dec.raw_decode(text[start:])
            if isinstance(obj, dict):
                return obj
        except (ValueError, RecursionError):   # RecursionError: thousands of nested brackets
            pass
        start = text.find("{", start + 1)
        tries += 1
    return None


def to_number(v):
    """Turn one answer value into a float, or None if it is not one number."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        try:
            return float(v) if math.isfinite(v) else None
        except OverflowError:              # an integer with more than 308 digits
            return None
    if isinstance(v, str):
        s = v.strip().replace(",", "").replace("$", "").replace(" ", "")
        neg = False
        if s.startswith("(") and s.endswith(")"):
            neg, s = True, s[1:-1]
        if not _NUM.match(s):
            return None
        x = float(s)
        if not math.isfinite(x):
            return None
        return -x if neg else x
    return None


def is_right(pred, key):
    if pred is None:
        return False
    if float(key).is_integer():            # dollar amounts: exact, to the last digit
        return pred == key
    return abs(pred - key) <= REL_TOL * abs(key)      # per-share amounts: float rounding only


def score(answer_text, key):
    """key: dict field -> number (the hidden answer key for one task)."""
    obj = parse_answer(answer_text)
    per_field = {}
    for name, truth in key.items():
        pred = to_number(obj.get(name)) if obj is not None else None
        per_field[name] = bool(is_right(pred, float(truth)))
    n_right = sum(per_field.values())
    n = len(key)
    return {
        "reward": (n_right / n) if n else 0.0,
        "all_right": bool(n and n_right == n),
        "n_right": n_right,
        "n_fields": n,
        "parsed": obj is not None,
        "per_field": per_field,
    }
