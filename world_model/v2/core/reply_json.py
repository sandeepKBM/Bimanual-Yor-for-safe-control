"""The JSON answer in a model reply.  Pure stdlib; imports nothing from other layers.

Rule: the answer is the LAST top-level JSON object in the reply.  Inner dicts are never candidates.  A reply cut at the token cap is NO
answer: either the caller says so (`finish == "length"`) or the text ends inside an unclosed object.
"""
import json
import re

CUT = "cut at the token cap"
NONE = "no JSON object"


def _span_end(text, j):
    """index just past the brace-balanced span that opens at text[j] (string-aware); None if it never closes."""
    depth, in_str, esc = 0, False, False
    for k in range(j, len(text)):
        ch = text[k]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return k + 1
    return None


def last_json_or_reason(text, finish=None):
    """-> (obj | None, reason).  reason is "" when obj is returned, else CUT or NONE."""
    if finish == "length":
        return None, CUT
    if not isinstance(text, str) or not text:
        return None, NONE
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = text.rsplit("</think>", 1)[-1]
    dec, best, i = json.JSONDecoder(), None, 0
    while True:
        j = text.find("{", i)
        if j < 0:
            break
        try:
            obj, end = dec.raw_decode(text, j)
        except ValueError:
            end = _span_end(text, j)
            if end is None:            # an object that never closes: the reply stops inside it
                return None, CUT
            i = end                    # a closed span that is not valid JSON: skip it whole
            continue
        if isinstance(obj, dict):
            best = obj
        i = end
    return (best, "") if best is not None else (None, NONE)


def last_json(text, finish=None):
    """the last top-level JSON object in text, or None (cut reply, `finish == "length"`, or no object)."""
    return last_json_or_reason(text, finish)[0]
