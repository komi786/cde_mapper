"""Visits of a dictionary: the time a visit text states, and labels without their own visit."""

import re

_UNIT = r"(?:month|year|week|day)s?"
# "at baseline", "at visit month 3", "9 month follow-up", "at visit 3", "at v3"
_TIME = re.compile(
    r"(?:\bat\s+)*(?:\bvisit\s*|(?<=\bat\s)v(?=\d))?"
    r"(?:\b(?P<baseline>baseline)\b"
    rf"|\b(?P<unit_a>month|year|week|day)s?\s*(?P<n_a>\d+)(?!\d)(?:\s*{_UNIT}\b)?"
    r"|(?<![\d.])(?P<n_b>\d+)[\s-]*(?P<unit_b>month|year|week|day)s?\b"
    r"|(?:(?<=visit)|(?<=visit\s)|(?<=\bat\sv))(?P<visit>\d+)\b)"
    r"(?:\s*(?:visit|follow[\s-]?up)\b)?", re.I)
_NAMED = re.compile(r"\bat\s+(?=\S)", re.I)  # "at end of study"
# the time is part of the meaning after or before these words
_BEFORE = re.compile(r"\b(?:after|before|prior(?:\s+to)?|since|from|until|till?|to|between|within|during|over|in|for|"
                     r"of|every|last|past|previous|preceding|first|next|between\b.*\band)(?:\s+the)?\s*$", re.I)
_AFTER = re.compile(r"\s*(?:after|before|prior|since|from|ago|later|earlier|to)\b", re.I)
# "prior to baseline", "before baseline visit"; not with an amount in front ("6 months before baseline")
_PRIOR = re.compile(r"\b(?:prior(?:\s+to)?|before|pre)[\s-]+(?:the\s+)?baseline\b(?:\s*visit\b)?", re.I)
_AMOUNT = re.compile(rf"\b(?:\d+|{_UNIT})\s*$", re.I)
_DAYS = {"day": 1, "week": 7, "month": 30, "year": 360}
_LONGEST_NAME = 5  # words of a visit name looked for after "at"

_MONTH = re.compile(r"(\d+)[\s-]*months?|month\s*(\d+)", re.I)
_YEAR = re.compile(r"(\d+)[\s-]*years?", re.I)
_WEEK = re.compile(r"(\d+)[\s-]*weeks?", re.I)
_BASELINE = re.compile(r"baseline|month\s*0(?!\d)|randomi[sz]ation", re.I)
_NOT_AT_BASELINE = re.compile(r"\b(?:prior|before|pre|after|since|between|from|to|until|through)\b|baseline\s*[-–—]\s*\w", re.I)


def period(visit):
    """(number, unit) of a follow-up, (0, "month") for baseline, None when the text states no single time"""
    text = (visit or "").strip().lower()
    if _BASELINE.search(text):
        return None if _NOT_AT_BASELINE.search(text) else (0, "month")
    if m := _MONTH.search(text):
        return int(m.group(1) or m.group(2)), "month"
    if m := _YEAR.search(text):
        return int(m.group(1)) * 12, "month"
    if m := _WEEK.search(text):
        return int(m.group(1)), "week"
    return None


def visit_terms(visit):
    """names to look a visit up by: as written, then in the form of the saved visits"""
    terms, time = [" ".join(visit.lower().split())], period(visit)
    if time == (0, "month"):
        terms.append("baseline time")
    elif time:
        n, unit = time
        if unit == "month" and n % 12 == 0:
            terms.append(f"follow-up {n // 12} year{'s' if n > 12 else ''}")
        terms.append(f"follow-up {n} {unit}{'s' if n > 1 else ''}")
    return list(dict.fromkeys(terms))


def _is_own_visit(m, visit):
    own = period(visit)
    if m["baseline"]:
        return own == (0, "month")
    if m["visit"]:
        n = int(m["visit"])
        return own == (n, "month") or bool(re.search(rf"visit\s*0*{n}(?!\d)", visit, re.I))
    days = int(m["n_a"] or m["n_b"]) * _DAYS[(m["unit_a"] or m["unit_b"]).lower()]
    return bool(own) and own[0] * _DAYS[own[1]] == days


def _without(text, start, end):
    if _BEFORE.search(text[:start]) or _AFTER.match(text[end:]):
        return text
    return text[:start] + " " + text[end:]


def _letters(text):
    return re.sub(r"[\W\d_]+", "", text.lower().replace("visit", ""))


def label_without_visit(label, visit):
    """the label without the visit of its own visits column; a yes/no mark behind it goes too"""
    text = label = " ".join((label or "").split())
    if not visit:
        return label
    if _PRIOR.search(visit):  # the visits column says "prior baseline" too
        for m in reversed(list(_PRIOR.finditer(text))):
            if not _AMOUNT.search(text[:m.start()]):
                text = text[:m.start()] + " " + text[m.end():]
    for m in reversed(list(_TIME.finditer(text))):
        if _is_own_visit(m, visit):
            text = _without(text, *m.span())
    name = _letters(visit) if period(visit) is None else ""  # visits without a time: end of study, discharge
    if name:
        for m in reversed(list(_NAMED.finditer(text))):
            ends = [m.end() + w.end() for w in re.finditer(r"\S+", text[m.end():])][:_LONGEST_NAME]
            if end := next((e for e in reversed(ends) if _letters(text[m.end():e]) == name), None):
                text = _without(text, m.start(), end)
    text = " ".join(re.sub(r"\(\s*\)", " ", text).split())
    if text == label:
        return label
    text = re.sub(r"\s*\(?\by/n\)?$", "", text, flags=re.I)
    return text.strip(" ,;:-") or label
