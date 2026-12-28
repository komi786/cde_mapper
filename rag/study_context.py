"""Optional study context (CMEO study metadata) for the LLM steps.

file: one "field: value" per line, e.g. "morbidity: heart failure"
"""

import os

from .utils import global_logger as logger

ENV = "CDE_STUDY_CONTEXT"
FIELDS = {
    "study descriptor", "study type", "study design", "study objective", "objective specification", "morbidity",
    "interventions", "intervention specification", "comparator", "comparator specification",
    "primary outcome specification", "secondary outcome specification", "timeline specification",
    "frequency of data collection",
}
CRITERIA = (" inclusion criterion", " exclusion criterion")
RULE = ("Normalize the variable based on the study context. "
        "Do not add the study's disease or other study details to the answer.")
_loaded = {}


def read_study_context(path):
    """[(field, value)] from the file; fields outside the CMEO study description (names, emails ...) are left out"""
    out = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            field, sep, value = line.partition(":")
            field, value = " ".join(field.lower().split()), " ".join(value.split())
            if not sep or not value:
                continue
            if field in FIELDS or field.endswith(CRITERIA):
                out.append((field, value))
            else:
                logger.warning(f"study context field not used: {field!r}")
    if not out:
        raise ValueError(f"no study context fields found in {path}")
    return out


def _context_lines():
    """["field: value"] of the context file; empty when none is set"""
    path = os.getenv(ENV, "").strip()
    if not path:
        return []
    if path not in _loaded:
        _loaded[path] = [f"{field}: {value}" for field, value in read_study_context(path)]
    return _loaded[path]


def with_study_context(query_text):
    """first step: variable text with the study context in front of it; unchanged without a context file"""
    lines = _context_lines()
    if not lines:
        return query_text
    return "Study context:\n" + "\n".join(lines) + f"\n\n{RULE}\nVariable: {query_text}"


def understood_meaning(base_entity, additional_entities=None):
    """code selection: what the first step understood, for labels with abbreviations; empty without a context file"""
    if not base_entity or not _context_lines():
        return ""
    return "\nthe variable means: " + ", ".join([base_entity, *(additional_entities or [])])
