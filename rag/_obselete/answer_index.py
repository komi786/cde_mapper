"""Answer lists of question concepts, for mapping categorical values.

LOINC questions list their answers ("Has Answer"); OMOP Extension and UK Biobank questionnaire items
link to pre-coordinated question-answer concepts ("Has precoord pair"). When a variable is mapped to
such a question, its categories are matched against that short list first, before any vector search.
The lists come from the vocabulary graph (rag/vocab_graph.py, CDE_VOCAB_GRAPH); without it the
lookup is skipped. CDE_ANSWER_LISTS=0 turns the step off.
"""

import os
import re

from langchain.schema import Document
from rapidfuzz import fuzz

from .vocab_graph import get_graph


def enabled():
    return os.getenv("CDE_ANSWER_LISTS", "1").strip() not in ("0", "false", "no")


def answer_docs(question_ids):
    """Answer concepts of the given question concept ids, as retriever-style Documents."""
    if not enabled() or not question_ids:
        return []
    g = get_graph()
    if g is None:
        return []
    docs, seen = [], set()
    for q in question_ids:
        for a in g.answers(q):
            if a in seen:
                continue
            seen.add(a)
            c = g.concept(a)
            docs.append(Document(page_content=c["name"], metadata={
                "label": c["name"], "sid": str(a), "scode": c["code"].lower(), "vocab": c["vocab"].lower(),
                "domain": c["domain"].lower(), "is_standard": c["std"], "synonyms": ";;".join(c["synonyms"]),
                "source": "answer list", "question_id": str(q)}))
    return docs


_ANSWER_PART = re.compile(r":\s*([^:]+)$")
_PRECOORD = re.compile(r"^\s*\d+\s*\((.*)\)\s*$")  # "2 (Very good)" -> "Very good"


def _answer_texts(doc):
    texts = [doc.metadata["label"]] + [s for s in doc.metadata.get("synonyms", "").split(";;") if s]
    out = []
    for t in texts:
        out.append(t)
        m = _ANSWER_PART.search(t)  # pre-coordinated "question: answer" names
        if m:
            tail = m.group(1)
            p = _PRECOORD.match(tail)
            out.append(p.group(1) if p else tail)
    return out


def rank(value, docs):
    """(score 0-100, doc) pairs, best first: string similarity of the category to each answer."""
    v = " ".join(str(value).lower().split())
    scored = [(max(fuzz.token_set_ratio(v, t.lower()) for t in _answer_texts(d)), d) for d in docs]
    return sorted(scored, key=lambda x: -x[0])
