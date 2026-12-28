"""OMOP vocabulary graph: concepts, synonyms, hierarchy and answer lists in one .npz file.

build: python -m rag.vocab_graph --athena <athena folder> [--icare <project vocabulary csv>] [--out file]
"""

import argparse
import collections
import csv
import os
import re
import threading

import numpy as np

LOINC_PARTS = ["Has component", "Has property", "Has system", "Has time aspect", "Has scale type"]
RELATIONSHIPS = [
    "Is a", "Subsumes",                       # hierarchy: candidate expansion, near misses, review, hard negatives
    "Has Answer", "Has precoord pair",        # answer lists of questions: categorical values
    "Panel contains", "Contained in panel",   # questionnaire/panel -> its items: item search within the instrument
    "ATC - RxNorm pr lat",                    # ATC 5th code -> its RxNorm ingredient: one drug in two vocabularies
    "SNOMED - RxNorm eq", "SNOMED - ATC eq",  # same meaning in two vocabularies
    *LOINC_PARTS,                             # component, unit type, specimen, time and scale of a LOINC test
    "Maps to value",                          # answer part of a non-standard concept
]
# non-standard or deprecated concept -> the concept to use instead; only these may start at a deprecated concept
REPLACEMENTS = ["Maps to", "Concept replaced by", "Concept same_as to"]
SAME_MEANING = ["ATC - RxNorm pr lat", "SNOMED - RxNorm eq", "SNOMED - ATC eq"]
ENGLISH = "4180186"
DEFAULT_PATH = os.path.join("resources", "vocab", "omop_graph.npz")
# left out: drug product levels (branded, quantified, boxes, packs, marketed products, suppliers),
# vocabularies never used for clinical variables, and deprecated concepts without a replacement
DROP_DRUG_CLASSES = {"Marketed Product", "Branded Drug Box", "Branded Drug", "Branded Drug Comp", "Branded Drug Form",
                     "Clinical Drug Box", "Quant Branded Drug", "Quant Branded Box", "Quant Clinical Drug",
                     "Quant Clinical Box", "Branded Dose Group", "Branded Pack", "Clinical Pack", "Branded Pack Box",
                     "Clinical Pack Box", "Supplier"}
DROP_VOCABS = {"OSM", "SNOMED Veterinary"}
ICARE_REL = {"is a": ("Is a", "Subsumes"), "maps to": ("Is a", "Subsumes")}  # local concept under its standard one
CATEGORICAL = ("vocab", "domain", "class", "std")


# ---------- packing helpers ----------
def _pack_text(texts):
    data = [t.encode("utf-8") for t in texts]
    off = np.zeros(len(data) + 1, dtype=np.int64)
    np.cumsum([len(b) for b in data], out=off[1:])
    if off[-1] < 2**31:
        off = off.astype(np.int32)  # halves the offsets; text arrays stay far below 2 GB
    return np.frombuffer(b"".join(data), dtype=np.uint8), off


def _pack_codes(values):
    table = sorted(set(values))
    pos = {v: i for i, v in enumerate(table)}
    return np.array([pos[v] for v in values], dtype=np.uint16), np.array(table, dtype=str)


def _pack_csr(row_lists, n):
    indptr = np.zeros(n + 1, dtype=np.int32)
    np.cumsum([len(x) for x in row_lists], out=indptr[1:])
    flat = np.fromiter((j for x in row_lists for j in x), dtype=np.int32, count=int(indptr[-1]))
    return indptr, flat


def build(athena_dir, icare_path, out_path):
    import pandas as pd

    def read(name, **kw):
        return pd.read_csv(os.path.join(athena_dir, name), sep="\t", dtype=str, keep_default_na=False,
                           quoting=3, **kw)

    c = read("CONCEPT.csv", usecols=["concept_id", "concept_name", "domain_id", "vocabulary_id", "concept_class_id",
                                     "concept_code", "standard_concept", "invalid_reason"])
    keep = (~c.vocabulary_id.isin(DROP_VOCABS)
            & ~(c.vocabulary_id.isin(["RxNorm", "RxNorm Extension"]) & c.concept_class_id.isin(DROP_DRUG_CLASSES)))
    deprecated = set(c.concept_id[keep & (c.invalid_reason != "")].astype(int))
    print(f"concepts kept {int(keep.sum()):,}, left out {int((~keep).sum()):,}")
    c = c[keep]
    concepts = {int(i): (n, v, d, k, code, s) for i, n, v, d, k, code, s in
                zip(c.concept_id, c.concept_name, c.vocabulary_id, c.domain_id, c.concept_class_id, c.concept_code,
                    c.standard_concept)}
    del c

    names = RELATIONSHIPS + REPLACEMENTS
    wanted = {r.lower(): r for r in names}
    rel = {r: collections.defaultdict(list) for r in names}
    for ch in read("CONCEPT_RELATIONSHIP.csv", usecols=["concept_id_1", "concept_id_2", "relationship_id",
                                                        "invalid_reason"], chunksize=5_000_000):
        ch = ch[(ch.invalid_reason == "") & ch.relationship_id.str.lower().isin(wanted)]
        for a, b, r in zip(ch.concept_id_1.astype(int), ch.concept_id_2.astype(int), ch.relationship_id):
            r = wanted[r.lower()]
            if a != b and a in concepts and b in concepts and b not in deprecated \
                    and (a not in deprecated or r in REPLACEMENTS):
                rel[r][a].append(b)
    replaced = {a for r in REPLACEMENTS for a in rel[r]}
    for i in deprecated - replaced:
        del concepts[i]
    deprecated &= replaced
    print(f"deprecated concepts kept for their replacement {len(deprecated):,}")

    n_icare = 0
    if icare_path:
        with open(icare_path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                i = int(r["concept_id_1"])
                if i not in concepts:
                    concepts[i] = (r["concept_name_1"].strip(), "iCARE4CVD", r["concept_domain_1"].strip().title(),
                                   r["concept_class_1"].strip().title(), r["concept_code_1"].strip(), "S")
                    n_icare += 1
                kind = ICARE_REL.get(r["relationship_id"].strip().lower())
                j = r["concept_id_2"].strip()
                if kind and j.isdigit() and int(j) in concepts:
                    rel[kind[0]][i].append(int(j))
                    rel[kind[1]][int(j)].append(i)

    synonyms = collections.defaultdict(list)
    for ch in read("CONCEPT_SYNONYM.csv", chunksize=2_000_000):
        ch = ch[ch.language_concept_id == ENGLISH]
        for i, s in zip(ch.concept_id.astype(int), ch.concept_synonym_name):
            rec = concepts.get(i)
            if rec and i not in deprecated:
                s = " ".join(s.split())
                if s.lower() != rec[0].lower() and s not in synonyms[i]:
                    synonyms[i].append(s)

    ids = np.array(sorted(concepts), dtype=np.int64)
    row = {int(i): k for k, i in enumerate(ids)}
    recs = [concepts[int(i)] for i in ids]
    out = {"ids": ids}
    out["name_text"], out["name_off"] = _pack_text([r[0] for r in recs])
    out["code_text"], out["code_off"] = _pack_text([r[4] for r in recs])
    for field, k in zip(CATEGORICAL, (1, 2, 3, 5)):
        out[f"{field}_code"], out[f"{field}_table"] = _pack_codes([r[k] for r in recs])
    syn_lists = [synonyms.get(int(i), []) for i in ids]
    out["syn_ptr"], _ = _pack_csr([range(len(x)) for x in syn_lists], len(ids))
    out["syn_text"], out["syn_off"] = _pack_text([s for x in syn_lists for s in x])
    out["deprecated"] = np.array([int(i) in deprecated for i in ids], dtype=bool)
    out["relations"] = np.array([r for r in names if rel[r]], dtype=str)
    for r in out["relations"]:
        lists = [list(dict.fromkeys(row[b] for b in rel[r].get(int(i), ()))) for i in ids]
        out[f"rel_{r}_ptr"], out[f"rel_{r}_idx"] = _pack_csr(lists, len(ids))
    out["source"] = np.array([os.path.abspath(athena_dir), os.path.abspath(icare_path) if icare_path else ""])
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    np.savez_compressed(out_path, **out)
    print(f"concepts {len(ids):,} (iCARE4CVD added {n_icare}), with synonyms {sum(1 for x in syn_lists if x):,}")
    for r in out["relations"]:
        print(f"  {r:18} sources {sum(1 for d in rel[r].values() if d):>9,}  links {int(out[f'rel_{r}_ptr'][-1]):>10,}")
    print(f"-> {out_path} ({os.path.getsize(out_path) / 1e6:.0f} MB)")


class VocabGraph:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as z:
            a = {k: z[k] for k in z.files}
        self._a = a
        self.ids = a["ids"]
        self.relationships = [str(r) for r in a["relations"]]
        self.deprecated = a.get("deprecated", np.zeros(len(self.ids), dtype=bool))
        self._tables = {f: [str(x) for x in a[f"{f}_table"]] for f in CATEGORICAL}

    def __len__(self):
        return len(self.ids)

    def _row(self, concept_id):
        try:
            cid = int(str(concept_id).split(".")[0])
        except (TypeError, ValueError):
            return None
        k = int(np.searchsorted(self.ids, cid))
        return k if k < len(self.ids) and self.ids[k] == cid else None

    def _text(self, field, k):
        off = self._a[f"{field}_off"]
        return self._a[f"{field}_text"][off[k]:off[k + 1]].tobytes().decode("utf-8")

    def __contains__(self, concept_id):
        return self._row(concept_id) is not None

    def name(self, concept_id):
        k = self._row(concept_id)
        return None if k is None else self._text("name", k)

    def synonyms(self, concept_id):
        k = self._row(concept_id)
        if k is None:
            return []
        p = self._a["syn_ptr"]
        return [self._text("syn", j) for j in range(p[k], p[k + 1])]

    def concept(self, concept_id):
        k = self._row(concept_id)
        if k is None:
            return None
        d = {"id": int(self.ids[k]), "name": self._text("name", k), "code": self._text("code", k)}
        for f in CATEGORICAL:
            d[f] = self._tables[f][self._a[f"{f}_code"][k]]
        d["deprecated"] = bool(self.deprecated[k])
        d["synonyms"] = self.synonyms(concept_id)
        return d

    def related(self, concept_id, relationship):
        k = self._row(concept_id)
        if k is None or relationship not in self.relationships:
            return []
        p, idx = self._a[f"rel_{relationship}_ptr"], self._a[f"rel_{relationship}_idx"]
        return self.ids[idx[p[k]:p[k + 1]]].tolist()

    def relations_sources(self, relationship):
        """Concept ids that have at least one link of this relationship."""
        if relationship not in self.relationships:
            return []
        p = self._a[f"rel_{relationship}_ptr"]
        return self.ids[np.flatnonzero(np.diff(p))].tolist()

    def answers(self, question_id):
        return list(dict.fromkeys(self.related(question_id, "Has Answer") + self.related(question_id, "Has precoord pair")))

    def standard(self, concept_id):
        """standard concepts of a concept: itself, or the ones it maps to"""
        c = self.concept(concept_id)
        if c is None or c["std"] == "S":
            return [] if c is None else [c["id"]]
        for r in REPLACEMENTS:
            if found := self.related(concept_id, r):
                return found
        return [c["id"]]

    def same_meaning(self, a, b):
        """the two concepts are one concept in two vocabularies"""
        return any(self.related(x, r) == [int(y)] for x, y in ((a, b), (b, a)) for r in SAME_MEANING)

    def comparison(self, expected, got):
        """how two concepts relate: (same | same standard | same meaning | broader | narrower | same test | different, detail)"""
        expected, got = int(expected), int(got)
        if expected == got:
            return "same", ""
        if expected not in self or got not in self:
            return "different", "not in the graph"
        if set(self.standard(expected)) == set(self.standard(got)):
            return "same standard", self.name(self.standard(expected)[0])
        if self.same_meaning(expected, got):
            return "same meaning", ""
        if got in self.parents(expected):
            return "broader", ""
        if got in self.children(expected):
            return "narrower", ""
        parts = {r: (self.related(expected, r), self.related(got, r)) for r in LOINC_PARTS}
        x, y = parts["Has component"]
        if x and x == y and self.concept(expected)["vocab"] == self.concept(got)["vocab"] == "LOINC":
            return "same test", ", ".join(r.replace("Has ", "") for r, (m, n) in parts.items() if m != n) or "method"
        return "different", ""

    def parents(self, concept_id):
        return self.related(concept_id, "Is a")

    def children(self, concept_id):
        return self.related(concept_id, "Subsumes")

    def panel_items(self, panel_id):
        """items of a questionnaire or panel"""
        return self.related(panel_id, "Panel contains")

    def panels_of(self, item_id):
        """Panels/questionnaires an item belongs to (LOINC Contained in panel)."""
        return self.related(item_id, "Contained in panel")


_lock = threading.Lock()
_graph = None


def get_graph():
    """The graph from CDE_VOCAB_GRAPH, loaded once; None when the file is missing."""
    global _graph
    with _lock:
        if _graph is None:
            from .utils import global_logger as logger
            path = os.getenv("CDE_VOCAB_GRAPH", DEFAULT_PATH)
            if os.path.exists(path):
                _graph = VocabGraph(path)
                logger.info(f"vocabulary graph loaded from {path}: {len(_graph):,} concepts")
            else:
                logger.warning(f"vocabulary graph not found at {path}; graph lookups are skipped")
                _graph = False
    return _graph or None


# ---------- answer lists, for mapping categorical values ----------
# LOINC questions list their answers ("Has Answer"); OMOP Extension and UK Biobank questionnaire items
# link to pre-coordinated question-answer concepts ("Has precoord pair"). When a variable is mapped to
# such a question, its categories are matched against that short list first, before any vector search.
# Without the graph file the lookup is skipped; CDE_ANSWER_LISTS=0 turns the step off.

def answer_lists_enabled():
    return os.getenv("CDE_ANSWER_LISTS", "1").strip() not in ("0", "false", "no")


def answer_docs(question_ids):
    """Answer concepts of the given question concept ids, as retriever-style Documents."""
    if not answer_lists_enabled() or not question_ids:
        return []
    g = get_graph()
    if g is None:
        return []
    from langchain.schema import Document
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


def rank_answers(value, docs):
    """(score 0-100, doc) pairs, best first: string similarity of the category to each answer."""
    from rapidfuzz import fuzz
    v = " ".join(str(value).lower().split())
    scored = [(max(fuzz.token_set_ratio(v, t.lower()) for t in _answer_texts(d)), d) for d in docs]
    return sorted(scored, key=lambda x: -x[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--athena", required=True)
    ap.add_argument("--icare", default=None)
    ap.add_argument("--out", default=DEFAULT_PATH)
    a = ap.parse_args()
    build(a.athena, a.icare, a.out)


if __name__ == "__main__":
    main()
