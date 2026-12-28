from .vector_index import update_compressed_merger_retriever, update_merger_retriever
import time
from .utils import global_logger as logger
from .utils import (
  
    # save_to_csv,
    convert_row_to_entities,
    # create_result_dict,
    convert_db_result,
    create_processed_result,
    post_process_candidates,
    exact_match_found,
    candidate_rounds,
    add_result_to_training_data
)
from .evalmap import perform_mapping_eval_for_variable
from .llm_chain import pass_to_chat_llm_chain, extract_information
# from .eval import evaluate_with_multiple_mappings
from .py_model import QueryDecomposedModel, ProcessedResultsModel, RetrieverResultsModel
from .study_context import understood_meaning
from .visits import visit_terms
from .sql import DataManager, plain_words
from . import vocab_graph
from .param import DB_FILE, MAPPING_FILE, LOG_FILE
from . import metrics
from . import utils as _utils
import json
import os
import re
import threading

# Domain filters are set on the shared retrievers before each search, so filter + search
# must not interleave between parallel rows.
_RETRIEVER_LOCK = threading.Lock()


def parallel_rows():
    """Rows mapped at the same time (CDE_PARALLEL_ROWS, default 12; 1 = one after another)."""
    value = os.getenv("CDE_PARALLEL_ROWS", "12").strip()
    try:
        n = int(value)
    except ValueError:
        raise ValueError(f"CDE_PARALLEL_ROWS must be a whole number, got {value!r}")
    if n < 1:
        raise ValueError(f"CDE_PARALLEL_ROWS must be at least 1, got {n}")
    return n


def label_extra_candidates():
    """number of extra candidates from a search with the original label"""
    value = os.getenv("CDE_LABEL_EXTRA_CANDIDATES", "5").strip()
    try:
        n = int(value)
    except ValueError:
        raise ValueError(f"CDE_LABEL_EXTRA_CANDIDATES must be a whole number, got {value!r}")
    if n < 0:
        raise ValueError(f"CDE_LABEL_EXTRA_CANDIDATES must be 0 or more, got {n}")
    return n


def joined_query(main_term, context, label):
    """main entity and context joined in the order of the label"""
    parts = [str(main_term or "").strip().lower()] + [str(c).strip().lower() for c in (context or []) if str(c).strip()]
    if len(parts) < 2 or not parts[0]:
        return None
    lab = " ".join(str(label or "").lower().split())

    def position(i_part):
        i, part = i_part
        at = lab.find(part)
        if at < 0:  # the main entity is often reworded; anchor it at 0 so unplaced context follows it
            at = 0 if i == 0 else len(lab) + i
        return (at, i)

    return " ".join(p for _, p in sorted(enumerate(parts), key=position))


def panel_candidates(main_term, topk=10):
    """items of a questionnaire as candidates, for main entities written 'instrument: item'"""
    instrument, sep, item = str(main_term or "").partition(":")
    if not sep or not instrument.strip() or not item.strip() or concept_collection() == "concept_mapping_1":
        return []
    try:
        graph = vocab_graph.get_graph()
        if "Panel contains" not in graph.relationships:
            return []
        from qdrant_client.http import models as rest
        global _CONCEPT_SEARCH
        if _CONCEPT_SEARCH is None:
            from .concept_collection import ConceptSearch
            _CONCEPT_SEARCH = ConceptSearch(concept_collection())
        with _RETRIEVER_LOCK:
            hits = _CONCEPT_SEARCH.ranked(instrument.strip(), k=20)
        from rapidfuzz import fuzz
        items = []
        for cid, payload, _ in hits:
            # only a hit that names the instrument ("sf-36" in "MOS SF-36 (...)"): a label with a colon that is not
            # "instrument: item" would otherwise search the items of unrelated concepts
            if fuzz.partial_ratio(instrument.strip().lower(), str(payload.get("name", "")).lower()) < 90:
                continue
            # an instrument's items: its panel items (LOINC) or, where items hang under it in the hierarchy
            # (e.g. OMOP Extension SF-36 items "Is a" the SF-36 concept), its children
            members = (graph.panel_items(cid) or graph.children(cid)) if cid in graph else []
            for m in members:
                items.append(m)
                items.extend(graph.panel_items(m) or graph.children(m))  # sub-panel or scale
            if len(set(items)) > 2000:
                break
        items = list(dict.fromkeys(items))
        if not items:
            return []
        with _RETRIEVER_LOCK:
            found = _CONCEPT_SEARCH.ranked(item.strip(), k=topk,
                                           query_filter=rest.Filter(must=[rest.HasIdCondition(has_id=items)]))
        metrics.count("retrieval.panel_items", len(found))
        logger.info(f"panel search {instrument.strip()!r}: {len(items)} items, best {[p.get('name') for _, p, _ in found[:3]]}")
        return [_doc_from_hit(cid, p, score) for cid, p, score in found]
    except Exception as e:
        logger.info(f"panel search skipped: {e}")
        return []


def main_entity_candidates(main_term, label, retriever, domain, is_omop_data, topk, context=None):
    """candidates for the main entity from the term, the label and the joined query"""
    docs = list(retriever_docs(main_term, retriever, domain=domain, is_omop_data=is_omop_data, topk=topk))
    in_panel = panel_candidates(main_term, topk=5)  # "instrument: item" -> the instrument's own items first
    if in_panel:
        ids = {d.metadata.get("sid") for d in in_panel}
        docs = in_panel + [d for d in docs if d.metadata.get("sid") not in ids]
    extra_n = label_extra_candidates()
    if not extra_n:
        return docs
    key = lambda d: d.metadata.get("sid") or d.metadata.get("label")  # noqa: E731
    done = {" ".join(str(main_term or "").lower().split())}
    for name, q in (("label", " ".join(str(label or "").lower().split())),
                    ("joined", joined_query(main_term, context, label))):
        if not q or q in done:
            continue
        done.add(q)
        seen = {key(d) for d in docs}
        extra = [d for d in retriever_docs(q, retriever, domain=domain, is_omop_data=is_omop_data,
                                           topk=topk) if key(d) not in seen][:extra_n]
        metrics.count(f"retrieval.{name}_extra_candidates", len(extra))
        docs += extra
    return docs


def review_llm():
    """model used for the reviewer check (CDE_REVIEW_LLM), empty = no check"""
    return os.getenv("CDE_REVIEW_LLM", "").strip()


_STOP = {"of", "in", "the", "a", "an", "and", "or", "for", "with", "to", "by", "at", "on", "from"}


def _content_words(text):
    words = re.findall(r"[a-z0-9]+", str(text or "").lower())
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in _STOP}


def context_covered_by(context, concept_name):
    """context terms already contained in the chosen main concept"""
    name = _content_words(concept_name)
    if not name:
        return []
    return [c for c in (context or []) if _content_words(c) and _content_words(c) <= name]


def category_context_query():
    """category searched together with its variable label (CDE_CATEGORY_CONTEXT)"""
    return os.getenv("CDE_CATEGORY_CONTEXT", "1").strip() not in ("0", "false", "no")


# a category is taken straight from the variable's answer list when its best string match scores
# at least this and is strictly better than the next answer (97% correct on the reviewed dictionaries)
ANSWER_PICK_SCORE = 90
ANSWER_CANDIDATES = 10


def is_negated(text):
    """the text denies something ("no diabetes"); word overlap alone matches it to "diabetes\""""
    return bool(re.search(r"\b(no|not|non|never|none|without)\b", str(text or "").lower()))


def exact_match_found(*args, **kwargs):
    """utils.exact_match_found, counted (string match before any LLM ranking)."""
    found = _utils.exact_match_found(*args, **kwargs)
    metrics.count("match.exact_string" if found else "match.none_needs_llm")
    return found
from typing import Any

# Cache for retrievers based on domain
RETRIEVER_CACHE = {}

# def get_cached_retriever(retriever, domain, topk=10):
#     cache_key = (domain, topk)
#     if cache_key not in RETRIEVER_CACHE:
#         if domain != 'all':
#             retriever = update_merger_retriever(retriever, domain, topk=topk)
#         RETRIEVER_CACHE[cache_key] = retriever
#     return RETRIEVER_CACHE[cache_key]


# def retriever_docs(query, retriever, domain='all', is_omop_data=False, topk=10):
#     print(f"selected domain={domain}")
#     retriever = get_cached_retriever(retriever, domain, topk)
#     try:
#         results = retriever.invoke(query)
#         unique_results = filter_results(query, results)[:10]
#         print(f"length of unique results={len(unique_results)}")
#         return unique_results
#     except Exception as e:
#         logger.error(f"Error retrieving docs: {e}")
#         return None


_CONCEPT_SEARCH = None


def concept_collection():
    """name of the concept collection (CDE_CONCEPT_COLLECTION)"""
    return os.getenv("CDE_CONCEPT_COLLECTION", "concept_mapping_2").strip()


def _concept_search():
    """the open search on the concept collection"""
    global _CONCEPT_SEARCH
    if _CONCEPT_SEARCH is None:
        from .concept_collection import ConceptSearch
        _CONCEPT_SEARCH = ConceptSearch(concept_collection())
    return _CONCEPT_SEARCH


def second_choice_filter(domain):
    """filter on the second-choice vocabularies of a type, None when it has none"""
    from qdrant_client.http import models as rest
    from .vector_index import filter_domain

    vocabs = _utils.search_vocabularies(filter_domain(domain), "second")
    if not vocabs:
        return None
    return rest.Filter(
        must=[rest.FieldCondition(key="vocab", match=rest.MatchAny(any=vocabs))],
        should=[rest.FieldCondition(key="standard", match=rest.MatchValue(value="S")),
                rest.FieldCondition(key="vocab", match=rest.MatchAny(any=_utils.unmarked_vocabularies()))])


def second_choice_docs(queries, domain, topk=10):
    """candidates from the second-choice vocabularies, duplicates dropped"""
    if concept_collection() == "concept_mapping_1" or (flt := second_choice_filter(domain)) is None:
        return []
    docs = {}
    try:
        for query in dict.fromkeys(" ".join(str(q or "").lower().split()) for q in queries):
            if not query:
                continue
            with _RETRIEVER_LOCK, metrics.timed("vector.search"):
                hits = _concept_search().ranked(query, k=max(topk, 10), query_filter=flt)
            for doc in filter_results(query, [_doc_from_hit(*hit) for hit in hits])[:10]:
                docs.setdefault(doc.metadata["sid"], doc)
    except Exception as e:
        logger.error(f"Error in the second-choice search: {e}", exc_info=True)
    metrics.count("retrieval.second_choice_candidates", len(docs))
    return list(docs.values())


def rejected(docs):
    """no candidates, or all scored and none accepted; False when the LLM call failed"""
    return not docs or any("belief_score" in d.metadata for d in docs)


def _v2_filter(domain, topk):
    """domain filter for concept_mapping_2"""
    from types import SimpleNamespace
    from qdrant_client.http import models as rest
    from .vector_index import filter_domain, update_qdrant_search_filter

    listed = _utils.search_vocabularies(filter_domain(domain))
    flt = update_qdrant_search_filter(SimpleNamespace(search_kwargs={}), domain=domain, topk=topk).search_kwargs.get("filter")

    def rename(c):
        if isinstance(c, rest.Filter):
            return rest.Filter(**{part: [rename(x) for x in getattr(c, part)] if getattr(c, part) else None
                                  for part in ("must", "should", "must_not")})
        if isinstance(c, rest.FieldCondition):
            key = c.key.removeprefix("metadata.")
            c = c.model_copy(update={"key": "standard" if key == "is_standard" else key})
            if key == "vocab" and c.match is not None:  # the project vocabulary in every domain
                allowed = listed or list(getattr(c.match, "any", None) or [getattr(c.match, "value", None)])
                c = c.model_copy(update={"match": rest.MatchAny(any=[v for v in allowed if v] + local)})
            return c
        return c

    local = project_vocabularies()
    flt = rename(flt) if flt is not None else None
    excluded = excluded_drug_classes()
    if excluded and filter_domain(domain) == "drug":
        drop = [rest.FieldCondition(key="concept_class", match=rest.MatchAny(any=excluded))]
        flt = (flt.model_copy(update={"must_not": list(flt.must_not or []) + drop}) if flt is not None
               else rest.Filter(must_not=drop))
    return flt


def excluded_drug_classes():
    """concept classes left out of drug searches (CDE_EXCLUDE_DRUG_CLASSES)"""
    return [v.strip().lower() for v in os.getenv("CDE_EXCLUDE_DRUG_CLASSES", "atc 5th").split(",") if v.strip()]


def project_vocabularies():
    """project vocabularies searched in every domain (CDE_PROJECT_VOCABS)"""
    return [v.strip().lower() for v in os.getenv("CDE_PROJECT_VOCABS", "icare4cvd").split(",") if v.strip()]


_UCUM = None


def _unit_key(unit, case=False):
    """unit text normalised for comparison with UCUM codes"""
    u = str(unit or "").strip().replace("µ", "u").replace("μ", "u").replace("^", "*")
    u = re.sub(r"^[xX×]\s*(?=\d)", "", u)
    u = re.sub(r"[\s\[\]]", "", u)
    return u if case else u.lower()


def _ucum_codes(search):
    """Standard UCUM concepts of the collection as (code, concept id, payload), read once."""
    global _UCUM
    if _UCUM is None:
        from qdrant_client.http import models as rest
        flt = rest.Filter(must=[rest.FieldCondition(key="vocab", match=rest.MatchValue(value="ucum")),
                                rest.FieldCondition(key="standard", match=rest.MatchValue(value="S"))])
        units, offset = [], None
        while True:
            points, offset = search.qc.scroll(search.name, scroll_filter=flt, limit=1000, offset=offset,
                                              with_payload=True, with_vectors=False)
            units += [(str(p.payload.get("code", "")), int(p.id), p.payload) for p in points if p.payload.get("code")]
            if offset is None:
                break
        _UCUM = units
        logger.info(f"UCUM codes loaded from {search.name}: {len(units)}")
    return _UCUM


def ucum_lookup(unit, units):
    """UCUM concepts for a unit, same case first"""
    exact, folded = _unit_key(unit, case=True), _unit_key(unit)
    if not folded:
        return []
    same_case = [u for u in units if _unit_key(u[0], case=True) == exact]
    if same_case:
        return sorted(same_case, key=lambda u: "[" in u[0])
    other = [u for u in units if "{" not in u[0] and _unit_key(u[0]) == folded]
    return sorted(other, key=lambda u: (u[0] != u[0].lower(), "[" in u[0]))


_PREFIXES = None


def unit_prefixes(units):
    """unit prefixes (m = milli ...) learned from the UCUM concepts"""
    global _PREFIXES
    if _PREFIXES is None:
        from collections import Counter, defaultdict
        by_code = {code: payload["name"].lower() for code, _, payload in units}
        votes = defaultdict(Counter)
        for code, name in by_code.items():
            for n in (1, 2):
                base = code[n:]
                if len(code) > n and base in by_code and name.endswith(by_code[base]) and name != by_code[base]:
                    word = name[: -len(by_code[base])]
                    if word.isalpha():
                        votes[code[:n]][word] += 1
        _PREFIXES = {}
        for prefix, words in votes.items():
            word, n = words.most_common(1)[0]
            if n >= 3 and n >= 0.8 * sum(words.values()):
                _PREFIXES[prefix] = word
        logger.info(f"Unit prefixes learned from UCUM: {_PREFIXES}")
    return _PREFIXES


def expand_unit(unit, units):
    """spell out a unit, e.g. mU/L -> milliunit per liter"""
    atoms_case, atoms_fold = {}, {}
    for code, _, payload in units:
        if re.fullmatch(r"\[?[A-Za-z%]+\]?", code):
            atoms_case.setdefault(_unit_key(code, case=True), payload["name"])
            atoms_fold.setdefault(_unit_key(code), []).append((code, payload["name"]))

    def atom(t):
        if t in atoms_case:
            return atoms_case[t]
        found = sorted(atoms_fold.get(t.lower(), []), key=lambda c: c[0] != c[0].lower())
        return found[0][1] if found else None

    prefixes = unit_prefixes(units)
    names = []
    for part in _unit_key(unit, case=True).split("/"):
        if not part:
            return None
        name = atom(part) if len(part) > 1 or part in atoms_case else None
        if name is None:
            for n in (2, 1):  # longest learned prefix first ("da" before "d")
                if len(part) > n and part[:n] in prefixes and atom(part[n:]):
                    name = prefixes[part[:n]] + atom(part[n:])
                    break
        if name is None:
            name = atom(part)
        if name is None:
            return None
        names.append(name.lower())
    return " per ".join(names)


def _v2_docs(query, domain, topk):
    """candidates from concept_mapping_2 as LangChain documents"""
    search = _concept_search()
    hits = search.ranked(query, k=max(topk, 10), query_filter=_v2_filter(domain, topk))
    if str(domain).strip().lower() == "unit":
        # a unit is written as its UCUM code ("mmol/l"); the collection embeds names ("millimole per liter")
        units = _ucum_codes(search)
        by_code = [(cid, payload, 1.0) for _, cid, payload in ucum_lookup(query, units)]
        expanded = None if by_code else expand_unit(query, units)
        if expanded and expanded != str(query).lower():
            by_code = search.ranked(expanded, k=5, query_filter=_v2_filter(domain, topk))[:2]
        seen = {cid for cid, _, _ in by_code}
        hits = by_code + [h for h in hits if h[0] not in seen]
    return [_doc_from_hit(cid, p, score) for cid, p, score in hits]


def _doc_from_hit(cid, p, score):
    """A concept_mapping_2 hit as a LangChain Document with the metadata keys the pipeline uses."""
    from langchain_core.documents import Document
    return Document(page_content=p.get("name", ""), metadata={
        "label": p.get("name", ""), "sid": cid, "scode": p.get("code", ""), "vocab": p.get("vocab", ""),
        "domain": p.get("domain", ""), "concept_class": p.get("concept_class", ""),
        "is_standard": p.get("standard", ""), "has_answers": "yes" if p.get("has_answers") else "",
        "answer_of": "", "synonyms": ";;".join(p.get("synonyms") or []), "rrf_score": score})


def retriever_docs(query, retriever, domain="all", is_omop_data=False, topk=10):
    if concept_collection() != "concept_mapping_1":
        try:
            metrics.seen("vector.query", f"{domain}|{query}")
            with _RETRIEVER_LOCK, metrics.timed("vector.search"):
                results = _v2_docs(query, domain, topk)
            return filter_results(query, results)[:10]
        except Exception as e:
            logger.error(f"Error retrieving docs from {concept_collection()}: {e}", exc_info=True)
            return []
    try:
        metrics.seen("vector.query", f"{domain}|{query}")
        with _RETRIEVER_LOCK:
            if is_omop_data:
                if COMPRESSED_RETRIEVER:
                    retriever = update_compressed_merger_retriever(retriever, domain, topk=topk)
                else:
                    retriever = update_merger_retriever(retriever, domain, topk=topk)
            with metrics.timed("vector.search"):
                results = retriever.invoke(query)
        unique_results = filter_results(query, results)
        if unique_results:
            unique_results = unique_results[:10]
        else:
            unique_results = []
        print(f"length of unique results={len(unique_results)}")
        return unique_results
    except Exception as e:
        logger.error(f"Error retrieving docs: {e}")
        return []


COMPRESSED_RETRIEVER = False


def empty_result_for(query_obj: QueryDecomposedModel) -> dict:
    result = create_processed_result()
    if query_obj:
        result["VARIABLE NAME"] = query_obj.name
        result["VARIABLE LABEL"] = query_obj.original_label
    return result


# every finished row is appended here at once (one JSON object per line), so a run that is stopped or
# crashes keeps the rows it already mapped
ROWS_FILE = os.path.splitext(LOG_FILE)[0] + "_rows.jsonl"
_rows_lock = threading.Lock()


def save_row(result):
    try:
        with _rows_lock, open(ROWS_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(result, default=str, ensure_ascii=False) + "\n")
    except Exception as e:
        logger.info(f"Could not save row to {ROWS_FILE}: {e}")


def row_timeout():
    """seconds one row may take (CDE_ROW_TIMEOUT)"""
    try:
        return max(0, int(os.getenv("CDE_ROW_TIMEOUT", "600")))
    except ValueError:
        return 600


def run_rows(fn, items, workers, timeout, on_timeout):
    """run fn on all items in parallel, a row over the timeout gets on_timeout(item)"""
    import queue
    n = len(items)
    results, started = [None] * n, [None] * n
    done = [threading.Event() for _ in range(n)]
    todo = queue.Queue()
    for i in range(n):
        todo.put(i)

    def worker():
        while True:
            try:
                i = todo.get_nowait()
            except queue.Empty:
                return
            started[i] = time.monotonic()
            try:
                results[i] = fn(items[i])
            except Exception as e:  # fn handles its own errors; this is a last resort
                logger.error(f"Row {i} failed: {e}", exc_info=True)
                results[i] = on_timeout(items[i])
            done[i].set()

    def start_worker():
        threading.Thread(target=worker, daemon=True).start()

    for _ in range(max(1, min(workers, n))):
        start_worker()
    for i in range(n):
        while not done[i].wait(1):
            if timeout and started[i] is not None and time.monotonic() - started[i] > timeout:
                logger.error(f"Row {i} ({str(items[i])[:80]}) exceeded {timeout}s; "
                             f"left empty, run continues")
                metrics.count("row.timeout")
                results[i] = on_timeout(items[i])
                done[i].set()
                start_worker()  # replaces the stuck worker
    return results


def variable_key(query_obj):
    """variables with the same key are mapped once: everything the mapping reads, apart from the visit"""
    label = " ".join(str(query_obj.original_label or query_obj.full_query or "").lower().split())
    return (label, query_obj.unit, tuple(query_obj.categories or ()), query_obj.data_type, query_obj.formula,
            None if query_obj.original_label else query_obj.name)


def group_variables(data):
    """rows of the same variable (at different visits) together: [(variable without visit, [(position, row)])]"""
    groups = {}
    for n, (_, query_obj) in enumerate(data):
        key = variable_key(query_obj) if query_obj else n
        groups.setdefault(key, []).append((n, query_obj))
    out = []
    for rows in groups.values():
        first = rows[0][1]
        if first is not None and first.visit:
            first = first.model_copy(update={"visit": None,
                                             "full_query": first.full_query.removesuffix(f", visit: {first.visit}")})
        out.append((first, rows))
    return out


VISIT_FIELDS = (("Visit Concept Name", "label"), ("Visit Concept Code", "code"), ("Visit OMOP ID", "omop_id"))


def map_visit(visit, retriever, llm_name, is_omop_data, topk):
    """output fields of one text of the visits column: saved visits first, then search"""
    db = DataManager(DB_FILE)
    try:
        matches = []
        for part in [v.strip() for v in str(visit).split("|") if v.strip()]:
            terms = visit_terms(part)
            found = next((f for t in terms if (f := find_entity_in_db(t, db))), None)
            if not found:
                found = process_values_db("", [terms[-1]], retriever, llm_name, domain="visit", values_type="visit",
                                          is_omop_data=is_omop_data, topk=topk, db=db).get(terms[-1])
            matches += found or []
    finally:
        db.close_connection()
    return {field: _utils._join_visits(matches, name) for field, name in VISIT_FIELDS}


def result_of_row(result, query_obj, visits):
    """result of the group for one of its rows: own name, label and visit"""
    result = dict(result)
    if query_obj is not None:
        result["VARIABLE NAME"] = result["variable name"] = query_obj.name
        if query_obj.visit:
            result.update(visits.get(query_obj.visit) or {})
            result["visits"] = query_obj.visit
    return result


def map_data(
    data,
    retriever,
    custom_data=False,
    output_file=None,
    llm_name="llama",
    topk=10,
    do_eval=False,
    is_omop_data=True,
    compressed_retriever=False,
):
    global COMPRESSED_RETRIEVER
    COMPRESSED_RETRIEVER = compressed_retriever

    db = DataManager(DB_FILE, initial_json=MAPPING_FILE)  # seeds the cache once, before workers start
    global RETRIEVER_CACHE
    metrics.reset()
    workers = parallel_rows()

    def map_one(item):
        """Map one group of the same variable; returns (result, training example or None)."""
        query_obj, rows = item
        query_result, example = None, None
        # sqlite connections may only be used (and closed) by the thread that opened them:
        # each row opens its own connection to the cache (read only) and closes it when done
        row_db = None
        try:
            decomposed_query_object = None
            if query_obj:
                query_result, decomposed_query_object = full_query_processing_db(
                    query_text=query_obj,
                    retriever=retriever,
                    llm_name=llm_name,
                    is_omop_data=is_omop_data,
                    topk=topk,
                    datamanager=(row_db := DataManager(DB_FILE)),
                )
            if query_result and decomposed_query_object:
                # LLM self-check switched off: its verdict was not reliable and it cost one LLM call per
                # row. Mappings are checked by a reviewer in the output's REVIEW column instead.
                # query_result = perform_mapping_eval_for_variable(
                #     var_=query_result, llm_id=llm_name
                # )
                # Optional second opinion for the reviewer from another model (CDE_REVIEW_LLM, e.g.
                # litellm/gemma4-g1): its text goes to the Reasoning column, never to the cache.
                if review_llm():
                    try:
                        query_result = perform_mapping_eval_for_variable(
                            var_=query_result, llm_id=review_llm(), source=getattr(query_obj, "full_query", None))
                    except Exception as e:
                        logger.info(f"review LLM skipped for this row: {e}")
                query_result["variable label"] = decomposed_query_object.base_entity
                query_result["variable name"] = decomposed_query_object.name
                query_result["categorical"] = "|".join(decomposed_query_object.categories) if decomposed_query_object.categories else None
                query_result["visits"] = decomposed_query_object.visit if decomposed_query_object.visit else None
                query_result["additional entities"] = "|".join(decomposed_query_object.additional_entities) if decomposed_query_object.additional_entities else None
                query_result["units"] = decomposed_query_object.unit if query_obj.unit else None
                # The LLM's own check ("prediction") is kept in the output for the reviewer but
                # does NOT feed the cache: self-judged results were wrong far more often than
                # they claimed and spread through the cache. Only reviewed mappings may become
                # knowledge (review workflow). Candidate few-shot examples still go to the
                # separate *_new list, which is never used for prompting until reviewed.
                # Switched off with the self-check: candidate examples will come from reviewed rows
                # (REVIEW = accept / corrected) instead of the LLM's own verdict.
                # if custom_data and query_result["prediction"].strip().lower() == "correct":
                #     example = {"input": query_obj, "output": query_result}
                logger.info(f"Query result after processing: {query_result}")
            else:
                logger.info(f"No mapping produced for item: {item}")
                query_result = empty_result_for(query_obj)
        except Exception as e:
            logger.error(f"Error mapping item {item}: {e}", exc_info=True)
            query_result = empty_result_for(query_obj)
        finally:
            if row_db is not None:
                row_db.close_connection()
        metrics.count("row", len(rows))
        for _, row in rows:
            save_row(result_of_row(query_result, row, visits))
        return query_result, example

    # exactly one result per input item, in input order, so results can be written
    # back next to the input rows (failed rows get an empty placeholder result)
    timeout = row_timeout()
    names = list(dict.fromkeys(q.visit for _, q in data if q and q.visit))
    visits = dict(zip(names, run_rows(lambda v: map_visit(v, retriever, llm_name, is_omop_data, topk), names, workers,
                                      timeout, on_timeout=lambda v: None)))
    groups = group_variables(data)
    logger.info(f"Mapping {len(data)} rows as {len(groups)} different variables and {len(names)} visits, "
                f"{workers} at a time (CDE_PARALLEL_ROWS)")
    logger.info(f"Row time limit: {timeout or 'none'} s (CDE_ROW_TIMEOUT); finished rows: {ROWS_FILE}")
    mapped = run_rows(map_one, groups, workers, timeout,
                      on_timeout=lambda item: (empty_result_for(item[0]), None))
    by_row = {n: result_of_row(result, row, visits)
              for (_, rows), (result, _) in zip(groups, mapped) for n, row in rows}
    results = [by_row[n] for n in range(len(data))]
    training_examples = [e for _, e in mapped if e]

    # end_time = time.time()
    # total_time = end_time - start_time
    # save_results(results, output_file)
    # if do_eval:
    #     return evaluate_with_multiple_mappings(
    #         data[:max_queries], results, model_name=llm_name
    #     )
    # logger.info(
    #     f"Total execution time for {max_queries} queries is {total_time} seconds."
    # )
    add_result_to_training_data(training_examples, MAPPING_FILE)
    db.close_connection()
    run_metrics, metrics_path = metrics.write_summary(rows=len(results), extra={"llm": llm_name})
    logger.info(f"Run metrics ({metrics_path}): {run_metrics}")
    return results


def full_query_processing_db(
    query_text: QueryDecomposedModel,
    retriever: Any,
    llm_name: str,
    topk: int,
    is_omop_data=True,
    datamanager: DataManager = None,
):
    query_decomposed = None
    try:
        logger.info(f"Processing query: {query_text}")

        if query_text is None:
            return None, None
        else:
            print(f"variable name ={query_text.full_query}")
            # results, mode = datamanager.query_variable(. It was inconsisten logic 
            #     query_text.original_label, var_name=query_text.name
            # )
            # if mode == "full" and len(results) >= 4:
            #     logger.info(f"Found results for {query_text} in RESERVOIR")
            #     return create_result_dict(results)

            query_decomposed = extract_information(query_text, llm_name)
            logger.info(f"Query decomposed:{query_decomposed}")
            processes_results = temp_process_query_details_db(
                llm_query_obj=query_decomposed,
                retriever_cache=retriever,
                llm_name=llm_name,
                topk=topk,
                original_query_obj=query_text,
                is_omop_data=is_omop_data,
                db=datamanager,
            )

            
            return processes_results, query_decomposed
    except Exception as e:
        logger.error(f"Error full processing query: {e}", exc_info=True)
        return {}, query_decomposed


def find_entity_in_db(entity_str:str, data_manager: DataManager) -> list:
        with metrics.timed("cache.lookup"):
            found = _find_entity_in_db(entity_str, data_manager)
        metrics.seen("cache.term", entity_str)
        metrics.count("cache.hit" if found else "cache.miss")
        return found


def _find_entity_in_db(entity_str:str, data_manager: DataManager) -> list:
        entity_str = entity_str.strip().lower() 
        result = data_manager.find_by_variable(entity_str)

        if result:
            logger.info(f"Found entity {result} by variable name:{entity_str}")
            return [convert_db_result(result)]
        else:
            result = data_manager.find_by_label(entity_str)
            logger.info(f"Found entity {result} by label:{entity_str}")
            if result:
                return [convert_db_result(result)]
            else:
                logger.info(f"No entity found for:{entity_str}")
                return []

def temp_process_query_details_db(
    llm_query_obj: QueryDecomposedModel,
    retriever_cache: Any,
    llm_name: str,
    topk: int,
    original_query_obj: QueryDecomposedModel,
    is_omop_data=False,
    db: DataManager = None,
):
    try:
        if llm_query_obj:
            original_query_obj.domain = llm_query_obj.domain
            original_query_obj.rel = llm_query_obj.rel
            original_query_obj.unit = llm_query_obj.unit
            original_query_obj.categories = llm_query_obj.categories
            original_query_obj.visit = llm_query_obj.visit 
            logger.info(f"original query Obj in temp process:{original_query_obj}")
            (
                variable_label_matches,
                additional_entities_matches,
                categories_matches,
                unit_matches,
                visit_matches
            ) = None, None, None, None, None
            base_entity = llm_query_obj.base_entity
            # domain = original_query_obj.domain
            
            # base_entity_in_db = find_entity_in_db(base_entity, db)
            # if len(base_entity_in_db) > 0:
            #     variable_label_matches, found_match = (
            #         base_entity_in_db, True
            #     )
            # else:
            #     domain = "all"
            #         variable_label_matches, found_match = process_retrieved_docs(
            #             base_entity,
            #             retriever_docs(
            #                 original_query_obj.base_entity,
            #                 retriever_cache,
            #                 domain=domain,
            #                 is_omop_data=is_omop_data,
            #                 topk=topk,
            #             ),
            #             llm_name,
            #             domain,
            #             belief_threshold=0.85,
            #         )
            # if found_match and len(variable_label_matches) > 0:
            #     main_term = (
            #         base_entity  # Assign base_entity to main_term if a match is found
            #     )
            #     llm_query_obj = original_query_obj
            # else:
            # first check if the base_entity is in the RESERVOIR
            main_term = base_entity
            base_entity_in_db = find_entity_in_db(base_entity, db)
            cached_main = None
            if base_entity_in_db and llm_query_obj.additional_entities:
                # the variable states context ("history of" + CABG): a pre-coordinated concept may fit better than
                # the cached plain concept, so the cached one is a candidate next to the search, not the answer
                logger.info(f"cached main concept {base_entity_in_db[0].label!r} ranked with the search (context: "
                            f"{llm_query_obj.additional_entities})")
                metrics.count("cache.main_ranked_with_context")
                cached_main = cached_doc(base_entity_in_db[0])
                base_entity_in_db = []
            if len(base_entity_in_db) > 0:
                variable_label_matches = base_entity_in_db
                print("found base entity in RESERVOIR")
          
            else:
                    # else proceed to RAG based search 
                    print("proceeding to structured completion format")
                    main_term = (
                        llm_query_obj.base_entity if llm_query_obj else base_entity
                    )
                    candidates = main_entity_candidates(
                        main_term,
                        original_query_obj.original_label,
                        retriever_cache,
                        domain=llm_query_obj.domain,
                        is_omop_data=is_omop_data,
                        topk=topk,
                        context=llm_query_obj.additional_entities,
                    )
                    if cached_main is not None:
                        candidates = [cached_main] + [d for d in candidates
                                                      if d.metadata.get("sid") != cached_main.metadata["sid"]]
                    variable_label_matches, _ = process_retrieved_docs(
                        main_term,
                        candidates,
                        llm_name,
                        llm_query_obj.domain,
                        metadata=(variable_metadata(original_query_obj, llm_query_obj.domain) or "")
                        + understood_meaning(main_term, llm_query_obj.additional_entities),
                    )
                    if not variable_label_matches and rejected(candidates):
                        variable_label_matches, _ = process_retrieved_docs(
                            main_term,
                            second_choice_docs([main_term, original_query_obj.original_label], llm_query_obj.domain, topk),
                            llm_name,
                            llm_query_obj.domain,
                            metadata=(variable_metadata(original_query_obj, llm_query_obj.domain) or "")
                            + understood_meaning(main_term, llm_query_obj.additional_entities),
                        )
                    # llm_query_obj.name = original_query_obj.name
            # additional_entities = llm_query_obj.additional_entities
            # categories = llm_query_obj.categories
            # domain = llm_query_obj.domain
            # unit = llm_query_obj.unit
            rel = llm_query_obj.rel
            logger.info(
                f"main_term={main_term}, context={llm_query_obj.additional_entities}, categories={llm_query_obj.categories}, domain={llm_query_obj.domain}, unit={llm_query_obj.unit}"
            )
            if llm_query_obj.additional_entities and variable_label_matches:
                # a pre-coordinated main concept already states some context ("lying systolic blood pressure")
                covered = context_covered_by(llm_query_obj.additional_entities, variable_label_matches[0].label)
                if covered:
                    logger.info(f"Context already in main concept {variable_label_matches[0].label!r}: {covered}")
                    metrics.count("context.covered_by_main_concept", len(covered))
                    llm_query_obj.additional_entities = [
                        c for c in llm_query_obj.additional_entities if c not in covered] or None
            if llm_query_obj.additional_entities:
                logger.info(f"Processing additional entities: {llm_query_obj.additional_entities}")
                # first check if the additional entities are in the RESERVOIR
                
                additional_entities_matches = (
                    process_values_db(
                        main_term,
                        llm_query_obj.additional_entities,
                        retriever_cache,
                        llm_name,
                        domain="observation",
                        values_type="additional",
                        is_omop_data=is_omop_data,
                        topk=topk,
                        db=db,
                    )
                    if llm_query_obj.additional_entities
                    else {}
                )
                if variable_label_matches and isinstance(additional_entities_matches, dict):
                    # a context term mapped to the main concept itself adds nothing ("24 hour urine" ->
                    # "sodium [mass/time] in 24 hour urine" when that is also the variable's concept)
                    main = variable_label_matches[0]
                    same = lambda m: (getattr(m, "omop_id", None) == main.omop_id  # noqa: E731
                                      or str(getattr(m, "label", "")).lower() == str(main.label).lower())
                    for entity, found in list(additional_entities_matches.items()):
                        if found and any(same(m) for m in found):
                            metrics.count("context.same_as_main_concept")
                            kept = [m for m in found if not same(m)]
                            if kept:
                                additional_entities_matches[entity] = kept
                            else:  # an empty list would break the output formatting (docs[0])
                                del additional_entities_matches[entity]
            if llm_query_obj.categories:
                logger.info(f"Processing categories: {llm_query_obj.categories}")
                categories_matches = (
                    process_values_db(
                        main_term,
                        llm_query_obj.categories,
                        retriever_cache,
                        llm_name,
                        domain="all",
                        values_type="categories",
                        is_omop_data=is_omop_data,
                        topk=topk,
                        db=db,
                        variable_ids=[m.omop_id for m in (variable_label_matches or [])
                                      if getattr(m, "omop_id", None) not in (None, "na")],
                        variable_label=llm_query_obj.original_label or original_query_obj.original_label,
                        variable_names=[m.label for m in (variable_label_matches or [])
                                        if getattr(m, "omop_id", None) not in (None, "na")],
                    )
                    if llm_query_obj.categories
                    else {}
                )
            if llm_query_obj.visit:
                logger.info(f"Processing visit: {llm_query_obj.visit}")
                # several visits ("baseline time|follow-up") are mapped one by one
                visits = [v.strip() for v in str(llm_query_obj.visit).split("|") if v.strip()]
                found = process_values_db(
                        main_term,
                        visits,
                        retriever_cache,
                        llm_name,
                        domain="visit",
                        values_type="visit",
                        is_omop_data=is_omop_data,
                        topk=topk,
                        db=db,
                ) or {}  # its dict
                # an empty list, not {}, when no visit concept is accepted ({} crashed the row)
                visit_matches = [m for v in visits for m in (found.get(v) or [])]
                logger.info(f"Visit matches found: {visit_matches}")
                    # logger.info(f"Visit matches after processing: {visit_matches}")
                
            # if rel:
            #     rel_docs = process_values([rel], retriever_cache, llm_name, domain='all', values_type='rel')[rel] if rel else []
            if llm_query_obj.unit:
                logger.info(f"Processing unit: {llm_query_obj.unit}")
                unit_matches = (
                    process_unit_db(
                        llm_query_obj.unit,
                        retriever_cache,
                        llm=llm_name,
                        domain="unit",
                        is_omop_data=is_omop_data,
                        topk=topk,
                        db=db,
                    )
                    if llm_query_obj.unit
                    else []
                )
            mapping_result = create_processed_result(
                ProcessedResultsModel(
                    variable_name=llm_query_obj.name,
                    base_entity=main_term,
                 
                    base_entity_matches=variable_label_matches,
                    categories=llm_query_obj.categories,
                    categories_matches=categories_matches,
                    unit=llm_query_obj.unit,
       
                    unit_matches=unit_matches,
                    original_query=llm_query_obj.original_label,
                    additional_entities=llm_query_obj.additional_entities,
                    primary_to_secondary_rel=rel,
                    additional_entities_matches=additional_entities_matches,
                    domain= llm_query_obj.domain,
                    visit_matches=visit_matches
                )
            )
            logger.info(f"Mapping result temp process query details db= {mapping_result}")
            return mapping_result
    except Exception as e:
        logger.error(f"Error full processing query: {e}", exc_info=True)
        return {}




def variable_metadata(query_obj, domain=None):
    """label, domain, unit, categories and visit of the variable as one text"""
    if query_obj is None:
        return None
    parts = [("label", getattr(query_obj, "original_label", None)), ("domain", domain or getattr(query_obj, "domain", None)),
             ("data type", getattr(query_obj, "data_type", None)),
             ("unit", getattr(query_obj, "unit", None)),
             ("categories", "|".join((getattr(query_obj, "categories", None) or [])[:12]) or None),
             ("visit", getattr(query_obj, "visit", None)), ("formula", getattr(query_obj, "formula", None))]
    text = "; ".join(f"{k}: {v}" for k, v in parts if v not in (None, "", "all"))
    return f"variable metadata: {text}" if text else None


def process_retrieved_docs(
    query, docs, llm_name=None, domain=None, belief_threshold=None, metadata=None
):
    """exact match first, otherwise the LLM ranks the candidates"""
    # logger.info_docs(docs)
    if docs and len(docs) > 0:
        if matched_docs := exact_match_found(
            query_text=query, documents=docs, domain=domain
        ):
            return post_process_candidates(matched_docs, max=1), True
        if llm_name:
            logger.info(f"No string match found for {query} pass to {llm_name}")
            for number, group in enumerate(candidate_rounds(docs, domain), start=1):
                llm_ranks, match_found = pass_to_chat_llm_chain(
                    f"{query}\n{metadata}" if metadata else query,
                    group,
                    llm_name=llm_name,
                    domain=domain,
                    threshold=belief_threshold,
                )
                if llm_ranks:
                    logger.info(f"round {number} accepted {llm_ranks[0].metadata['label']!r} for {query!r}")
                    metrics.count(f"ranking.accepted_round_{number}")
                    return post_process_candidates(llm_ranks, max=1), match_found
                if not any("belief_score" in d.metadata for d in group):
                    # a failed LLM call is not a rejection: no second round
                    logger.info(f"round {number} gave no scores for {query!r}")
                    break
            return [], False
        else:
            return docs, False
    else:
        logger.info(f"No docs found for query={query}")
    return [], False


def process_context(context, retriever, llm, domain=None, topk=10):
    # context = normalize(context)
    if context:
        if docs := retriever_docs(context, retriever, domain="all", topk=topk):
            if matched_docs := exact_match_found(
                query_text=context, documents=docs, domain=domain
            ):
                return post_process_candidates(matched_docs, max=1)
            llm_results, _ = pass_to_chat_llm_chain(
                context, docs, llm_name=llm, domain=domain
            )
            return post_process_candidates(llm_results, max=2)
    return []


def same_name(term, concept_name):
    """The concept has the term's name, apart from case, punctuation and plurals."""
    return plain_words(str(term or "")) == plain_words(str(concept_name or ""))


def cached_doc(match):
    """A cached concept (RetrieverResultsModel) as a retrieval candidate."""
    from langchain_core.documents import Document
    vocab, _, code = str(match.code or "").partition(":")
    return Document(page_content=match.label, metadata={
        "label": match.label, "sid": match.omop_id, "scode": code or match.code, "vocab": vocab,
        "domain": match.domain or "", "concept_class": "", "is_standard": "S", "has_answers": "",
        "answer_of": "", "synonyms": ""})


def concept_key(concept_id):
    """concept id as text without a trailing .0"""
    return str(concept_id).strip().split(".")[0]


def without_variable(docs, own_ids):
    """candidates that are not the variable's own concept"""
    if not own_ids:
        return docs
    kept = [d for d in (docs or []) if concept_key(d.metadata.get("sid")) not in own_ids]
    if len(kept) < len(docs or []):
        metrics.count("category.variable_concept_removed", len(docs) - len(kept))
    return kept


def answer_query(value, variable_label, variable_names):
    """ranking query for a category: the value, its variable and the variable's concept"""
    text = f"{value}, answer to: {variable_label}"
    if variable_names:
        text += (f"\nvariable concept: {'; '.join(variable_names)}. "
                 "The variable itself is not a valid answer.")
    return text


def parallel_values():
    """number of values of one variable mapped in parallel (CDE_PARALLEL_VALUES)"""
    try:
        return max(1, int(os.getenv("CDE_PARALLEL_VALUES", "4")))
    except ValueError:
        return 4


def process_values_db(
    main_term,
    values,
    retriever,
    llm,
    domain=None,
    values_type="additional",
    is_omop_data=False,
    topk=10,
    db: DataManager = None,
    variable_ids=None,
    variable_label=None,
    variable_names=None,
):
    if isinstance(values, str):
        values = [values]
    logger.info(f"processing values={values}")
    all_values = {}
    if not values:
        return all_values
    is_category = values_type == "categories"
    answers = vocab_graph.answer_docs(variable_ids) if is_category and variable_ids else []
    if answers:
        logger.info(f"answer list of variable concept {variable_ids}: {len(answers)} answers")
    with_context = is_category and bool(variable_label) and category_context_query()
    own_ids = {concept_key(i) for i in (variable_ids or [])} if is_category else set()
    NA = lambda: [RetrieverResultsModel(label="na", code="na", omop_id="na", vocab=None)]  # noqa: E731

    # 1. cache and answer list, in this thread (the row's sqlite connection may only be used by its own thread)
    found, pending = {}, []
    for q_value in values:
        if not q_value:
            found[q_value] = NA()
            continue
        result = find_entity_in_db(q_value, db)
        cached_candidate = None
        if result and values_type == "additional" and not same_name(q_value, result[0].label):
            # a context term mapped earlier to a concept with another name was mapped for that variable
            # ("current" -> current smoker); here the cached concept is only one candidate for the ranking
            logger.info(f"cached context {q_value!r} -> {result[0].label!r} has another name: ranked, not reused")
            metrics.count("cache.context_ranked_instead")
            cached_candidate = cached_doc(result[0])
            result = []
        if result and own_ids and concept_key(result[0].omop_id) in own_ids:
            logger.info(f"cached category {q_value!r} is the variable's own concept: not used")
            metrics.count("category.variable_concept_removed")
            result = []
        if result:
            logger.info(f"found value in RESERVOIR={q_value} = {result}")
            found[q_value] = result
            continue
        ranked_answers = vocab_graph.rank_answers(q_value, answers) if answers else []
        if ranked_answers:
            best = ranked_answers[0][0]
            second = ranked_answers[1][0] if len(ranked_answers) > 1 else -1
            if (best >= ANSWER_PICK_SCORE and best > second
                    and is_negated(q_value) == is_negated(ranked_answers[0][1].metadata["label"])):
                logger.info(f"category {q_value!r} matched in answer list: {ranked_answers[0][1].metadata['label']}")
                metrics.count("match.answer_list")
                found[q_value] = post_process_candidates([ranked_answers[0][1]], max=1)
                continue
        pending.append((q_value, cached_candidate, ranked_answers))

    # 2. search and LLM selection for the rest: the values of one variable are independent, so they run in
    # parallel (CDE_PARALLEL_VALUES); one after another a variable with many categories took > 10 minutes
    def map_value(q_value, cached_candidate, ranked_answers):
        contextaware_value_results = []
        value_results = retriever_docs(q_value, retriever, domain=domain, is_omop_data=is_omop_data, topk=topk)
        if is_category and (ranked_answers or with_context):
            # order: the variable's own answers, then the category search, then the
            # "<variable label>: <category>" search; duplicates dropped
            key = lambda d: d.metadata.get("sid") or d.metadata.get("label")  # noqa: E731
            # own copies: the values run in parallel and the ranking writes its scores into the candidates
            from_answers = [d.model_copy(update={"metadata": dict(d.metadata)}) for _, d in ranked_answers[:ANSWER_CANDIDATES]]
            from_context = retriever_docs(f"{variable_label}: {q_value}", retriever, domain=domain,
                                          is_omop_data=is_omop_data, topk=topk) if with_context else []
            seen, combined = set(), []
            for d in from_answers + list(value_results or []) + list(from_context or []):
                if key(d) not in seen:
                    seen.add(key(d))
                    combined.append(d)
            metrics.count("retrieval.category_extra_candidates", len(combined) - len(value_results or []))
            value_results = combined
        if values_type == "additional":
            contextaware_value_results = retriever_docs(f"{q_value},{main_term}", retriever, domain=domain,
                                                        is_omop_data=is_omop_data, topk=topk)[:5]
        if cached_candidate is not None:
            value_results = [cached_candidate] + [d for d in (value_results or [])
                                                  if d.metadata.get("sid") != cached_candidate.metadata["sid"]]
        value_results = without_variable(value_results, own_ids)
        seen = {d.metadata.get("sid") for d in (value_results or [])}
        value_results = list(value_results or []) + [d for d in contextaware_value_results if d.metadata.get("sid") not in seen]
        if not value_results:
            return NA() if is_category else None
        if matched_docs := exact_match_found(query_text=q_value, documents=value_results, domain=domain):
            logger.info(f"Exact Matched docs for {q_value}: {matched_docs}")
            return post_process_candidates(matched_docs, max=1)
        if values_type == "additional":
            q_value_ = f"{q_value}, context: {main_term}"
        elif with_context or ranked_answers:
            # the category alone is ambiguous ("some problems"): give its variable
            q_value_ = answer_query(q_value, variable_label or main_term, variable_names)
        else:
            q_value_ = q_value
        updated_results, _ = pass_to_chat_llm_chain(q_value_, value_results, llm_name=llm, domain=domain)
        if not updated_results and is_category and rejected(value_results):
            others = without_variable(second_choice_docs(
                [q_value, f"{variable_label}: {q_value}" if with_context else None], domain, topk), own_ids)
            if matched_docs := exact_match_found(query_text=q_value, documents=others, domain=domain):
                return post_process_candidates(matched_docs, max=1)
            if others:
                updated_results, _ = pass_to_chat_llm_chain(q_value_, others, llm_name=llm, domain=domain)
        if updated_results:
            return post_process_candidates(updated_results, max=1)
        return NA() if values_type == "categories" else None

    if pending:
        workers = min(parallel_values(), len(pending))
        if workers > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=workers) as pool:
                mapped = list(pool.map(lambda args: map_value(*args), pending))
        else:
            mapped = [map_value(*args) for args in pending]
        for (q_value, _, _), res in zip(pending, mapped):
            if res is not None:
                found[q_value] = res

    all_values = {v: found[v] for v in values if v in found}  # input order
    return all_values

def process_unit_db(
    unit,
    retriever,
    llm: Any,
    domain: str,
    is_omop_data: bool = False,
    topk: int = 10,
    db: DataManager = None,
):
    unit_results = []
    if unit and unit != "unknown":
        result  = find_entity_in_db(unit, db)
        if len(result) > 0:
            logger.info(f"Found unit in RESERVOIR: {unit} = {result}")
            unit_results = result
        else:
            unit_results = retriever_docs(
                unit, retriever, domain="unit", is_omop_data=is_omop_data, topk=topk
            )
            if unit_results:
                exact_units = exact_match_found(unit, unit_results, domain="unit")
                if len(exact_units) > 0:
                    unit_results = post_process_candidates(exact_units, max=1)
                elif len(unit_results) > 0:
                    llm_results, _ = pass_to_chat_llm_chain(
                        unit, unit_results, llm_name=llm, domain=domain
                    )
                    unit_results = post_process_candidates(llm_results, max=1)
                else:
                    unit_results = [
                        RetrieverResultsModel(
                            label="na",
                            code=None,
                            omop_id=None,
                            vocab=None,
                        )
                    ]

    return unit_results




def filter_results(query, results):
    # pretty_print_docs(results)
    prioritized = []
    non_prioritized = []
    seen_metadata = []  # Use a list to track seen metadata and preserve order
    query = query.strip().lower()  # Normalize the query for comparison

    # First pass: collect prioritized and non-prioritized results
    for res in results:
        label = (
            res.metadata["label"].strip().lower()
        )  # Normalize the label for comparison
        metadata_str = f"{label}|{res.metadata['vocab']}|{res.metadata['scode']}|{res.metadata['sid']}"

        # Check if metadata has already been seen
        if metadata_str not in seen_metadata:
            seen_metadata.append(metadata_str)  # Mark metadata as seen

            if label == query:
                prioritized.append(
                    res
                )  # Add to prioritized list if label matches the query
            else:
                non_prioritized.append(
                    res
                )  # Add to non-prioritized list if label does not match

    # Combine prioritized and non-prioritized lists while preserving their original order
    combined_results = prioritized + non_prioritized
    # print("unique docs")
    # pretty_print_docs(combined_results)
    return combined_results
