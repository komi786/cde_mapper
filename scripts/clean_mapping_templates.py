"""Mechanical clean-up of ``data/input/mapping_templates.json``.

Usage:
    python scripts/clean_mapping_templates.py [template.json] [--review-dir DIR] [--dry-run]

What it does (idempotent; the original stays in git):

database_data (seed rows of the SQLite cache)
  * drops rows with an empty label / standard label, or no OMOP id ("na" = no mapping)
  * drops labels that are meaningless without context: bare numbers ("1", "8)") and
    roman numerals ("i", "ii", "iv")
  * applies known one-off fixes (KNOWN_CACHE_FIXES)
  * trims whitespace in labels and removes whitespace inside codes ("ucum:\\tg" -> "ucum:g")
  * one mapping per label: if a label has several OMOP ids, keep the row whose standard
    label equals the label (majority if several such rows); otherwise drop the label
    (the LLM path decides in context). Every conflict goes to cache_conflicts.csv.

mapping_rules.all.example_output (extraction few-shot examples)
  * trims whitespace, fixes misspelled domains (DOMAIN_FIXES)
  * clears ``visit`` when the input states no time point (the LLM was being taught to
    invent visits such as "baseline time")
  * one spelling per visit value (most frequent casing)
  * removes exact duplicates; for inputs that still have different outputs keeps the most
    frequent output (first one on a tie) and lists all variants in example_conflicts.csv
  * domains must be in ``param.OMOP_DOMAINS``: condition_era (never a dictionary target),
    misused observation_period (event dates, not coverage spans) and misused death rows are
    reassigned by concept (DOMAIN_RULES); changes -> domain_changes.csv, anything still
    invalid -> invalid_domains.csv

ranking_examples / rel_relevance_examples (few-shot examples for ranking / link prediction)
  * inputs rewritten to the runtime prompt layout (ranking: ``Input: q`` + ``Candidate terms:
    [...]``; link prediction: ``Candidate Terms: [...]`` + ``Medical Query: q``)
  * candidates: trimmed, trailing "." and the old "It has semantic type ..." suffix removed,
    de-duplicated, known typos fixed; broken lists repaired (CANDIDATE_LIST_FIXES) or rebuilt
    from the answers
  * every answer is grounded to a candidate (exact, prefix or near-identical spelling) and
    rewritten to that candidate's text; answers that match nothing are added as candidates
    (ANSWER_FIXES handles invented answers); changes -> choice_example_changes.csv
"""

import argparse
import collections
import csv
import difflib
import importlib.util
import json
import os
import re

DOMAIN_FIXES = {"visit_occurance": "visit_occurrence", "condition_occurence": "condition_occurrence"}

_param_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rag", "param.py")
_spec = importlib.util.spec_from_file_location("cde_param", _param_path)
_param = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_param)  # param.py only sets constants; avoids importing rag/__init__
OMOP_DOMAINS = list(_param.OMOP_DOMAINS)

# Domains whose examples are re-assigned by concept. observation_period keeps only real
# coverage spans; death keeps only death concepts.
REMAP_DOMAINS = {"condition_era", "observation_period", "death"}
KEEP_OBSERVATION_PERIOD = re.compile(r"research study follow-up|last available", re.I)
# First matching rule wins (matched against base_entity). Fallback: condition_occurrence.
DOMAIN_RULES = [
    ("observation", re.compile(r"family history|^fh:", re.I)),
    ("device_exposure", re.compile(r"device|equipment|pacemaker|defibrillator|\bicd\b|stent", re.I)),
    ("procedure_occurrence", re.compile(
        r"bypass graft|angioplasty|percutaneous coronary|\bpci\b|\becg\b|electrocardiogra"
        r"|echocardiogra|blood draw|complete blood count", re.I)),
    ("measurement", re.compile(r"\[[^\]]+/[^\]]+\]", re.I)),  # LOINC-style "[mass/volume]"
    ("death", re.compile(r"death|deceased", re.I)),
    ("visit_occurrence", re.compile(
        r"hospitali[sz]ation|^date of (first )?(visit|examination)$|^time of visit$", re.I)),
    ("observation", re.compile(
        r"h/o|history of|narrative|drinks|smoking|endpoint|randomi[sz]ation|date|time|age at"
        r"|sample|meal|follow-up|pathology", re.I)),
]

KNOWN_CACHE_FIXES = {
    # (label, code) -> replacement code, or None to drop the row
    ("iv", "snomed:42229300"): "snomed:422293003",  # NYHA class IV, digit missing
    ("m", "ucum:cm"): None,  # "m" is metre (separate row), not centimetre
}

INVALID_VISITS = {"compliance behavior"}  # not a time point

KNOWN_VISIT_FIXES = {
    # normalised input -> correct visit
    "date of examination of interim visit after 12 months": "follow-up 1 year",
}

CONTEXT_FREE_LABEL =re.compile(r"^(\d+\)?|[ivx]+)$")

# A time point stated in the input itself (not "since the last visit" / "last 2 weeks").
TIME_POINT = re.compile(
    r"visit:"
    r"|baseline|follow[- ]?up|\bfu\b"
    r"|\b(at|after)\s+\d"  # "at 3 years", not "AT1-receptor"
    r"|\b(month|m|v|visit|week|year)\s*\d"
    r"|\d+\s*-?\s*(months?|years?|weeks?|mo|yr)\s*(follow|fu|visit|after|post)"
    r"|admission|discharge|screening|end of (the )?study|enrol",
    re.I,
)


def norm(s):
    return " ".join(str(s).lower().split())


def strip_strings(value):
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return [strip_strings(v) for v in value]
    return value


def clean_cache(rows, review_rows):
    stats = collections.Counter()
    kept = []
    for r in rows:
        label, std = r.get("variable_label"), r.get("standard_label")
        omop_id, code = r.get("omop_id"), r.get("code")
        if not isinstance(label, str) or not label.strip() or not isinstance(std, str) or not std.strip():
            stats["dropped: empty label"] += 1
            continue
        if omop_id in (None, "", "na") or norm(std) == "na":
            stats["dropped: no omop id"] += 1
            continue
        label = label.strip()
        code = "".join(code.split()) if isinstance(code, str) else code
        key = (norm(label), code)
        if key in KNOWN_CACHE_FIXES:
            if KNOWN_CACHE_FIXES[key] is None:
                stats["dropped: known wrong row"] += 1
                continue
            code = KNOWN_CACHE_FIXES[key]
            stats["fixed: code"] += 1
        if CONTEXT_FREE_LABEL.match(norm(label)):
            stats["dropped: context-free label"] += 1
            continue
        kept.append({**r, "variable_label": label, "standard_label": std.strip(), "code": code})

    groups = collections.OrderedDict()
    for r in kept:
        groups.setdefault(norm(r["variable_label"]), []).append(r)
    out = []
    for label, rs in groups.items():
        ids = collections.Counter(r["omop_id"] for r in rs)
        if len(ids) == 1:
            out.append(rs[0])
            stats["duplicate rows merged"] += len(rs) - 1
            continue
        exact = collections.Counter(r["omop_id"] for r in rs if norm(r["standard_label"]) == label)
        choice = None
        if exact:
            (top, n), *rest = exact.most_common()
            if not rest or rest[0][1] < n:
                choice = top
        if choice is not None:
            out.append(next(r for r in rs if r["omop_id"] == choice))
            stats["conflict: resolved by exact label"] += 1
        else:
            stats["conflict: label dropped"] += 1
        for oid, n in ids.most_common():
            r = next(x for x in rs if x["omop_id"] == oid)
            review_rows.append({
                "label": label, "omop_id": oid, "standard_label": r["standard_label"],
                "code": r["code"], "rows": n,
                "kept": "yes" if oid == choice else "no",
                "rule": "exact label match" if choice is not None else "ambiguous, removed from cache",
            })
    return out, stats


def remap_domain(out):
    """Return (new_domain, rule) for examples in REMAP_DOMAINS, else (domain, None)."""
    domain = out.get("domain")
    if domain not in REMAP_DOMAINS:
        return domain, None
    base = str(out.get("base_entity") or "")
    if domain == "observation_period" and KEEP_OBSERVATION_PERIOD.search(base):
        return domain, None
    for target, pattern in DOMAIN_RULES:
        if pattern.search(base):
            return target, pattern.pattern
    return "condition_occurrence", "default (disease concept)"


def clean_examples(examples, review_rows, domain_rows=None, invalid_rows=None):
    stats = collections.Counter()
    domain_rows = [] if domain_rows is None else domain_rows
    invalid_rows = [] if invalid_rows is None else invalid_rows
    parsed = []
    for e in examples:
        out = json.loads(e["output"]) if isinstance(e["output"], str) else dict(e["output"])
        out = {k: strip_strings(v) for k, v in out.items()}
        if out.get("domain") in DOMAIN_FIXES:
            out["domain"] = DOMAIN_FIXES[out["domain"]]
            stats["fixed: domain spelling"] += 1
        new_domain, rule = remap_domain(out)
        if new_domain != out.get("domain"):
            domain_rows.append({"input": e["input"].strip(), "base_entity": out.get("base_entity"),
                                "old_domain": out.get("domain"), "new_domain": new_domain, "rule": rule})
            stats[f"domain: {out.get('domain')} -> {new_domain}"] += 1
            out["domain"] = new_domain
        if out.get("domain") not in OMOP_DOMAINS:
            invalid_rows.append({"input": e["input"].strip(), "base_entity": out.get("base_entity"),
                                 "domain": out.get("domain")})
            stats["invalid domain (left unchanged)"] += 1
        if out.get("visit") and norm(out["visit"]) in INVALID_VISITS:
            out["visit"] = None
            stats["cleared: invalid visit value"] += 1
        elif out.get("visit") and not TIME_POINT.search(e["input"]):
            out["visit"] = None
            stats["cleared: visit not in input"] += 1
        fixed_visit = KNOWN_VISIT_FIXES.get(norm(e["input"]))
        if fixed_visit and out.get("visit") != fixed_visit:
            out["visit"] = fixed_visit
            stats["fixed: wrong visit"] += 1
        parsed.append((e["input"].strip(), out))

    spellings = collections.defaultdict(collections.Counter)
    for _, o in parsed:
        if isinstance(o.get("visit"), str):
            spellings[norm(o["visit"])][o["visit"]] += 1
    canonical = {k: c.most_common(1)[0][0] for k, c in spellings.items()}
    for _, o in parsed:
        if isinstance(o.get("visit"), str) and o["visit"] != canonical[norm(o["visit"])]:
            o["visit"] = canonical[norm(o["visit"])]
            stats["fixed: visit spelling"] += 1

    groups = collections.OrderedDict()
    for inp, o in parsed:
        groups.setdefault(norm(inp), []).append((inp, o))
    result = []
    for key, items in groups.items():
        variants = collections.Counter(json.dumps(o, sort_keys=True) for _, o in items)
        stats["duplicates removed"] += len(items) - len(variants)
        order = list(dict.fromkeys(json.dumps(o, sort_keys=True) for _, o in items))
        best = max(order, key=lambda v: (variants[v], -order.index(v)))
        inp = next(i for i, o in items if json.dumps(o, sort_keys=True) == best)
        best_out = json.loads(best)
        result.append({"input": inp, "output": json.dumps({k: best_out.get(k) for k in items[0][1]})})
        if len(variants) > 1:
            stats["conflict: kept most frequent"] += 1
            stats["conflicting variants removed"] += len(variants) - 1
            for v in order:
                o = json.loads(v)
                diff = [f for f in o if any(json.loads(w).get(f) != o.get(f) for w in order)]
                review_rows.append({
                    "input": inp, "kept": "yes" if v == best else "no", "count": variants[v],
                    "differs_in": "|".join(diff), **{f: json.dumps(o.get(f)) for f in o},
                })
    return result, stats


CANDIDATE_TEXT_FIXES = {"maternal hypertension.n": "maternal hypertension"}

# Used only when the candidate list in the input cannot be parsed (normalised query -> list).
CANDIDATE_LIST_FIXES = {
    "height": ["body height measure", "body height (length)", "general body height (length)",
               "specific body height (length)", "body height stated", "body height growth rate",
               "patient height", "body height", "sitting height"],
}

# (normalised query, normalised answer) -> candidate the answer was meant to be.
ANSWER_FIXES = {
    ("date of baseline visit", "date of"): "date of baseline",
    ("date of baseline visit", "baseline time visit"): "baseline visit",
    ("date of baseline visit", "baseline time visit date"): "baseline visit date",
}

SEMANTIC_TYPE_SUFFIX = re.compile(r"\.?\s*It has semantic type\b.*$", re.I | re.S)
QUERY_PREFIX = re.compile(r"^\s*(query|input|medical query)\s*[:,]\s*", re.I)


def clean_candidate(text):
    text = SEMANTIC_TYPE_SUFFIX.sub("", str(text)).strip()
    text = text.rstrip(".").strip()
    return CANDIDATE_TEXT_FIXES.get(text.lower(), text)


def parse_choice_input(text):
    """Split an example input into (query, candidate list or None); handles old and new layouts."""
    m = re.search(r"candidate terms\s*[:;]\s*", text, re.I)
    if not m:
        return QUERY_PREFIX.sub("", text).strip().rstrip(","), None
    mq = re.search(r"medical query\s*:\s*", text, re.I)
    if mq and mq.start() > m.start():
        query, raw = text[mq.end():], text[m.end():mq.start()]
    else:
        query, raw = text[:m.start()], text[m.end():]
    query = QUERY_PREFIX.sub("", query).strip().rstrip(",;").strip()
    raw = raw.strip().strip('"').strip()
    try:
        import ast
        cands = ast.literal_eval(raw)
        if not isinstance(cands, (list, tuple)):
            cands = None
    except Exception:
        cands = None
    return query, (list(cands) if cands is not None else None)


def ground_answer(answer, candidates):
    """Return (candidate, how) for an answer, or (None, None)."""
    a = norm(clean_candidate(answer))
    by_norm = {norm(c): c for c in candidates}
    if a in by_norm:
        return by_norm[a], "exact"
    prefix = [c for c in candidates if len(a) >= 10 and norm(c).startswith(a)]
    if len(prefix) == 1:
        return prefix[0], "prefix"
    close = difflib.get_close_matches(a, list(by_norm), n=1, cutoff=0.9)
    if close:
        return by_norm[close[0]], "spelling"
    return None, None


RELATIONSHIP_STRENGTH = {"exact match": 4, "synonym": 4, "highly relevant": 3,
                         "partially relevant": 2, "not relevant": 1}


def judgement_strength(item):
    if "score" in item:
        try:
            return float(item["score"])
        except (TypeError, ValueError):
            return -1.0
    return RELATIONSHIP_STRENGTH.get(norm(item.get("relationship", "")), 0)


def render_choice_input(kind, query, candidates):
    if kind == "ranking":
        return f"Input: {query}\nCandidate terms: {candidates}"
    return f"Candidate Terms: {candidates}\n\nMedical Query: {query}"


def clean_choice_examples(section, kind, change_rows):
    stats = collections.Counter()
    for domain, examples in section.items():
        for idx, e in enumerate(examples):
            query, cands = parse_choice_input(e["input"])
            where = f"{kind}:{domain}#{idx}"
            if cands is None:
                cands = CANDIDATE_LIST_FIXES.get(norm(query))
                source = "CANDIDATE_LIST_FIXES" if cands else "rebuilt from answers"
                cands = cands or [o.get("answer", "") for o in e["output"]]
                stats[f"candidate list {source}"] += 1
                change_rows.append({"example": where, "query": query, "change": f"candidate list {source}"})
            cands = list(dict.fromkeys(c for c in (clean_candidate(c) for c in cands) if c))
            new_output, seen = [], {}
            for o in e["output"]:
                answer = o.get("answer", "")
                fixed = ANSWER_FIXES.get((norm(query), norm(clean_candidate(answer))))
                if fixed:
                    match, how = ground_answer(fixed, cands)
                    how = "ANSWER_FIXES"
                else:
                    match, how = ground_answer(answer, cands)
                if match is None:
                    match, how = clean_candidate(answer), "added to candidates"
                    cands.append(match)
                if how not in ("exact",):
                    stats[f"answer {how}"] += 1
                    if how != "prefix" or norm(clean_candidate(answer)) != norm(match):
                        change_rows.append({"example": where, "query": query,
                                            "change": f"answer {how}", "old": answer, "new": match})
                item = {**o, "answer": match}
                if norm(match) in seen:
                    # same candidate judged twice: keep the stronger judgement
                    pos = seen[norm(match)]
                    keep = max((new_output[pos], item), key=judgement_strength)
                    stats["duplicate answer merged"] += 1
                    change_rows.append({"example": where, "query": query, "change": "duplicate answer merged",
                                        "old": f"{new_output[pos]} / {item}", "new": str(keep)})
                    new_output[pos] = keep
                    continue
                seen[norm(match)] = len(new_output)
                new_output.append(item)
            new_input = render_choice_input(kind, query, cands)
            if new_input != e["input"]:
                stats["input rewritten"] += 1
            e["input"], e["output"] = new_input, new_output
    return stats


def write_csv(path, rows):
    if not rows:
        return  # keep the file from an earlier run: a re-run finds nothing left to report
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("template", nargs="?", default="data/input/mapping_templates.json")
    ap.add_argument("--review-dir", default="data/input/template_review")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    with open(args.template, encoding="utf-8") as f:
        data = json.load(f)
    cache_review, example_review = [], []
    rules = data["mapping_rules"]["all"]
    n_cache, n_ex = len(data["database_data"]), len(rules["example_output"])
    data["database_data"], cache_stats = clean_cache(data["database_data"], cache_review)
    domain_changes, invalid_domains, choice_changes = [], [], []
    rules["example_output"], ex_stats = clean_examples(
        rules["example_output"], example_review, domain_changes, invalid_domains)
    choice_stats = collections.Counter()
    choice_stats.update(clean_choice_examples(data.get("ranking_examples", {}), "ranking", choice_changes))
    choice_stats.update(clean_choice_examples(data.get("rel_relevance_examples", {}), "relevance", choice_changes))

    print(f"database_data: {n_cache} -> {len(data['database_data'])}")
    for k, v in sorted(cache_stats.items()):
        print(f"  {k}: {v}")
    print(f"example_output: {n_ex} -> {len(rules['example_output'])}")
    for k, v in sorted(ex_stats.items()):
        print(f"  {k}: {v}")
    print("ranking / relevance examples:")
    for k, v in sorted(choice_stats.items()):
        print(f"  {k}: {v}")
    if args.dry_run:
        return
    tmp = args.template + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)
    os.replace(tmp, args.template)
    os.makedirs(args.review_dir, exist_ok=True)
    write_csv(os.path.join(args.review_dir, "cache_conflicts.csv"), cache_review)
    write_csv(os.path.join(args.review_dir, "example_conflicts.csv"), example_review)
    write_csv(os.path.join(args.review_dir, "domain_changes.csv"), domain_changes)
    write_csv(os.path.join(args.review_dir, "invalid_domains.csv"), invalid_domains)
    write_csv(os.path.join(args.review_dir, "choice_example_changes.csv"), choice_changes)
    print(f"review files in {args.review_dir}")


if __name__ == "__main__":
    main()
