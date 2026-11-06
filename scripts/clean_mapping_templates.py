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
"""

import argparse
import collections
import csv
import json
import os
import re

DOMAIN_FIXES = {"visit_occurance": "visit_occurrence", "condition_occurence": "condition_occurrence"}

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


def clean_examples(examples, review_rows):
    stats = collections.Counter()
    parsed = []
    for e in examples:
        out = json.loads(e["output"]) if isinstance(e["output"], str) else dict(e["output"])
        out = {k: strip_strings(v) for k, v in out.items()}
        if out.get("domain") in DOMAIN_FIXES:
            out["domain"] = DOMAIN_FIXES[out["domain"]]
            stats["fixed: domain spelling"] += 1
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


def write_csv(path, rows):
    if not rows:
        if os.path.exists(path):
            os.remove(path)
        return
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
    rules["example_output"], ex_stats = clean_examples(rules["example_output"], example_review)

    print(f"database_data: {n_cache} -> {len(data['database_data'])}")
    for k, v in sorted(cache_stats.items()):
        print(f"  {k}: {v}")
    print(f"example_output: {n_ex} -> {len(rules['example_output'])}")
    for k, v in sorted(ex_stats.items()):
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
    print(f"review files in {args.review_dir}")


if __name__ == "__main__":
    main()
