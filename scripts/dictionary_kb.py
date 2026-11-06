"""Load the mapped data dictionaries in ``data/updated_dictionaires`` into one table.

Used to analyse mapping quality and to build few-shot examples. Column names differ in case,
spacing and order between dictionaries; they are normalised here.

    python scripts/dictionary_kb.py [dir]          # prints a quality report
"""

import csv
import glob
import io
import os
import re
import sys

COLUMN_ALIASES = {
    "variablename": "name", "variable name": "name",
    "variablelabel": "label", "variable label": "label",
    "categorical": "categorical", "units": "units", "visits": "visits", "formula": "formula",
    "definition": "definition", "vartype": "vartype",
    "variable concept name": "var_name", "variable concept code": "var_code", "variable omop id": "var_id",
    "categorical value concept name": "cat_names", "categorical value concept code": "cat_codes",
    "categorical value omop id": "cat_ids",
    "additional context concept name": "ctx_names", "additional context concept code": "ctx_codes",
    "additional context omop id": "ctx_ids",
    "unit concept name": "unit_name", "unit concept code": "unit_code", "unit omop id": "unit_id",
    "visit concept name": "visit_name", "visit concept code": "visit_code", "visit omop id": "visit_id",
    "domain": "domain",
}

# Studies that are the same cohort (or merges of cohorts) must stay in one group so a
# leave-study-out split does not leak through near-identical rows.
STUDY_GROUPS = [
    (re.compile(r"^merged-dataset", re.I), "MERGED_GISSI_AACHEN_TIME_BIOSTAT_VIENNA"),
    (re.compile(r"^gissi-hf", re.I), "GISSI-HF"),
    (re.compile(r"^rotterdam", re.I), "ROTTERDAM"),
    (re.compile(r"^precordiar", re.I), "PRECORDIAR"),
    (re.compile(r"^bigfoot", re.I), "BIGFOOT"),
    (re.compile(r"horuz", re.I), "HORUZ"),
]


def study_of(filename):
    base = os.path.basename(filename)
    for pattern, group in STUDY_GROUPS:
        if pattern.search(base):
            return group
    return re.split(r"[_ (]", base)[0]


def norm(s):
    return " ".join(str(s).lower().split()) if s is not None else ""


def split_pipe(value):
    if value is None or not str(value).strip():
        return []
    return [v.strip() for v in str(value).split("|")]


def load_dir(directory):
    rows = []
    for path in sorted(glob.glob(os.path.join(directory, "*.csv"))):
        with open(path, encoding="utf-8-sig", errors="replace") as f:
            raw = f.read()
        reader = csv.reader(io.StringIO(raw))
        header = next(reader)
        keys = [COLUMN_ALIASES.get(" ".join(h.lower().split())) for h in header]
        for line_no, values in enumerate(reader, start=2):
            rec = {"file": os.path.basename(path), "study": study_of(path), "line": line_no}
            for key, value in zip(keys, values):
                if key:
                    value = value.strip()
                    rec[key] = value if value and value.lower() not in ("nan", "none") else None
            if rec.get("label") or rec.get("name"):
                rows.append(rec)
    return rows


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else "data/updated_dictionaires"
    data = load_dir(d)
    print(len(data), "rows from", len({r["file"] for r in data}), "files,", len({r["study"] for r in data}), "studies")
