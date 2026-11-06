"""Detect variable patterns and sub-patterns in the mapped data dictionaries.

Each row gets one primary pattern (what kind of variable it is) and a set of sub-pattern
features (how it is written and how its mapping is decomposed). The taxonomy drives the
synthetic example generator; the real rows are only used to measure frequencies.

    python scripts/pattern_miner.py [dict_dir] [--out summary.md] [--rows rows.csv]
"""

import argparse
import collections
import csv
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dictionary_kb as kb  # noqa: E402

norm = kb.norm

# ---------- context concept classes (ADDITIONAL CONTEXT names) ----------
CTX_CLASSES = [
    ("time_of_day", r"^(morning|noon|evening|night time|night|afternoon|bedtime)$"),
    ("dose", r"dosage|dose|bioactive substance|^substance$|adjustment|titration|frequency|route"),
    ("sequence", r"^(first|second|third|secondary|primary|last|previous|\d+(st|nd|rd|th))$"),
    ("unit_meta", r"^(unit|other|other unit)$"),
    ("reference_range", r"limit of reference range|reference range"),
    ("statistic", r"^(total|maximal|maximum|minimal|minimum|mean|average|median|peak|change)$"),
    ("temporal", r"date|time|duration|since last|age|year|month|onset|period|interval"),
    ("method_source", r"echocardiograph|electrocardiogra|ecg|mri|magnetic resonance|ultrasound|x-ray|"
                      r"tomograph|holter|questionnaire|self-report|reported|phenx|wearable|device"),
    ("reason_cause", r"reason|cause|due to|because"),
    ("event_outcome", r"hospitali[sz]ation|admission|death|readmission|event|discharge|suspended|stopped"),
    ("family", r"mother|father|sibling|brother|sister|family|parent|maternal|paternal"),
    ("anatomy_side", r"^(left|right|bilateral)\b|ventric|atri|valve|artery|vein"),
    ("severity_type", r"^(type|severity|severity score|grade|stage|class)$"),
]
CTX_RE = [(name, re.compile(rx, re.I)) for name, rx in CTX_CLASSES]


def ctx_class(name):
    for cls, rx in CTX_RE:
        if rx.search(name):
            return cls
    return "clinical_concept"  # e.g. "hypertensive disorder" as context of a hospitalisation


# ---------- category sets ----------
def category_type(cat_names, raw):
    cats = [norm(c) for c in cat_names]
    s = set(cats)
    if not cats and not raw:
        return None
    if s <= {"yes"}:
        return "checkbox_yes"
    if s <= {"yes", "no"}:
        return "binary_yes_no"
    if {"yes", "no"} <= s and s & {"unknown", "not known", "not applicable", "not done", "possible", "missing"}:
        return "yes_no_plus_unknown"
    if s & {"male", "female"}:
        return "sex"
    if any("class" in c and ("i" in c.split() or "iv" in c.split() or "ii" in c.split()) for c in cats) or \
            any("new york heart association" in c for c in cats):
        return "class_grade"
    if s & {"mild", "moderate", "severe"}:
        return "severity"
    if s & {"never", "former", "current", "ex-smoker", "current smoker", "never smoked", "former smoker"}:
        return "status_never_former_current"
    if any(re.search(r"per week|a day|per day|times|always|often|sometimes|rarely|never|days", c) for c in cats):
        return "frequency_likert"
    if any(re.search(r"applies|agree|limited|difficult|satisf|not at all|a little|quite|very", c) for c in cats):
        return "agreement_likert"
    if any(re.search(r"per liter|per litre|mg/dl|mmol|unit", c) for c in cats) or s == {"other", "millimole per liter"}:
        return "unit_choice"
    if len(cats) >= 5:
        return "nominal_many"
    return "nominal_few"


def coding_style(raw):
    if not raw:
        return None
    r = re.sub(r"\s+", "", raw.lower())
    first = r.split("|")[0]
    if "=" not in first:
        return "labels_only"
    code = first.split("=")[0]
    if code in ("true", "false"):
        return "true_false"
    if code in ("ja", "nee", "nein", "si", "sì", "oui", "non"):
        return "non_english_codes"
    if code in ("yes", "no", "y", "n"):
        return "text_codes"
    if re.fullmatch(r"-?\d+", code):
        codes = [int(c.split("=")[0]) for c in r.split("|") if re.fullmatch(r"-?\d+", c.split("=")[0])]
        if codes and min(codes) >= 2:
            return "numeric_offset"  # e.g. 2=no|3=yes
        return "numeric_0_or_1_based"
    return "other_codes"


# ---------- units ----------
UNIT_CLASSES = [
    ("date_format", r"yyyy|dd|mm/dd|date|datetime"),
    ("percent", r"^%$|percent"),
    ("pressure", r"mm ?hg|mmhg|kpa"),
    ("rate", r"/min|bpm|beats|per minute|breaths"),
    ("dose_mass", r"^(mg|g|ug|µg|mcg|iu|ie|units?)( ?\(.*\))?$|^milligram|^miligram"),
    ("concentration", r"/(l|dl|ml|ul|µl|mmol|mol)\b|/l$|mol/|g/l|g/dl|/ul|10\*|10\^|109/l|u/l|iu/l"),
    ("length_area_volume", r"^(mm|cm|m|cm2|m2|ml|l|fl|cm/s|mm2)$|meter|liter|litre"),
    ("body_mass", r"^kg$|kilogram|kg/m2|lb"),
    ("duration", r"^(days?|years?|months?|weeks?|wk|hours?|h|min|minutes?|s|sec|ms|msec)$"),
    ("score_count", r"points|score|n$|count|number|times"),
]
UNIT_RE = [(n_, re.compile(rx, re.I)) for n_, rx in UNIT_CLASSES]


def unit_class(u):
    if not u:
        return None
    u = norm(u).strip("()")
    for cls, rx in UNIT_RE:
        if rx.search(u):
            return cls
    return "other_unit"


# ---------- visits ----------
VISIT_STYLES = [
    ("visit_date", r"^visit date$|^date of visit$"),
    ("baseline_word", r"baseline|entry|enrol|screen|^m0$|month 0|visit ?0\b|visit ?1\b(?!\d)|^v1$"),
    ("visit_k_over_months", r"visit ?\d+ ?/ ?\d+ ?(months?|year)"),
    ("month_n", r"^(month|m) ?\d+$"),
    ("follow_up_n", r"follow[- ]?up|\bfu\b|-month|-year"),
    ("study_day", r"study day|day \d+|days of visit"),
    ("end_of_study", r"end of study|close[- ]?out|final"),
    ("event_date", r"event"),
    ("visit_k", r"^visit ?\d+$|^v\d+$"),
]
VISIT_RE = [(n_, re.compile(rx, re.I)) for n_, rx in VISIT_STYLES]


def visit_style(v):
    if not v:
        return None
    for cls, rx in VISIT_RE:
        if rx.search(norm(v)):
            return cls
    return "other_visit"


# ---------- label surface features ----------
LANG_HINTS = {
    "german": r"\b(und|der|die|das|mit|nein|ja|herz|insuffizienz|blutdruck|gewicht|größe|groesse|"
              r"rauchen|raucher|jahr|monat|datum|tag|anzahl|seit|vorhof|niere|zucker)\b|[äöüß]",
    "italian": r"\b(di|del|della|dei|con|sì|cuore|scompenso|pressione|peso|altezza|fumo|anno|mese|"
               r"giorno|numero|data|terapia|ricovero)\b",
    "dutch": r"\b(van|het|een|nee|hart|bloeddruk|gewicht|lengte|roken|jaar|maand|datum|aantal|sinds|"
             r"opname|ziekenhuis)\b",
}
LANG_RE = {k: re.compile(v, re.I) for k, v in LANG_HINTS.items()}
ABBREV_RE = re.compile(r"\b[A-Z][A-Z0-9\-]{1,6}\b")
QUESTION_RE = re.compile(r"\?|^(how|do you|did you|have you|are you|in the (past|last))|:\s*(how|do|did|have)", re.I)

LABEL_FLAGS = [
    ("date_field", r"\bdate\b|\bdatum\b|\bdata\b|\bwhen\b"),
    ("time_field", r"\btime\b|\bhour\b|\bclock\b"),
    ("age_field", r"\bage\b|\bage at\b|\bjahre alt\b"),
    ("duration_field", r"duration|how long|\byears since\b|length of"),
    ("count_field", r"number of|\bcount\b|\bn of\b|how many|\bfrequency\b"),
    ("history_of", r"history of|\bh/o\b|\bhx\b|previous|prior|past|ever had|ever diagnosed"),
    ("family_history", r"family|mother|father|sibling|parent|maternal|paternal"),
    ("since_last_visit", r"since (the )?last (visit|encounter|contact)|since previous|during follow"),
    ("visit_code_in_label", r"^f\d+\b|\bv\d+\b|visit ?\d+|month \d+|\d+ ?(month|year)s? follow"),
    ("other_unit", r"other unit|unit other|\bunit\b$"),
    ("reference_range", r"reference range|lower limit|upper limit|normal range|\bULN\b|\bLLN\b"),
    ("identifier", r"\bid\b|identifier|number of patient|patient number|study number|site|centre|center|"
                   r"randomi[sz]ation (number|code)|subject|sequence number|visit name|visit number"),
    ("score_scale", r"score|scale|class|grade|stage|index|questionnaire|nyha|ccs|mmse|phq|kccq|eq-?5d|euroqol|sf-?36"),
    ("dose_timing", r"morning|noon|evening|night|bedtime|daily dose|dose"),
    ("event_prefix", r"^event\b|endpoint|outcome"),
    ("composite", r"\band/or\b|\bor\b|/"),
    ("free_text", r"free text|specify|other, please|comment"),
    ("time_since", r"days from|time from|time to|time since|days to|months to"),
]
LABEL_RE = [(n_, re.compile(rx, re.I)) for n_, rx in LABEL_FLAGS]


def label_features(label, name):
    feats = set()
    low = norm(label)
    for flag, rx in LABEL_RE:
        if rx.search(low):
            feats.add(flag)
    if label and ABBREV_RE.search(label):
        feats.add("abbreviation")
    elif re.search(r"\b(hf|af|mi|ckd|copd|bmi|sbp|dbp|hr|lvef|ef|egfr|hba1c|ace|arb|mra|crt|icd|pci|cabg|tia|ldl|hdl|bnp|crp)\b", low):
        feats.add("abbreviation")
    if QUESTION_RE.search(low) or len(low.split()) > 12:
        feats.add("question_text")
    for lang, rx in LANG_RE.items():
        if rx.search(low):
            feats.add(f"lang_{lang}")
            break
    if name and norm(name) and norm(name) not in low and re.search(r"[_\d]", name):
        feats.add("coded_varname")
    return feats


# ---------- primary pattern ----------
LIFESTYLE_RE = re.compile(r"smok|tobacco|cigar|alcohol|drink|diet|physical activity|exercise|sport|sleep|coffee|"
                          r"\bfood|cheese|\boil\b|fish|meat|fruit|vegetable|bread|milk|\btea\b|wine|beer|salt|sugar|nutrition", re.I)
FUNCTIONAL_RE = re.compile(r"walk(ing)? test|6 ?mwt|six minute|grip strength|exercise test|vo2|spirometr|fev1|"
                           r"timed up|gait speed|chair stand|ergometr", re.I)
LAB_RE = re.compile(r"\[[^\]]*/[^\]]*\]|serum|plasma|\bblood\b|urine|measurement$|\bcount\b|hematocrit|haemoglobin|"
                    r"hemoglobin|corpuscular|cholesterol|triglycerid|glucose|creatinine|protein|peptide|kinase|"
                    r"sodium|potassium|albumin|bilirubin|ferritin|transferrin|interleukin|troponin", re.I)
SIGN_SYMPTOM_CATS = {"binary_yes_no", "checkbox_yes", "yes_no_plus_unknown", "severity"}
EVENT_RE = re.compile(r"adverse event|hospitali|inpatient|outpatient stay|readmission|cause of death|\bdeath\b|"
                      r"censor|endpoint|serious|life threatening", re.I)
ADMIN_RE = re.compile(r"allocation|trial arm|study group|randomi[sz]|category for|information from|consent|"
                      r"\bcentre\b|\bcenter\b|\bsite\b|investigator|\bcrf\b|\bform\b|version", re.I)
ADHERENCE_RE = re.compile(r"complian|adheren", re.I)
DEMOGRAPHIC_RE = re.compile(r"\bsex\b|gender|race|ethnic|education|marital|employment|income|birth|living", re.I)
VITAL_RE = re.compile(r"blood pressure|heart rate|pulse|weight|height|body mass|waist|hip|temperature|respiratory rate|oxygen saturation", re.I)
IMAGING_RE = re.compile(r"echocardiograph|electrocardiogra|\becg\b|\bekg\b|mri|ultrasound|ejection fraction|qrs|qt|"
                        r"ventricular|atrial|lvedd|lvesd|wall thickness|e/e|tapse|doppler|x-ray|ct\b", re.I)


def primary_pattern(r, feats, ctx_cls, cat_t, unit_c):
    domain = kb.norm(r.get("domain"))
    text = norm(f"{r.get('label')} {r.get('var_name')}")
    label_text = norm(r.get("label"))
    if ("identifier" in feats and domain in ("person", "observation", "visit_occurrence", "")) or \
            (ADMIN_RE.search(label_text) and not re.search(r"ecg|rhythm|score|measure", label_text)):
        return "admin_identifier"
    if "reference_range" in feats or "reference_range" in ctx_cls:
        return "reference_range"
    if "other_unit" in feats or cat_t == "unit_choice" or "unit_meta" in ctx_cls and "other" in text:
        return "unit_choice_or_other_unit"
    if "family_history" in feats or "family" in ctx_cls:
        return "family_history"
    if domain == "drug_exposure":
        if "dose" in ctx_cls or "time_of_day" in ctx_cls or unit_c == "dose_mass" or "dose_timing" in feats:
            return "drug_dose_regimen"
        if "temporal" in ctx_cls or {"date_field", "duration_field"} & feats:
            return "drug_dates_duration"
        if "reason_cause" in ctx_cls or "event_outcome" in ctx_cls:
            return "drug_change_reason"
        return "drug_use_status"
    if domain == "death" or "cause of death" in text:
        return "death_cause"
    if "event_prefix" in feats or "since_last_visit" in feats or "event_outcome" in ctx_cls or EVENT_RE.search(text):
        return "event_outcome_followup"
    if ADHERENCE_RE.search(text):
        return "adherence"
    if unit_c == "date_format" or ({"date_field", "time_field", "time_since"} & feats and domain != "measurement"):
        return "date_time_field"
    if domain in ("condition_occurrence", "condition_era"):
        if {"age_field", "duration_field", "date_field"} & feats or "temporal" in ctx_cls:
            return "condition_onset_age_date"
        if "severity_type" in ctx_cls or cat_t in ("severity", "class_grade"):
            return "condition_type_severity"
        return "condition_presence_history"
    if domain in ("procedure_occurrence", "device_exposure"):
        return "procedure_device"
    if LIFESTYLE_RE.search(text):
        return "lifestyle"
    if domain == "person" or DEMOGRAPHIC_RE.search(text):
        return "demographics"
    if cat_t in ("frequency_likert", "agreement_likert") or "question_text" in feats:
        return "questionnaire_item"
    if "score_scale" in feats or cat_t == "class_grade":
        return "score_scale_classification"
    if FUNCTIONAL_RE.search(text):
        return "functional_test"
    if domain == "measurement":
        if IMAGING_RE.search(text) or "method_source" in ctx_cls:
            return "imaging_ecg_measurement"
        if VITAL_RE.search(text) or unit_c in ("pressure", "rate", "body_mass"):
            return "vital_anthropometric"
        if unit_c in ("concentration", "percent") or LAB_RE.search(text):
            return "lab_value"
        if cat_t in SIGN_SYMPTOM_CATS:
            return "clinical_sign_symptom"
        return "measurement_other"
    if domain == "observation" and cat_t in SIGN_SYMPTOM_CATS:
        return "clinical_sign_symptom"
    if domain in ("visit_occurrence", "observation_period"):
        return "visit_period"
    return "observation_other"


def analyse(rows):
    out = []
    for r in rows:
        ctx_cls = sorted({ctx_class(norm(c)) for c in kb.split_pipe(r.get("ctx_names")) if c})
        cat_t = category_type(kb.split_pipe(r.get("cat_names")), r.get("categorical"))
        unit_c = unit_class(r.get("units"))
        feats = label_features(r.get("label") or "", r.get("name") or "")
        pat = primary_pattern(r, feats, ctx_cls, cat_t, unit_c)
        out.append({
            "study": r["study"], "file": r["file"], "line": r["line"], "label": r.get("label"),
            "domain": norm(r.get("domain")), "pattern": pat,
            "ctx_classes": "|".join(ctx_cls), "n_ctx": len(kb.split_pipe(r.get("ctx_names"))),
            "category_type": cat_t or "", "coding_style": coding_style(r.get("categorical")) or "",
            "unit_class": unit_c or "", "visit_style": visit_style(r.get("visits")) or "",
            "features": "|".join(sorted(feats)), "has_formula": bool(r.get("formula")),
        })
    return out


def summarise(res, out_md):
    C = collections.Counter
    lines = ["# Variable patterns in the mapped dictionaries", "",
             f"{len(res)} rows, {len({r['study'] for r in res})} studies. "
             "Pattern = what the variable is; sub-patterns = how it is written / decomposed.", ""]
    by_pat = collections.defaultdict(list)
    for r in res:
        by_pat[r["pattern"]].append(r)
    lines += ["| Pattern | Rows | Studies | Top domains |", "|---|---|---|---|"]
    for pat, rs in sorted(by_pat.items(), key=lambda x: -len(x[1])):
        doms = ", ".join(f"{d} {c}" for d, c in C(r["domain"] for r in rs).most_common(3))
        lines.append(f"| {pat} | {len(rs)} | {len({r['study'] for r in rs})} | {doms} |")
    lines.append("")
    for pat, rs in sorted(by_pat.items(), key=lambda x: -len(x[1])):
        lines += [f"## {pat} ({len(rs)})", ""]
        for field in ("ctx_classes", "category_type", "coding_style", "unit_class", "visit_style"):
            c = C(r[field] or "-" for r in rs).most_common(6)
            lines.append(f"- **{field}**: " + ", ".join(f"{k} {v}" for k, v in c))
        feats = C(f for r in rs for f in r["features"].split("|") if f).most_common(8)
        lines.append("- **label features**: " + ", ".join(f"{k} {v}" for k, v in feats))
        lines.append("")
    # global sub-pattern view
    lines += ["## Sub-patterns across all rows", ""]
    for field in ("ctx_classes", "category_type", "coding_style", "unit_class", "visit_style"):
        c = C(x for r in res for x in (r[field].split("|") if r[field] else ["-"])).most_common(15)
        lines.append(f"- **{field}**: " + ", ".join(f"{k} {v}" for k, v in c))
    feats = C(f for r in res for f in r["features"].split("|") if f).most_common(20)
    lines.append("- **label features**: " + ", ".join(f"{k} {v}" for k, v in feats))
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dict_dir", nargs="?", default="data/updated_dictionaires")
    ap.add_argument("--out", default="data/input/template_review/patterns_summary.md")
    ap.add_argument("--rows", default=None, help="optional per-row CSV (contains real labels; keep local)")
    args = ap.parse_args()
    res = analyse(kb.load_dir(args.dict_dir))
    summarise(res, args.out)
    if args.rows:
        with open(args.rows, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(res[0]))
            w.writeheader()
            w.writerows(res)
    print(f"{len(res)} rows -> {args.out}")


if __name__ == "__main__":
    main()
