# CDE-Mapper

![image](https://github.com/user-attachments/assets/54577286-9d04-45a3-852e-66684bd1a2fc)

CDE-Mapper reads a clinical study **data dictionary** (one row per variable) and suggests, for every row,
standard **OMOP concepts** (SNOMED, LOINC, RxNorm, ATC, UCUM, ...) for:

- the variable itself (e.g. "creatinine in serum" → LOINC 2160-0)
- its context (e.g. "history of", "left", "fasting")
- its categorical values (e.g. "never / former / current")
- its unit and its visit

A person then **reviews** the suggestions. CDE-Mapper uses a language model (LLM) to read the labels and a
search index of the OMOP vocabularies to find the concepts.

About the published article and how to reproduce it: [PAPER.md](PAPER.md).

---

## 1. Before you start: access

You need three things from the project team (or your own servers):

| What | Why | Goes in |
|---|---|---|
| LiteLLM address + key | the language model | `.env` |
| Qdrant key | the concept search index | `.env` |
| file `concept_mapping_2_lexical.npz` | needed by the search | `resources/vocab/` |

## 2. Install (once)

Python 3.11 or 3.12.

```bash
git clone https://github.com/komi786/cde_mapper.git
cd cde_mapper
python -m venv .venv
.venv/bin/pip install -e .
```

Create a file named `.env` in the `cde_mapper` folder:

```bash
LITELLM_BASE_URL=https://<litellm-address>/v1
LITELLM_API_KEY=<your key>
QDRANT_API_KEY=<your key>
LITELLM_THINKING=off
```

## 3. Try it on the example

```bash
.venv/bin/python run.py --flag inference --custom_data --is_omop_data \
  --llm_id litellm/qwen3.8-g2 \
  --input_file examples/example_dictionary.csv
```

This maps the 5 rows of [examples/example_dictionary.csv](examples/example_dictionary.csv) in about 2 minutes
and writes `examples/example_dictionary_mapped.csv`. The first run takes longer (models are downloaded).

## 4. Prepare your dictionary

One row per variable, with a header row. Accepted files: `.csv` (separated by `,`, `;` or tab), `.tsv`,
`.xlsx` / `.xls` (first sheet). Column names are not case-sensitive.

| Column | Required | Format | Example |
|---|---|---|---|
| `VARIABLENAME` | yes | the variable's name in the study | `crea` |
| `VARIABLELABEL` | yes | what the variable measures, in words | `creatinine in serum` |
| `VARTYPE` | no | `numeric`, `categorical`, `date` or `text` | `numeric` |
| `UNITS` | no | unit as written in the study | `mg/dl` |
| `CATEGORICAL` | for categorical variables | `code=label`, separated by `\|` | `0=no\|1=yes` |
| `VISITS` | no | one or more visits, separated by `\|` | `baseline\|follow-up 12 months` |
| `FORMULA` | no | how a derived variable is calculated | `weight / height^2` |
| `DEFINITION` | no | extra description | |

**Categorical values** must be `code=label` pairs separated by `|`:

- correct: `0=no|1=yes`, `1=never|2=former|3=current`
- not accepted: `yes|no` (no codes), `0=no;1=yes` or `0=no, 1=yes` (wrong separator), `1=yes|1=no`
  (repeated code)

A variable with invalid categorical values is still mapped, but without its categories. These variables are
listed on screen and in `<input>_category_issues.csv` next to your file: fix them and run again.

Example ([examples/example_dictionary.csv](examples/example_dictionary.csv)):

```csv
VARIABLENAME,VARIABLELABEL,VARTYPE,UNITS,CATEGORICAL,VISITS
crea,creatinine in serum,numeric,mg/dl,,baseline
smoke,smoking status,categorical,,1=never|2=former|3=current,baseline|follow-up 12 months
sbp,systolic blood pressure,numeric,mmHg,,baseline|follow-up 12 months
asa,taking aspirin,categorical,,0=no|1=yes,baseline
diab,history of diabetes mellitus,categorical,,0=no|1=yes,baseline
```

## 5. Map your dictionary

Run this from the `cde_mapper` folder. Change only the two file paths:

```bash
.venv/bin/python run.py --flag inference --custom_data --is_omop_data \
  --llm_id litellm/qwen3.8-g2 \
  --input_file path/to/my_dictionary.csv \
  --output_file path/to/my_dictionary_mapped.csv
```

- Keep `--flag inference --custom_data --is_omop_data` exactly as shown.
- Optional: `--limit 20` maps only the first 20 rows (a quick check before a long run).
- Optional: `--llm_id litellm/<model>` to use another model on the LiteLLM server (e.g. `litellm/gemma4-g1`).
- **Do not use** the other options of `run.py` (`--flag recreate`, `--flag update`, `--collection_name`,
  `--vector_path`, `--model_id`, `--retriever_type`, `--document_file_path`, `--embedding_type`, `--eval`,
  `--topk`). They belong to the old search index and to evaluation; `--flag recreate` deletes and rebuilds a
  shared index.

A run takes roughly 10–20 seconds per row. If it stops, the rows finished so far are kept in the log (below).

## 6. The output

The output file has your columns plus these, for each part of the mapping:

| Part | Columns | Several values |
|---|---|---|
| Variable | `Variable Concept Name`, `Variable Concept Code`, `Variable OMOP ID` | one concept |
| Context | `Additional Context Concept Name`, `… Code`, `… OMOP ID` | separated by `\|` |
| Categories | `Categorical Values Concept Name`, `… Code`, `… OMOP ID` | one per category, in the order of `CATEGORICAL`, separated by `\|` |
| Unit | `Unit Concept Name`, `Unit Concept Code`, `Unit OMOP ID` | one concept |
| Visit | `Visit Concept Name`, `Visit Concept Code`, `Visit OMOP ID` | one per visit, separated by `\|` |
| Domain | `Domain` | the OMOP table, e.g. `measurement`, `condition_occurrence`, `drug_exposure` |
| Review | `REVIEW` | empty, for you to fill in |

Codes are written as `vocabulary:code`, e.g. `loinc:2160-0`. The OMOP ID is the concept's id in the OMOP
vocabularies (searchable on [athena.ohdsi.org](https://athena.ohdsi.org)).

Output of the example (main columns):

| VARIABLELABEL | Variable Concept | Categories | Unit | Visit | Domain |
|---|---|---|---|---|---|
| creatinine in serum | Creatinine [Mass/volume] in Serum or Plasma (`loinc:2160-0`) | | milligram per deciliter (`ucum:mg/dl`) | baseline time | measurement |
| smoking status | tobacco smoking status (`loinc:72166-2`) | never \| former user \| current | | baseline time \| Follow-up 1 year | observation |
| systolic blood pressure | systolic blood pressure (`loinc:8480-6`) | | millimeter mercury column (`ucum:mm[hg]`) | baseline time \| Follow-up 1 year | measurement |
| taking aspirin | aspirin (`rxnorm:1191`) | no \| yes | | baseline time | drug_exposure |
| history of diabetes mellitus | diabetes mellitus (`snomed:73211009`) | no \| yes | | baseline time | condition_occurrence |

## 7. Reviewing the output

Check each row and write one word in the `REVIEW` column:

| REVIEW | When |
|---|---|
| `accept` | every filled concept is right, and every empty one is right to be empty |
| `corrected` | something was wrong or missing and **you fixed it** in the concept columns (name, code and OMOP ID) |
| `reject` | the mapping is wrong and you could not fix it |
| *(empty)* | not reviewed yet |

What to check:

1. **Variable**: does the concept mean the same as the label? Not broader ("blood pressure" for systolic
   blood pressure), not narrower, not a different thing.
2. **Context, categories, unit, visit**: same question for each. Categories must be in the same order as in
   `CATEGORICAL`.
3. **Domain**: the right OMOP table (a lab value → `measurement`, a diagnosis → `condition_occurrence`, a
   medicine → `drug_exposure`).

**Empty cells.** CDE-Mapper leaves a cell empty when no candidate fitted, rather than guess. If a fitting
concept exists, look it up on [athena.ohdsi.org](https://athena.ohdsi.org), fill in name, code and OMOP ID, and
write `corrected`. If no concept exists, leave it empty: the row can still be `accept`.

**Fixing a concept.** Replace all three columns of that part (name, code as `vocabulary:code`, OMOP ID), so
they describe the same concept. For several values, keep the `|` separators and the order.

Reviewed rows (`accept`, `corrected`) can later be added to the shared knowledge so the next dictionaries are
mapped better. A run never adds anything on its own.

## 8. Logs and settings

Each run writes to `resources/logs/`: `log_<time>.txt` (full log), `log_<time>_rows.jsonl` (every finished row,
so a stopped run keeps its rows) and `metrics_<time>.json` (counts and timings).

Optional settings in `.env`:

```bash
CDE_PARALLEL_ROWS=4      # rows mapped at the same time; lower it on a busy shared server (1 = one at a time)
CDE_ROW_TIMEOUT=600      # seconds per row; a slower row is left empty and the run goes on
CDE_REVIEW_LLM=          # e.g. litellm/gemma4-g1: a second model writes a check of each row for the reviewer
```

---

## For developers

### How it works

For every row: (1) the LLM splits the label into main concept, context, categories, unit and visit, guided by
curated examples (`data/input/decomposition_examples.json`) and earlier reviewed mappings
(`data/input/mapping_templates.json`); (2) concepts already reviewed are taken from the cache (`variables.db`);
(3) candidates are searched in the Qdrant collection `concept_mapping_2` (SapBERT + BioLORD multivectors and a
lexical vector, fused on the server); units are matched by UCUM code first; (4) the LLM grades the candidates
against the row (same, broader, narrower, different, unrelated) and never forces one when none fits; categories
of a questionnaire item are taken from its answer list in the vocabulary graph when they match.

### Building the vocabulary graph and the collection yourself

Needs an [Athena](https://athena.ohdsi.org) download (free account; some vocabularies, e.g. CPT4, need a UMLS
licence) and preferably a GPU.

```bash
# 1. vocabulary graph -> resources/vocab/omop_graph.npz
.venv/bin/python -m rag.vocab_graph --athena path/to/athena_download [--icare path/to/project_vocab.csv]

# 2. Qdrant collection (~600k concepts) and its lexical table resources/vocab/<name>_lexical.npz
.venv/bin/python -m rag.concept_collection --collection concept_mapping_2
#    test first: --collection concept_mapping_2_test --limit 2000
```

The Qdrant address is set in `rag/param.py` (`VECTOR_PATH`, `QDRANT_PORT`). Vocabulary files, the graph, the
lexical table and the collection are derived from licensed vocabularies: **never commit them**
(`resources/vocab/` is excluded from git). Never commit `.env` or study data.

### Tests

```bash
.venv/bin/python tests/verify_bugfixes.py
.venv/bin/python tests/test_consensus.py
```

### Contributing

Fork the repository, create a branch, commit and open a pull request. Keep licensed vocabulary data, keys and
study data out of commits.

## Citation

If you use CDE-Mapper, please cite the article (details and BibTeX in [PAPER.md](PAPER.md)):

> K. Gilani et al. CDE-Mapper: Using retrieval-augmented language models for linking clinical data elements to
> controlled vocabularies. *Computers in Biology and Medicine* 196 (2025) 110745.
> https://doi.org/10.1016/j.compbiomed.2025.110745

![License](https://img.shields.io/badge/license-MIT-blue.svg)
