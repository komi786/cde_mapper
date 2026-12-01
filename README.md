# CDE-Mapper

[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.compbiomed.2025.110745-blue)](https://doi.org/10.1016/j.compbiomed.2025.110745)
![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)

![image](https://github.com/user-attachments/assets/54577286-9d04-45a3-852e-66684bd1a2fc)

CDE-Mapper is a retrieval-augmented framework for mapping clinical data elements in study data dictionaries to
standard concepts of the OMOP Common Data Model vocabularies (SNOMED CT, LOINC, RxNorm, ATC, UCUM and others).
For each variable it proposes concepts for:

- the variable (e.g. *creatinine in serum* → LOINC 2160-0)
- its context (e.g. *history of*, *left*, *fasting*)
- its categorical values (e.g. *never*, *former*, *current*)
- its unit and visit

Proposed mappings are intended for expert review. The framework is designed for small, locally hosted large
language models (LLMs): the LLM interprets the variable description and assesses candidate concepts, while
vocabulary knowledge is provided by retrieval over the OMOP vocabularies.

The published article and instructions to reproduce its results are described in [PAPER.md](PAPER.md).

## Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Configuration](#configuration)
- [Quick start](#quick-start)
- [Input format](#input-format)
- [Usage](#usage)
- [Output format](#output-format)
- [Review of mappings](#review-of-mappings)
- [Logging and optional settings](#logging-and-optional-settings)
- [Method overview](#method-overview)
- [Building the vocabulary resources](#building-the-vocabulary-resources)
- [Testing](#testing)
- [Citation](#citation)
- [License](#license)

## Requirements

- Python 3.11 or 3.12
- Access to an OpenAI-compatible LLM endpoint via [LiteLLM](https://github.com/BerriAI/litellm)
- Access to a [Qdrant](https://qdrant.tech) server (≥ 1.10) holding the concept collection `concept_mapping_2`
- The lexical index of the collection, `resources/vocab/concept_mapping_2_lexical.npz`

Access credentials for the project's LiteLLM and Qdrant servers, and the lexical index file, are available from
the maintainers on request. Alternatively, the collection can be built from an OMOP vocabulary download (see
[Building the vocabulary resources](#building-the-vocabulary-resources)).

## Installation

```bash
git clone https://github.com/komi786/cde_mapper.git
cd cde_mapper
python -m venv .venv
.venv/bin/pip install -e .
```

The embedding models (SapBERT, BioLORD-2023) are downloaded from Hugging Face on first use.

## Configuration

Create a `.env` file in the repository root:

```bash
LITELLM_BASE_URL=https://<litellm-host>/v1
LITELLM_API_KEY=<api-key>
QDRANT_API_KEY=<api-key>
LITELLM_THINKING=off
```

The Qdrant server address is set in `rag/param.py` (`VECTOR_PATH`, `QDRANT_PORT`). The `.env` file must not
be committed.

## Quick start

Map the example dictionary provided in [examples/example_dictionary.csv](examples/example_dictionary.csv):

```bash
.venv/bin/python run.py --flag inference --custom_data --is_omop_data \
  --llm_id litellm/qwen3.8-g2 \
  --input_file examples/example_dictionary.csv
```

The result is written to `examples/example_dictionary_mapped.csv`. Mapping the five example variables takes
approximately two minutes; the first run takes longer because the embedding models are downloaded.

## Input format

The input is a data dictionary with a header row and one row per variable. Supported formats are `.csv`
(comma-, semicolon- or tab-separated), `.tsv`, `.xlsx` and `.xls` (first sheet). Column names are
case-insensitive.

| Column | Required | Description | Example |
|---|---|---|---|
| `VARIABLENAME` | yes | variable name in the study | `crea` |
| `VARIABLELABEL` | yes | description of the variable | `creatinine in serum` |
| `VARTYPE` | no | data type, see below | `float` |
| `UNITS` | no | unit of measurement | `mg/dl` |
| `CATEGORICAL` | for categorical variables | `code=label` pairs separated by `\|` | `0=no\|1=yes` |
| `VISITS` | no | one or more visits separated by `\|` | `baseline\|follow-up 12 months` |
| `FORMULA` | no | derivation of a computed variable | `weight / height^2` |
| `DEFINITION` | no | additional description | |

**Data types.** `VARTYPE` is case-insensitive; the following values are recognised:

| Type | Accepted values |
|---|---|
| numeric | `int`, `integer`, `float`, `double`, `decimal`, `real`, `num`, `numeric`, `number` |
| categorical | `cat`, `categorical`, `factor`, `bool`, `boolean`, `binary` |
| date | `date`, `datetime`, `time`, `timestamp` |
| text | `str`, `string`, `text`, `char`, `varchar` |

A variable with values in `CATEGORICAL` is treated as categorical even when `VARTYPE` is numeric (e.g. codes
stored as `int`). Unrecognised or missing values are ignored.

**Categorical values.** Each category must be given as a `code=label` pair, and pairs must be separated by `|`.

| Valid | Invalid |
|---|---|
| `0=no\|1=yes` | `yes\|no` (codes missing) |
| `1=never\|2=former\|3=current` | `0=no;1=yes`, `0=no, 1=yes` (wrong separator) |
| | `1=yes\|1=no` (duplicate code) |

Variables with invalid categorical values are mapped without their categories. They are reported on the console
and written to `<input>_category_issues.csv` in the input directory.

Example input:

```csv
VARIABLENAME,VARIABLELABEL,VARTYPE,UNITS,CATEGORICAL,VISITS
crea,creatinine in serum,numeric,mg/dl,,baseline
smoke,smoking status,categorical,,1=never|2=former|3=current,baseline|follow-up 12 months
sbp,systolic blood pressure,numeric,mmHg,,baseline|follow-up 12 months
asa,taking aspirin,categorical,,0=no|1=yes,baseline
diab,history of diabetes mellitus,categorical,,0=no|1=yes,baseline
```

## Usage

Run from the repository root:

```bash
.venv/bin/python run.py --flag inference --custom_data --is_omop_data \
  --llm_id litellm/qwen3.8-g2 \
  --input_file <path/to/dictionary.csv> \
  --output_file <path/to/dictionary_mapped.csv>
```

| Argument | Description |
|---|---|
| `--flag inference --custom_data --is_omop_data` | required for mapping a data dictionary; use as shown |
| `--input_file` | data dictionary to map |
| `--output_file` | output file (default: `<input>_mapped.csv`) |
| `--llm_id` | model on the LiteLLM endpoint, e.g. `litellm/qwen3.8-g2`, `litellm/gemma4-g1` |
| `--limit N` | map only the first *N* rows (optional) |

The remaining arguments of `run.py` (`--flag recreate`, `--flag update`, `--collection_name`, `--vector_path`,
`--model_id`, `--retriever_type`, `--document_file_path`, `--embedding_type`, `--eval`, `--topk`) relate to the
legacy index and to benchmark evaluation and are not used for mapping dictionaries. Note that
`--flag recreate` deletes and rebuilds a shared index.

Mapping takes approximately 10–20 seconds per variable with the default settings.

## Output format

The output file contains the input columns followed by the mapping columns below. Concept codes are given as
`vocabulary:code` (e.g. `loinc:2160-0`); OMOP IDs are OMOP `concept_id` values, which can be looked up in
[Athena](https://athena.ohdsi.org).

| Element | Columns | Multiple values |
|---|---|---|
| Variable | `Variable Concept Name`, `Variable Concept Code`, `Variable OMOP ID` | — |
| Context | `Additional Context Concept Name`, `… Code`, `… OMOP ID` | separated by `\|` |
| Categorical values | `Categorical Values Concept Name`, `… Code`, `… OMOP ID` | one per category, in input order, separated by `\|` |
| Unit | `Unit Concept Name`, `Unit Concept Code`, `Unit OMOP ID` | — |
| Visit | `Visit Concept Name`, `Visit Concept Code`, `Visit OMOP ID` | one per visit, separated by `\|` |
| Domain | `Domain` | OMOP CDM table, e.g. `measurement`, `condition_occurrence`, `drug_exposure` |
| Review | `REVIEW` | empty; completed during review |

Output for the example input (selected columns):

| VARIABLELABEL | Variable concept | Categorical values | Unit | Visit | Domain |
|---|---|---|---|---|---|
| creatinine in serum | Creatinine [Mass/volume] in Serum or Plasma (`loinc:2160-0`) | | milligram per deciliter (`ucum:mg/dl`) | baseline time | measurement |
| smoking status | tobacco smoking status (`loinc:72166-2`) | never \| former user \| current | | baseline time \| Follow-up 1 year | observation |
| systolic blood pressure | systolic blood pressure (`loinc:8480-6`) | | millimeter mercury column (`ucum:mm[hg]`) | baseline time \| Follow-up 1 year | measurement |
| taking aspirin | aspirin (`rxnorm:1191`) | no \| yes | | baseline time | drug_exposure |
| history of diabetes mellitus | diabetes mellitus (`snomed:73211009`) | no \| yes | | baseline time | condition_occurrence |

## Review of mappings

Each mapped row is assessed by a reviewer, who records the outcome in the `REVIEW` column:

| Value | Meaning |
|---|---|
| `accept` | all proposed concepts are correct, and every empty field correctly has no concept |
| `corrected` | one or more concepts were incorrect or missing and have been corrected in the mapping columns |
| `reject` | the mapping is incorrect and could not be corrected |
| *(empty)* | not yet reviewed |

**Review criteria.**

1. *Variable concept*: the concept has the same meaning as the variable; it is neither broader (e.g. *blood
   pressure* for systolic blood pressure) nor narrower, nor a different concept.
2. *Context, categorical values, unit and visit*: the same criterion applies to each element. Categorical value
   concepts must follow the order of the `CATEGORICAL` column.
3. *Domain*: the OMOP CDM table matches the type of data (e.g. laboratory results → `measurement`, diagnoses →
   `condition_occurrence`, medications → `drug_exposure`).

**Empty fields.** A field is left empty when no candidate concept met the selection criteria. If a suitable
concept exists, it is entered manually (from [Athena](https://athena.ohdsi.org)) and the row is marked
`corrected`. If no suitable concept exists, the field remains empty and the row may be marked `accept`.

**Corrections.** A correction replaces all three fields of the element (name, code in `vocabulary:code` form,
and OMOP ID), so that they refer to the same concept. For elements with multiple values, the `|` separators
and the order are preserved.

Mapping runs do not modify the knowledge base. Reviewed rows (`accept`, `corrected`) can subsequently be added
to it to improve future mappings.

## Logging and optional settings

Each run writes to `resources/logs/`:

| File | Content |
|---|---|
| `log_<time>.txt` | full log |
| `log_<time>_rows.jsonl` | each completed row, written immediately, so that an interrupted run retains its results |
| `metrics_<time>.json` | counts and timings |

Optional settings in `.env`:

| Variable | Default | Description |
|---|---|---|
| `CDE_PARALLEL_ROWS` | `4` | number of rows mapped concurrently; reduce on a shared server |
| `CDE_ROW_TIMEOUT` | `600` | maximum seconds per row; rows exceeding it are left empty |
| `CDE_REVIEW_LLM` | *(empty)* | second model (e.g. `litellm/gemma4-g1`) that adds a check of each row for the reviewer |

## Method overview

For each variable:

1. **Decomposition.** The LLM decomposes the variable description into main concept, context, categorical
   values, unit and visit, guided by curated examples (`data/input/decomposition_examples.json`) and previously
   reviewed mappings (`data/input/mapping_templates.json`).
2. **Cache lookup.** Previously reviewed concepts are retrieved from the local cache (`variables.db`).
3. **Retrieval.** Candidate concepts are retrieved from the Qdrant collection `concept_mapping_2` using SapBERT
   and BioLORD multi-vector embeddings and a lexical vector, combined by reciprocal rank fusion. Units are
   matched against UCUM codes first.
4. **Selection.** The LLM grades each candidate against the variable and its metadata (same, broader, narrower,
   different, unrelated). No concept is assigned when no candidate is suitable. Categorical values of
   questionnaire items are taken from the item's answer list in the vocabulary graph when they match.

## Building the vocabulary resources

Building the resources requires an OMOP vocabulary download from [Athena](https://athena.ohdsi.org) (free
account; some vocabularies, e.g. CPT4, require a UMLS licence). A GPU is recommended for the collection.

```bash
# vocabulary graph -> resources/vocab/omop_graph.npz
.venv/bin/python -m rag.vocab_graph --athena <athena_download_dir> [--icare <project_vocabulary.csv>]

# Qdrant collection (~600,000 concepts) and its lexical index resources/vocab/<collection>_lexical.npz
.venv/bin/python -m rag.concept_collection --collection concept_mapping_2
# smoke test: --collection concept_mapping_2_test --limit 2000
```

Vocabulary files, the graph, the lexical index and the collection are derived from licensed vocabularies and
must not be redistributed; `resources/vocab/` is excluded from version control.

## Testing

```bash
.venv/bin/python tests/verify_bugfixes.py
.venv/bin/python tests/test_consensus.py
```

## Contributing

Contributions are welcome via pull requests. Licensed vocabulary data, credentials and study data must not be
included in commits.

## Citation

If you use CDE-Mapper, please cite:

> K. Gilani, M. Verket, C. Peters, M. Dumontier, H.-P. Brunner-La Rocca, V. Urovi. CDE-Mapper: Using
> retrieval-augmented language models for linking clinical data elements to controlled vocabularies.
> *Computers in Biology and Medicine* 196 (2025) 110745. https://doi.org/10.1016/j.compbiomed.2025.110745

BibTeX and reproduction details are given in [PAPER.md](PAPER.md).

## License

This project is licensed under the MIT License.
