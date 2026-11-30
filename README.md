# CDE-Mapper: linking clinical data elements to OMOP standard vocabularies

![image](https://github.com/user-attachments/assets/54577286-9d04-45a3-852e-66684bd1a2fc)

CDE-Mapper maps each row of a clinical study data dictionary (variable label, categories, unit, visit) to
standard concepts of the OMOP vocabularies (SNOMED, LOINC, RxNorm, ATC, UCUM, ...). It is designed to work
with **small, locally hosted LLMs**: the LLM only reads and normalises the label and judges retrieved
candidates; vocabulary knowledge comes from retrieval and the vocabulary itself.

## How it works

For every dictionary row:

1. **Decomposition (LLM).** The row is turned into JSON: domain, main concept (`base_entity`), context
   (`additional_entities`, e.g. "history of", "left", "fasting"), categories, unit and visit. The prompt shows
   the most similar curated examples (`data/input/decomposition_examples.json`) and, when very close, earlier
   reviewed mappings (`data/input/mapping_templates.json`).
2. **Cache.** Concepts already mapped and reviewed are taken from the local cache database.
3. **Retrieval.** Candidates are searched in the Qdrant collection `concept_mapping_2` (SapBERT + BioLORD
   multivectors and a lexical vector, fused on the server) with the main concept, the original label and the
   main concept joined to its context (finds pre-coordinated concepts such as "lying systolic blood pressure").
   Units are matched by UCUM code first.
4. **Selection (LLM).** Candidates are graded against the variable and its metadata (label, unit, categories,
   visit): same concept, broader, narrower, different, unrelated. No candidate is forced when none fits.
5. **Categories, context, unit, visit** are mapped the same way; categories of a mapped questionnaire item are
   taken from its answer list in the vocabulary graph when they match.

## Installation

Python 3.11 or 3.12.

```bash
git clone https://github.com/komi786/cde_mapper.git
cd cde_mapper
python -m venv .venv
.venv/bin/pip install -e .          # or: poetry install
```

## Resources: what you get automatically, what you build, what needs permission

| Resource | Where | How to get it |
|---|---|---|
| Embedding models (SapBERT, BioLORD-2023) | `resources/models/` | **Automatic**: downloaded from Hugging Face on first use. |
| Few-shot examples and earlier mappings | `data/input/decomposition_examples.json`, `data/input/mapping_templates.json` | In the repository. |
| Cache database | `variables.db` | **Automatic**: created and seeded from `mapping_templates.json` on the first run. |
| Example indexes | `example_selector/` | **Automatic**: built on the first run, rebuilt when the examples change. |
| LLM | LiteLLM proxy (any OpenAI-compatible endpoint) | **Ask for access** to the lab LiteLLM server (base URL + key), or point it at your own server. |
| Concept collection `concept_mapping_2` | Qdrant server (≥ 1.10; we use 1.20) | **Ask for access** to the lab server (`QDRANT_API_KEY`), or **build your own** (below). |
| Lexical table of the collection | `resources/vocab/concept_mapping_2_lexical.npz` | Needed at query time. Written by the collection build; if you use the lab server, **ask** for this file. |
| Vocabulary graph | `resources/vocab/omop_graph.npz` | **Build** (below) from an Athena download. Used for answer lists and the collection build. |
| OMOP vocabularies | Athena download | **Download yourself** at [athena.ohdsi.org](https://athena.ohdsi.org) (free account; some vocabularies, e.g. CPT4, need a UMLS licence). |
| iCARE4CVD vocabulary | local CSV | Project vocabulary derived from licensed vocabularies: **ask** the iCARE4CVD team. Optional. |

Vocabulary files, the graph, the lexical table and the collection are derived from licensed vocabularies:
**never commit them** (`resources/vocab/` is excluded from git). Never commit `.env` or study data.

### Building the vocabulary graph and the collection yourself

```bash
# 1. vocabulary graph from an Athena download (CONCEPT.csv, CONCEPT_SYNONYM.csv, CONCEPT_RELATIONSHIP.csv ...)
.venv/bin/python -m rag.vocab_graph --athena path/to/athena_download [--icare path/to/cvd_vocab.csv]

# 2. Qdrant collection (embeds ~600k concepts; a GPU is strongly recommended)
.venv/bin/python -m rag.concept_collection --collection concept_mapping_2
#    test first on a few concepts:  --collection concept_mapping_2_test --limit 2000
```

The Qdrant server address is set in `rag/param.py` (`VECTOR_PATH`, `QDRANT_PORT`).

## Configuration (`.env` in the repository root)

```bash
# required
LITELLM_BASE_URL=https://<your-litellm-host>/v1
LITELLM_API_KEY=<your key>
QDRANT_API_KEY=<your key>

# optional
LITELLM_THINKING=off                 # thinking models such as qwen3.8-g2 are ~4x faster with thinking off
LITELLM_REASONING_EFFORT=            # sent only when set (e.g. low / medium / xhigh)
CDE_PARALLEL_ROWS=4                  # rows mapped at the same time (1 = one after another)
CDE_ROW_TIMEOUT=600                  # seconds per row; a row that takes longer is left empty and the run goes on
CDE_CONCEPT_COLLECTION=concept_mapping_2
CDE_VOCAB_GRAPH=resources/vocab/omop_graph.npz
CDE_ANSWER_LISTS=1                   # take categories from the vocabulary's answer lists when they match
```

With 4 parallel rows the lab LiteLLM server gave about 2x, with 8 about 4x the throughput of one at a time;
lower it on a busy shared server.

## Input

A CSV/TSV with one row per variable:

| Column | Required | Example |
|---|---|---|
| `VARIABLENAME` | yes | `bl_crea` |
| `VARIABLELABEL` | yes | `creatinine in serum` |
| `VARTYPE` | no | `numeric`, `categorical`, `date`, `text` |
| `UNITS` | no | `mg/dl` |
| `CATEGORICAL` | no | `0=no|1=yes` (code=label, separated by `|`) |
| `VISITS` | no | `phase 1 (baseline visits)|phase 2 (follow-up visits)` |
| `FORMULA` | no | |

## Running the pipeline

```bash
.venv/bin/python run.py --flag inference --custom_data --is_omop_data \
  --llm_id litellm/qwen3.8-g2 \
  --input_file path/to/dictionary.csv \
  --output_file path/to/dictionary_mapped.csv
```

- `--limit 20` maps only the first 20 rows (quick check).
- `--llm_id litellm/<model>` selects any model behind the LiteLLM proxy (e.g. `litellm/gemma4-g1`).
- Without `--output_file` the result is written next to the input as `<input>_mapped.csv`.

**Output**: the input columns plus, per part, concept name, code (`vocabulary:code`) and OMOP id:
`Variable Concept …`, `Additional Context Concept …`, `Categorical Values Concept …` (one per category,
`|`-separated), `Unit Concept …`, `Visit Concept …` (several visits `|`-separated), `Domain`, and the LLM's own
check (`Prediction`, `Reasoning`), which is shown for review only and never written to the cache.

**Logs**: `resources/logs/log_<time>.txt` (full log), `log_<time>_rows.jsonl` (each finished row, written at
once, so a stopped run keeps its rows) and `metrics_<time>.json` (counts and timings).

A normal run adds reviewed-candidate examples to `mapping_templates.json` (separate `*_new` list, not used for
prompting until reviewed) and reads the cache in `variables.db`.

## Tests

```bash
.venv/bin/python tests/verify_bugfixes.py
.venv/bin/python tests/test_consensus.py
```

## Citation

If you use CDE-Mapper, please cite:

> K. Gilani, M. Verket, C. Peters, M. Dumontier, H.-P. Brunner-La Rocca, V. Urovi.
> CDE-Mapper: Using retrieval-augmented language models for linking clinical data elements to controlled
> vocabularies. *Computers in Biology and Medicine* 196 (2025) 110745.
> https://doi.org/10.1016/j.compbiomed.2025.110745

```bibtex
@article{gilani2025cdemapper,
  title   = {CDE-Mapper: Using retrieval-augmented language models for linking clinical data elements to controlled vocabularies},
  author  = {Gilani, Komal and Verket, Marlo and Peters, Christof and Dumontier, Michel and Brunner-La Rocca, Hans-Peter and Urovi, Visara},
  journal = {Computers in Biology and Medicine},
  volume  = {196},
  pages   = {110745},
  year    = {2025},
  doi     = {10.1016/j.compbiomed.2025.110745}
}
```

## Reproducing the published results

The pipeline in this repository has been developed further since the paper. The results reported in the
article were produced with the code snapshot of October 2024:

- **Code and results archive:** Zenodo, https://doi.org/10.5281/zenodo.XXXXXXX (code snapshot, few-shot
  examples, evaluation script, package versions, the HF Studies benchmark created for the article, and the model
  outputs and scores for NCBI-DC, BC5CDR-D and HF Studies).
- **Vocabularies:** OMOP vocabularies are not redistributed; download them from
  [Athena](https://athena.ohdsi.org).

Scores are computed with the archived evaluation script (accuracy@k over the stored top-10 candidates per
query).

<details>
<summary>Notes on re-scored values</summary>

Re-scoring the archived outputs gives the values below where they differ from the article (Acc@1, Acc@3).
Conclusions are unchanged: reranking improves Acc@1 for every model and dataset.

| Table | Model | Dataset | Article | Re-scored |
|---|---|---|---|---|
| 3 | CDE-Mapper (Llama3.1) | BC5CDR-D | 88.2 | 88.1 |
| 7 | Llama3.1, step 1 | HF Studies | 85.4, 89.0 | 85.4, 91.7 |
| 7 | Llama3.1, step 1 | NCBI-DC | 94.2, 96.4 | 94.2, 96.9 |
| 7 | GPT4o-mini, step 1 | NCBI-DC | 92.8, 96.4 | 92.8, 96.9 |
| 7 | GPT4o-mini, step 2 | NCBI-DC | 93.3, 96.9 | 93.3, 96.4 |
| 7 | GPT4o-mini, step 1 | MIID | 70.8, 75.4 | 65.5, 75.4 |
| 7 | GPT4o-mini, step 2 | BC5CDR-D | 88.6, 90.3 | 88.6, 92.6 |
| 7 | GPT4, step 1 | HF Studies | 81.4, 90.2 | 81.7, 90.2 |
| 7 | GPT4, step 2 | HF Studies | 83.2, 91.7 | 83.2, 90.2 |
| 7 | GPT4, step 2 | BC5CDR-D | 88.3, 92.6 | 88.3, 91.9 |

Section 5.2.4: on HF Studies, Llama3.1 improved from 85.4% to 86.4% and GPT4o-mini from 84.5% to 85.2%.

</details>

## Contributing

Fork the repository, create a branch (`git checkout -b feature/your-feature`), commit and open a pull request.
Please keep licensed vocabulary data, keys and study data out of commits.

![License](https://img.shields.io/badge/license-MIT-blue.svg)
