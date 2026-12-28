from typing import List
from langchain_community.document_loaders.base import BaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import pandas as pd
from rag.py_model import QueryDecomposedModel
from pydantic import ValidationError

# import numpy as np
from tqdm import tqdm
from langchain_community.document_loaders.csv_loader import CSVLoader
from rag.utils import (
    save_docs_to_jsonl,
    load_docs_from_jsonl,
    global_logger as logger,
    remove_repeated_phrases,
    extract_visit_number,
)
import datetime
from rag.param import DATA_DIR, OUTPUT_DATA_PATH
from rag.graph_omop import Omop
import csv
import os
import json
import re
import argparse
# import random


# Header spellings seen in the project's data dictionaries -> the column names the loader uses.
# Headers are lower-cased and whitespace-collapsed before the lookup ("Variable  Label" -> "variable label").
COLUMN_ALIASES = {
    "variablename": "variablename", "variable name": "variablename", "variable_name": "variablename",
    "varname": "variablename",
    "variablelabel": "variablelabel", "variable label": "variablelabel", "variable_label": "variablelabel",
    "varlabel": "variablelabel",
    "categorical": "categorical", "categories": "categorical", "categorical values": "categorical",
    "units": "units", "unit": "units",
    "visits": "visits", "visit": "visits",
    "formula": "formula", "definition": "definition", "description": "definition", "vartype": "vartype",
}

EXCEL_EXTENSIONS = (".xlsx", ".xlsm", ".xls")
# Another separator followed by "code=" inside one category means the categories were not split with "|".
WRONG_CATEGORY_SEPARATOR = re.compile(r"[;,\n\r]\s*-?[\w.]+\s*=(?!=)")


def normalize_columns(columns) -> list:
    """Lower-case, collapse whitespace and apply COLUMN_ALIASES; a repeated name keeps only its first column."""
    normalized, seen = [], set()
    for col in columns:
        key = " ".join(str(col).lower().split())
        key = COLUMN_ALIASES.get(key, key)
        if key in seen:
            print(f"Warning: column '{col}' duplicates '{key}' and is ignored.")
            key = f"{key} (duplicate {len(normalized)})"
        seen.add(key)
        normalized.append(key)
    return normalized


def read_dictionary_file(source_path: str) -> pd.DataFrame:
    """read a data dictionary (xlsx, xls, csv, tsv)"""
    if source_path.lower().endswith(EXCEL_EXTENSIONS):
        return pd.read_excel(source_path, header=0)
    last_error = None
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            with open(source_path, encoding=encoding) as f:
                sample = f.read(64 * 1024)
        except UnicodeDecodeError as e:
            last_error = e
            continue
        if not sample.strip():
            raise pd.errors.EmptyDataError("empty file")
        try:
            sep = csv.Sniffer().sniff(sample.splitlines()[0], delimiters=",;\t").delimiter
        except csv.Error:
            sep = ","
        return pd.read_csv(source_path, sep=sep, encoding=encoding, low_memory=False, header=0, index_col=None)
    raise last_error


def parse_categorical(raw):
    """parse 'code=label|code=label', returns (pairs, problem)"""
    if raw is None or (not isinstance(raw, str) and pd.isna(raw)):
        return None, None
    text = str(raw).strip()
    if not text:
        return None, None
    pairs, seen = [], set()
    for part in text.split("|"):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            return None, f"category '{part}' has no code (expected code=label, e.g. 1=yes)"
        code, label = (p.strip() for p in part.split("=", 1))
        if not code or not label:
            return None, f"category '{part}' has an empty code or label"
        if WRONG_CATEGORY_SEPARATOR.search(label):
            return None, f"category '{part}' looks like several categories; separate them with '|'"
        if code.lower() in seen:
            return None, f"duplicate code '{code}'"
        seen.add(code.lower())
        pairs.append((code, label))
    return (pairs or None), None


def report_category_problems(problems: list, source_path: str) -> None:
    if not problems:
        return
    base, _ = os.path.splitext(source_path)
    report_path = f"{base}_category_issues.csv"
    pd.DataFrame(problems).to_csv(report_path, index=False)
    print(f"\n{len(problems)} variable(s) have invalid categorical values; they are mapped without categories.")
    for p in problems[:10]:
        print(f"  line {p['line']} {p['variablename']}: {p['problem']}")
    if len(problems) > 10:
        print(f"  ... and {len(problems) - 10} more")
    print(f"Full list: {report_path}\n")
    logger.warning(f"{len(problems)} invalid categorical values, see {report_path}")


def clean_text(text):
    # Remove leading and trailing spaces
    text = text.strip()
    # Replace multiple spaces with a single space
    text = re.sub(r"\s+", " ", text)
    return text



DATA_TYPES = {"date": ("datetime", "date", "time", "timestamp"),
              "text": ("str", "string", "text", "char", "varchar"),
              "numeric": ("int", "integer", "float", "double", "num", "numeric", "decimal", "real", "number"),
              "categorical": ("cat", "categorical", "bool", "boolean", "binary", "factor")}


def normalize_data_type(vartype, has_categories=False, unit=None):
    """VARTYPE as numeric, categorical, date or text"""
    t = str(vartype or "").strip().lower()
    if not t or t == "nan":
        return "categorical" if has_categories else None
    kind = next((k for k, names in DATA_TYPES.items() if t in names), None)
    if has_categories and kind in ("numeric", None):
        return "categorical"
    return kind


# "at baseline", "at visit month 18", "at month12", also twice in a row ("at baseline at 1 month follow-up");
# kept after a word that needs it ("death after at visit month 1")
_VISIT_TIME = r"(?:\s*(?:visit|month|time)(?![a-z]))?(?:\s*\d+\b)?(?:\s*(?:months?|years?)\b)?(?:\s*(?:follow[- ]?up|visit)\b)?"
VISIT_IN_LABEL = re.compile(
    r"(?<!\bafter )(?<!\bbefore )(?<!\bbetween )(?<!\band )(?<!\bto )(?<!\bsince )(?<!\buntil )"
    r"\bat\s+(?:visit|baseline|month)(?![a-z])" + _VISIT_TIME
    + r"(?:\s*\(?\bat\s+(?:(?:visit|baseline|month)(?![a-z])|(?=\d+\s*months?\b))" + _VISIT_TIME + r"\)?)*",
    re.I)


def without_visit(label):
    """label without its visit and a yes/no mark behind it; unchanged when nothing else is left"""
    label = " ".join(label.split())
    short = " ".join(VISIT_IN_LABEL.sub(" ", label).split())
    if short != label:
        short = re.sub(r"\s*\(?\by/n\)?$", "", short, flags=re.I)
    return short.strip(" ,;:-") or label if short != label else label


def custom_data_loader(source_path):
    """load a data dictionary, returns (queries, is_mapped)"""
    try:
        # Read the CSV file
        data = read_dictionary_file(source_path)
        data.columns = normalize_columns(data.columns)
    except FileNotFoundError:
        print(f"Error: The file at {source_path} was not found.")
        return [], False
    except pd.errors.EmptyDataError:
        print("Error: The provided CSV file is empty.")
        return [], False
    except Exception as e:
        print(f"An unexpected error occurred while reading the {source_path}: {e}")
        return [], False

    # Define the required columns to check
    required_columns = {
        "variable concept name",
        "variable omop id",
        "variable concept code",
    }

    # Normalize column names to handle case sensitivity and leading/trailing spaces
    normalized_columns = set(col.strip().lower() for col in data.columns)

    # Normalize required column names for comparison
    normalized_required = set(col.lower() for col in required_columns)

    # Check if all required columns are present
    if normalized_required.issubset(normalized_columns):
        is_mapped = True
        print("File is already mapped. Skipping further processing.")
        return data.to_dict(orient="records"), is_mapped

    is_mapped = False
    if "variablelabel" not in data.columns and "variablename" not in data.columns:
        print(
            f"Error: no variable name or label column found in {source_path}. "
            f"Columns: {list(data.columns)}. Expected e.g. 'VARIABLENAME' and 'VARIABLELABEL'."
        )
        return [], False
    print("File is not mapped. Proceeding with data processing.")

    docs = []
    category_problems = []
    skipped = []

    # Iterate through the rows with a progress bar
    for index, row in tqdm(
        data.iterrows(), total=data.shape[0], desc="Retrieving input data"
    ):
        try:
            # Extract and process the 'VARIABLE LABEL' field
            # print(f"Row: {row}")
            written_label = (  # as in the dictionary; only the text for the LLM keeps the case
                str(row.get("variablelabel", "")).strip() if pd.notna(row.get("variablelabel")) else None
            )
            name = (
                str(row.get("variablename", "")).lower().strip()
                if pd.notna(row.get("variablename"))
                else None
            )
            if not written_label:  # no label: use the definition, otherwise skip the row
                definition = row.get("definition")
                written_label = str(definition).strip() if pd.notna(definition) else None
            if not written_label:
                skipped.append(name or f"row {index + 2}")
                continue
            # defintion_raw = row.get("definition", None)
            # definition = (
            #     str(defintion_raw).lower().strip() if pd.notna(defintion_raw) else None
            # )
            # if definition:
            #     label = f"{label}, definition is '{definition}'"

            # Handle 'CATEGORICAL' field
            categorical_raw = row.get("categorical", None)
            category_pairs, problem = parse_categorical(categorical_raw)
            if problem:
                category_problems.append(
                    {"line": index + 2, "variablename": name, "categorical": str(categorical_raw), "problem": problem}
                )
            categories = (
                [f"{code}={cat_label}" for code, cat_label in category_pairs] if category_pairs else None
            )
            # visits = None
            # Handle 'UNITS' field
            unit_raw = row.get("units", None)
            # the unit keeps its case: UCUM codes are case-sensitive (mU = milliunit, MU = megaunit)
            unit = str(unit_raw).strip() if pd.notna(unit_raw) else None

            # empty cells are NaN (a float): treat them as "no visit" instead of letting
            # ", visit: nan" into the query and failing validation (row was silently dropped)
            visits_raw = row.get("visits", None)
            visits = (
                str(visits_raw).strip()
                if pd.notna(visits_raw) and str(visits_raw).strip()
                else None
            )
            # visits = str(visits_raw).lower().strip() if pd.notna(visits_raw) else None
            # if visits and (
            #     "visit" not in label
            #     and "baseline time" not in label
            #     and "months" not in label
            #     and "month" not in label
            #     and "follow-up visit" not in label
            # ):
            #     if "baseline" in visits:
            #         visits = remove_repeated_phrases(visits.strip().lower())
            #         visits = (
            #             visits.replace("month 0/ baseline", "baseline time")
            #             .replace("month 0 / baseline", "baseline time")
            #             .replace("month 0/baseline", "baseline time")
            #             .replace("visit/month 0", "baseline time")
            #             .replace("baseline visit / month 0", "baseline time")
            #             .replace("first visit", "baseline time")
            #             .replace("baseline visit", "baseline time")
            #             .replace("baseline/month 0", "baseline time")
            #             .replace("visit 0", "baseline time")
            #             .replace("month 0", "baseline time")
            #         )
            #     else:
            #         visitnum = extract_visit_number(visits)
            #         if visitnum and visitnum > 0 and "follow-up" not in visits:
            #             visits = f"follow-up {visits}"
            
                    
            #    visits = f"at {visits}"
            # else:
            #     visits = None
            #     if (
            #         "date of baseline visit" not in label
            #         and "date of first visit" not in label
            #         and "baseline time" not in label
            #     ):
            #         label = (
            #             label.replace("month 0/ baseline", "baseline time")
            #             .replace("at baseline", "at baseline time")
            #             .replace("month 0 / baseline", "baseline time")
            #             .replace("month 0/baseline", "baseline time")
            #             .replace("visit/month 0", "baseline time")
            #             .replace("baseline visit / month 0", "baseline time")
            #             .replace("first visit", "baseline time")
            #             .replace("baseline visit", "baseline time")
            #             .replace("baseline/month 0", "baseline time")
            #             .replace("visit 0", "baseline time")
            #             .replace("month 0", "baseline time")
            #         )
            #         if "follow-up" not in label and "follow up" not in label:
            #             visitnum = extract_visit_number(label)
            #             if visitnum and visitnum > 0:
            #                 label = f"{label} follow-up"
            # Handle 'Formula' field
            formula_raw = row.get("formula", None)
            formula = (
                str(formula_raw).strip() if pd.notna(formula_raw) else None
            )
            # visits = f"at {visits}" if visits else None

            # Construct the 'full_query' string
            # the visit has its own column: drop it from the label, keep the text around it
            written_label = without_visit(written_label)
            label = written_label.lower()
            

            # Construct the 'full_query' string
            data_type = normalize_data_type(row.get("vartype", None), bool(categories), unit)
            full_query = f"{name}: {remove_repeated_phrases(written_label)}"
            if data_type:
                full_query += f", data type: {data_type}"
            if formula:
                full_query += f", formula: {formula}"
            if categories:
                full_query += f", categorical values: {'|'.join(categories)}"
            if unit:
                full_query += f", unit: {unit}"
            if visits:
                full_query += f", visit: {visits}"
            base_entity = (
                f"{label} calculated with formula:{formula.lower()}" if formula else f"{label}"
            )
            # base_entity = f"{base_entity} {visits}" if visits else base_entity
            # Create a dictionary for the QueryDecomposedModel
            query_dict = {
                "name": name,
                "full_query": full_query.strip(),  # written as in the dictionary
                "base_entity": base_entity.strip().lower(),
                "categories": [cat_label.strip().lower() for _, cat_label in category_pairs] if category_pairs else [],
                "unit": unit,
                "formula": formula.lower() if formula else None,
                "domain": "all",
                "visit": visits,
                "rel": None,
                "original_label": label,
                "data_type": data_type,
            }
            # print(f"Query Dict: {query_dict}")
            # Instantiate the QueryDecomposedModel
            query_model = QueryDecomposedModel(**query_dict)

            # Append the result as a tuple (index, query_model)
            docs.append((index, query_model))

        except ValidationError as ve:
            # Handle validation errors from Pydantic
            print(f"Validation error in row {index}: {ve}")
        except Exception as ex:
            # Handle any other unexpected errors
            print(f"Unexpected error in row {index}: {ex}")

    if skipped:
        print(f"{len(skipped)} row(s) skipped: no label or definition: {', '.join(skipped[:20])}"
              + (" ..." if len(skipped) > 20 else ""))
    report_category_problems(category_problems, source_path)
    return docs, is_mapped


STOP_WORDS = [
    "stop",
    "start",
    "combinations",
    "combination",
    "various combinations",
    "various",
    "left",
    "right",
    "blood",
    "finding",
    "finding status",
    "status",
    "extra",
    "point in time",
    "oral",
    "product",
    "oral product",
    "several",
    "types",
    "several types",
    "random",
    "nominal",
    "p time",
    "quant",
    "qual",
    "quantitative",
    "qualitative",
    "ql",
    "qn",
    "quant",
    "anti",
    "antibodies",
    "wb",
    "whole blood",
    "serum",
    "plasma",
    "diseases",
    "disorders",
    "disorder",
    "disease",
    "lab test",
    "measurements",
    "lab tests",
    "meas value",
    "measurement",
    "procedure",
    "procedures",
    "panel",
    "ordinal",
    "after",
    "before",
    "survey",
    "level",
    "levels",
    "others",
    "other",
    "p dose",
    "dose",
    "dosage",
    "frequency",
]


class GraphLoader(BaseLoader):
    def __init__(self, graph_path=None, data_dir="data"):
        self.graph_path = (
            graph_path if graph_path else f"{data_dir}/output/omop_bi_graph.pkl"
        )
        self.omop = Omop(data_dir)
        self.omop.graph_path = self.graph_path
        self.graph = None

    def load_graph(self) -> List[Document]:
        self.omop.load_concepts()
        docs: List[Document] = []
        max_len = 0
        max_len_doc = None
        index = 0
        for node_id, data in tqdm(self.omop.graph.nodes(data=True)):
            # ontology_ = str(data.get('ontology')).lower()
            doc, doc_len = self._create_document(node_id, data, index)
            docs.append(doc)
            if doc_len > max_len:
                max_len = doc_len
                max_len_doc = doc
            index += 1
        print(f"Max Length of Document is {max_len_doc} with length {max_len}")
        return docs, max_len

    def _create_document(self, node_id, node, index) -> Document:
        label = node.get("desc")
        synonyms = list(node.get("synonyms", []))
        concept_class = str(node.get("concept_class")).strip().lower()
        domain = str(node.get("domain")).strip().lower()
        if 0 < len(synonyms) < 10:
            #  if 'drug' in domain or 'measurement' in domain:
            #   print(f"domain = {domain} for concept = {label}")
            align_synonyms = list(node.get("aligned_synonyms", []))
            if len(align_synonyms) > 0:
                synonyms.extend(align_synonyms)
            if len(synonyms) < 10:
                # hier_synonyms = list(node.get('hier_syn', []))
                # if len(hier_synonyms) > 0:
                #         synonyms.extend(hier_synonyms)
                maps_to_syn = list(node.get("maps_to_syn", []))
                if len(maps_to_syn) != 0:
                    synonyms.extend(maps_to_syn)
        synonyms = list(set(synonyms))
        if len(synonyms) > 1:
            synonyms_str = ";;".join(
                [f"{syn}" for syn in synonyms[:10] if syn != label and syn != ""]
            )
        elif len(synonyms) == 1:
            synonyms_str = synonyms[0]
        else:
            synonyms_str = ""
        ontology_ = str(node.get("ontology", "")).lower()
        has_answers = node.get("has_answers", [])
        answer_of = node.get("answer_of", None)
        #  if ontology_ in node_type or 'drug' in node_type:
        #     node_type = node_type.split(':')[1]
        #  page_content = f"<ENT>{label}||{domain}</ENT><SYN>{synonyms_str}</SYN>"
        description = f"concept name:{label}, synonyms:{synonyms_str}, domain:{domain}, concept Class:{concept_class}, vocabulary:{ontology_}"
        #  page_content  = f"{page_content}<DESC>{description}</DESC>"
        hier_terms = (
            ";;".join(node.get("hier_syn")) if len(node.get("hier_syn")) > 0 else ""
        )
        #  ctype_  = node.get('type')
        if domain is None:
            print(f"Domain Type is None for {node_id}")
        is_standard = node.get("type_standard", "")
        metadata_ = {
            "label": label,
            "domain": domain,
            "concept_class": concept_class,
            "vocab": ontology_,
            "parent_term": hier_terms,
            "scode": str(node.get("code")),
            "sid": str(node_id),
            "synonyms": synonyms_str,
            "answer_of": answer_of,
            "has_answers": ";;".join(has_answers),
            "is_standard": is_standard,
        }
        return Document(id=index, page_content=description, metadata=metadata_), len(
            description
        )


class ConceptLoader(BaseLoader):
    def __init__(self, concept_file, only_Syn=True):
        self.concepts = pd.read_csv(concept_file, low_memory=False, dtype=str)
        self.only_syn = only_Syn
        print(self.concepts.columns)

    def load(self) -> List[Document]:
        """Load and return documents from omop concept knowledge base"""
        docs: List[Document] = []
        for index, row in tqdm(
            self.concepts.iterrows(),
            total=self.concepts.shape[0],
            desc="Retrieving documents",
        ):
            docs.append(self._create_document(index, row, self.only_syn))
        return docs

    def load_text(self) -> List[str]:
        docs: List[str] = []
        for _, row in tqdm(
            self.concepts.iterrows(),
            total=self.concepts.shape[0],
            desc="Retrieving text",
        ):
            label = str(row["concept_name"]).strip()
            if not pd.isna(row["concept_synonym_name"]):
                label += f",synonyms:{row['concept_synonym_name']}"
            label = f"""{label},domain: {str(row['domain_id'])}, vocabulary class: {str(row['concept_class_id'])}, ontology: {str(row['vocabulary_id'])}
            """
            docs.append(label)
        return docs

    def _create_document(self, index, result_row, only_Syn) -> Document:
        """Create a Document object from a query result row."""
        label = str(result_row["concept_name"])
        synonyms = set(
            result_row["concept_synonym_name"].split(";;")
            if not pd.isna(result_row["concept_synonym_name"])
            else [label]
        )
        synonyms.add(label)

        synonyms_str = ";;".join(synonyms)  # Convert set to string
        label = synonyms_str
        return Document(
            page_content=label,
            metadata={
                "label": label,
                "synonyms": synonyms_str,
                "cid": str(result_row["concept_id"]),
                "domain": str(result_row["domain_id"]),
                "semantic_type": str(result_row["concept_class_id"]),
                "ontology": str(result_row["vocabulary_id"]),
                "code": str(result_row["concept_code"]),
                "source": f"doc:{index}",
            },
        )


def load_concepts(file_path, data_dir="data"):
    start_time = datetime.datetime.now()
    loader = GraphLoader(file_path, data_dir)
    concepts, max_len = loader.load_graph()
    end_time = datetime.datetime.now()
    print(f"Duration: {end_time - start_time}")
    return concepts, max_len


def load_discharge_summaries(discharge_summaries_file, output_dir):
    start_time = datetime.datetime.now()
    loader = CSVLoader(file_path=discharge_summaries_file)
    discharge_docs = loader.load()
    file_name = os.path.basename(discharge_summaries_file).split(".")[0]
    save_docs_to_jsonl(discharge_docs, f"{output_dir}/{file_name}")
    end_time = datetime.datetime.now()
    print(f"Duration: {end_time - start_time}")


def split_text(documents, chunk_size, over_lap_size):
    parent_splitters = []
    for size, over_lap in tqdm(
        zip(chunk_size, over_lap_size), total=len(over_lap_size)
    ):
        parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=size, chunk_overlap=over_lap, separators=".", keep_separator=True
        )
        chunks = parent_splitter.split_documents(documents)
        parent_splitters.append(chunks)
    return parent_splitters


"""
Change the output_dir to OUPUT_DATA_PATH for all concepts or SNOMED_DATA_PATH for specific vocab such as SNOMED
"""


def load_docs(
    data_dir=DATA_DIR,
    document_file_name=None,
    output_dir=OUTPUT_DATA_PATH,
    mode="inference",
):
    docs = None
    logger.info(f"Mode: {mode}")
    if mode in ["recreate", "inference"]:
        if os.path.exists(output_dir):
            docs = load_docs_from_jsonl(output_dir)
            logger.info("Knowledge Base Loaded")
        elif os.path.exists(data_dir):
            concepts, max_len = load_concepts(document_file_name, data_dir)
            chunk_size = max_len
            overlap = 0
            if max_len > 1300:
                chunk_size = 1300
                overlap = 100
            docs = split_text(concepts, [chunk_size], [overlap])[0]
            save_docs_to_jsonl(docs, output_dir)
            logger.info("Documents processed into chunks")
    elif mode == "update":
        main_base = os.path.join(data_dir, "output/concepts.jsonl")
        documents = None
        if document_file_name:
            document_path = os.path.join(data_dir, f"output/{document_file_name}")
            if not os.path.exists(document_path):
                concepts, max_len = load_concepts(document_file_name, data_dir=data_dir)
                chunk_size = max_len
                overlap = 0
                if max_len > 1300:
                    chunk_size = 1300
                    overlap = 100
                docs = split_text(concepts, [chunk_size], [overlap])[0]
            else:
                print(f"Document File Name: {document_file_name}")
                docs = load_docs_from_jsonl(document_path)

        if os.path.exists(main_base):
            print(f"Main Base Exists={main_base}")
            docs = load_docs_from_jsonl(main_base)
            logger.info("Knowledge Base Loaded")
            if docs and documents:
                docs.extend(documents)
                save_docs_to_jsonl(docs, output_dir)
        else:
            print("Only updated documents loaded")
            docs = documents
        logger.info("Documents processed into chunks")

    return docs


# first-row values that mark a header line in two-column public dataset CSVs
CSV_HEADER_NAMES = {"name", "id", "cui", "code", "variablename", "variable name"}


def load_data(input_file, load_custom=False):
    try:
        queries = []
        is_mapped = False
        if load_custom:
            print("load custom data from input file =", input_file)
            queries, is_mapped = custom_data_loader(input_file)
        else:
            if input_file.endswith(".csv"):
                # public datasets with two columns: name (id), label (mention)
                with open(input_file, mode="r", encoding="utf-8") as file:
                    reader = csv.reader(file)
                    for row_index, row in enumerate(reader):
                        # print(f"Row: {row}")
                        if len(row) < 2:  # Ensure the row has at least name and label
                            print(f"Skipping malformed row: {row}")
                            continue
                        key = row[0].strip()
                        mention = row[1].strip().lower()
                        if row_index == 0 and key.lower() in CSV_HEADER_NAMES:
                            continue
                        if not mention:
                            continue
                        queries.append(
                            (
                                key,
                                QueryDecomposedModel(
                                    name=key,
                                    full_query=mention,
                                    base_entity=mention,
                                    categories=[],
                                    unit=None,
                                    formula=None,
                                    domain="all",
                                    rel=None,
                                    original_label=mention,
                                ),
                            )
                        )
            elif input_file.endswith(".json"):
                with open(input_file, "r", encoding="utf-8") as file:
                    data = json.load(file)
                    queries = [
                        (
                            item["cui"],
                            QueryDecomposedModel(
                                full_query=item["query"],
                                base_entity=item["query"],
                                categories=[],
                                unit=None,
                                formula=None,
                                domain="all",
                                rel=None,
                                original_label=item["query"],
                            ),
                        )
                        for item in data
                    ]
            elif input_file.endswith((".txt", ".tsv")):
                # cui||mention[||domain]; .tsv files without "||" use id<TAB>mention[<TAB>domain]
                is_tsv = input_file.endswith(".tsv")
                seen_labels = set()
                with open(input_file, "r", encoding="utf-8") as file:
                    for line in tqdm(file, desc="Loading queries from input file"):
                        line = line.strip()
                        if line == "":
                            continue
                        if is_tsv and "||" not in line:
                            parts = line.split("\t")
                        else:
                            parts = line.split("||")
                        # print(f"Parts: {parts}")
                        # if len(parts) < 2 and len(parts) > 0:
                        if len(parts) == 2:
                            cui, query = str(parts[0]).lower(), parts[1].strip().lower()
                            if cui == "cui-less":
                                continue
                            # print(f"cui={cui}, query={query}")
                            if query not in seen_labels:
                                queries.append(
                                    (
                                        cui,
                                        QueryDecomposedModel(
                                            name=cui,
                                            full_query=query,
                                            base_entity=query,
                                            categories=[],
                                            unit=None,
                                            formula=None,
                                            domain="all",
                                            rel=None,
                                            original_label=query,
                                        ),
                                    )
                                )
                                seen_labels.add(query)
                        elif len(parts) > 2:
                            cui, query, domain = (
                                str(parts[0]).lower(),
                                parts[1].strip().lower(),
                                parts[2].strip().lower(),
                            )
                            if cui == "cui-less":
                                continue
                            if query not in seen_labels:
                                queries.append(
                                    (
                                        cui,
                                        QueryDecomposedModel(
                                            name=cui,
                                            full_query=query,
                                            base_entity=query,
                                            categories=[],
                                            unit=None,
                                            formula=None,
                                            domain=domain,
                                            rel=None,
                                            original_label=query,
                                        ),
                                    )
                                )
                                seen_labels.add(query)
            else:
                logger.error(
                    f"Unsupported input file type: {input_file} (expected .csv, .tsv, .txt or .json)"
                )

        # filter duplicates
        print(f"Total queries loaded = {len(queries)}")
        return queries, is_mapped
    except Exception as e:
        logger.error(f"Error loading data from {input_file}: {e}", exc_info=True)
        return None, is_mapped


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build a synonym graph")
    args = parser.parse_args()
    parser.add_argument(
        "--data_dir", type=str, default=DATA_DIR, help="Path to the data directory"
    )
    parser.add_argument(
        "--output_dir",
        default=f"{args.data_dir}/output/concept.jsonl",
        type=str,
        help="Path to the output directory",
    )
    data_dir = args.data_dir
    output_dir = args.output_dir
    print(f"data_dir={data_dir}")
    print(f"data_dir={data_dir}")
    concepts, max_len = load_concepts(None, data_dir)
    chunk_size = max_len
    overlap = 0
    if max_len > 1300:
        chunk_size = 1300
        overlap = 100
    documents = split_text(concepts, [chunk_size], [overlap])[0]
    save_docs_to_jsonl(documents, output_dir)
