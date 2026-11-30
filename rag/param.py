
import os
from datetime import datetime
CLASS = 'omop_v5.4' #class
os.environ['HF_HOME'] = 'resources/models'
CUDA_NUM = 0 # used GPU num
LOOK_UP_FILE = "data/output/lookup.csv"
CROSS_MODEL_ID = "ncbi/MedCPT-Cross-Encoder"
# Query embedding model for concept retrieval. It MUST be the model the Qdrant collection
# (SYN_COLLECTION_NAME) was built with: concept_mapping_1 holds ~3.7M SapBERT vectors, and a
# different model of the same size would give meaningless matches without any error.
EMB_MODEL_NAME  ="cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
VECTOR_PATH="komal.qdrant.137.120.31.148.nip.io"   #:6333
QDRANT_PORT = 443
SYN_COLLECTION_NAME = 'concept_mapping_1'
#"HIERARCHY_AWARE_SYNONYMS_MAPPING_SAPBERT"   #we embed entities entity+synonym as whole instead of there aggregation
SYN_SPARSE_COLLECTION_NAME = "SYNONYMS_MAPPING_SPARSE_SPLADE"  # SYNONYMS_MAPPING_SPARSE
SYN_SPARSE_COLLECTION_NAME_2 = "SYNONYMS_MAPPING_SPARSE_SPLADE_ST_SLAMUR"  # SYNONYMS_MAPPING_SPARSE with semantic type and few vocabs  = snomed, loinc, atc, mesh,usum,rxnorm
SELECTED_COLLECTION_NAME = None
DB_FILE = 'variables.db'
NEAREST_SAMPLE_NUM = 64
QUANT_TYPE = 'scalar'
LLM_ID = 'litellm/qwen3.8-g2'   # default model (LiteLLM proxy, see README); also: 'litellm/gemma4-g1'
CANDIDATE_GENERATOR_BATCH_SIZE = 64
CACHE_DIR = 'resources/models'
LLAMA_CACHE_DIR = 'resources/models/llama'
DATA_DIR="data"
RETRIEVER = 'dense+sparse'
MODEL_NAME = 'llama3.1'   #'gpt-4o-mini'
# MAPPING_CACHE_FILE = 'data/output/mapping.csv'
# MAPPING_CACHE_FILE = f"../data/output/mapping_{MODEL_NAME}.csv"
# DB_PATH = '/workspace/rag_pipeline/db/llama_mapping_bm25.csv'
TOPK = 10

# Target domains for the extraction step (OMOP CDM v5.4 tables). Single source of truth for the
# extraction prompt, output validation and extras/scripts/clean_mapping_templates.py. A FHIR resource
# option may be added later; keep domain names out of hard-coded prompts.
OMOP_DOMAINS = [
    "person",
    "visit_occurrence",
    "visit_detail",
    "condition_occurrence",
    "drug_exposure",
    "procedure_occurrence",
    "device_exposure",
    "measurement",
    "observation",
    "observation_period",
    "death",
    "specimen",
    "note_nlp",
]
# Spellings LLMs/examples produce, mapped to OMOP_DOMAINS.
DOMAIN_ALIASES = {
    "condition": "condition_occurrence",
    "condition_era": "condition_occurrence",
    "condition_occurence": "condition_occurrence",
    "drug": "drug_exposure",
    "drug_era": "drug_exposure",
    "procedure": "procedure_occurrence",
    "device": "device_exposure",
    "device_era": "device_exposure",
    "visit": "visit_occurrence",
    "visit_occurance": "visit_occurrence",
    "observations": "observation",
    "demographics": "person",
    "family history": "observation",
}
CHAT_HISTORY_FILE = f"data/output/chat_history{MODEL_NAME}.pkl"
LEARNING_RATE = 1e-5
DOCUMENT_PATH = f"{DATA_DIR}/output/bm25docs.pkl"
GRAPH_DATA = f"{DATA_DIR}/input/omop_v5.4/omop_bi_graph.pkl"
INPUT_DATA_PATH = f"{DATA_DIR}/input/omop_v5.4/concepts.csv"
OUTPUT_DATA_PATH = f"{DATA_DIR}/output/sapbert_emb_docs_json.jsonl"
# concepts.jsonl,data/output/sapbert_emb_docs_json.jsonl
DES_DICT_PATH = None #description data path
LOG_FILE = f"resources/logs/log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
DES_LIMIT_LENGTH = 256
MAPPING_FILE = f"{DATA_DIR}/input/mapping_templates.json"
# curated few-shot examples for decomposition, by variable kind (lab, event, questionnaire, ...);
# when the file is missing the examples in MAPPING_FILE are used
DECOMPOSITION_EXAMPLES = os.getenv("CDE_DECOMPOSITION_EXAMPLES", f"{DATA_DIR}/input/decomposition_examples.json")
SELECTOR_PATH = "data/output/selector_.pkl"
# Multi-LLM consensus re-ranking (rag/consensus.py). Empty list = legacy single-LLM
# averaging in llm_chain.calculate_belief_scores (as used for the published results).
CONSENSUS_LLMS = []  # e.g. ["llama3.1", "gpt-4o-mini", "mixtral"]
CONSENSUS_SAMPLES = 2  # prompt runs per LLM, each with a different candidate order
CONSENSUS_RELIABILITY_FILE = f"{DATA_DIR}/output/consensus_reliability.json"
CONSENSUS_LOG_FILE = f"{DATA_DIR}/output/consensus_ballots.jsonl"  # ballots for fitting reliability
CONSENSUS_ACCEPT_THRESHOLD = 0.25  # calibrate with consensus.calibrate_accept_threshold
CONSENSUS_MIN_AGREEMENT = 0.6

