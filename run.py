
import argparse
from rag.bi_encoder import SAPEmbeddings
from langchain_qdrant import FastEmbedSparse
from rag.retriever import map_data
from rag.param import (
     EMB_MODEL_NAME,
     VECTOR_PATH,
     DATA_DIR,
     RETRIEVER,
     SYN_COLLECTION_NAME,
     LLM_ID,
)
from datetime import datetime
from rag.vector_index import (
     generate_vector_index,
    initiate_api_retriever,
    set_merger_retriever,
    # set_compression_retriever,
)
from rag.utils import append_results_to_csv, save_results_for_eval, global_logger as logger

from rag.data_loader import load_data
from rag.manager import LLMManager
from rag.study_context import read_study_context
# import asyncio
import os
import signal
import sys

def graceful_shutdown(signum, frame):
    logger.info("Graceful shutdown initiated.")
    # Perform cleanup operations here: close database connections, save state, etc.
    sys.exit(0)


if __name__ == "__main__":
    
    signal.signal(signal.SIGINT, graceful_shutdown)
    signal.signal(signal.SIGTERM, graceful_shutdown)
    parser = argparse.ArgumentParser(description="Load and configure retrievers.")
    parser.add_argument('--model_id', type=str, default=EMB_MODEL_NAME, help='Model identifier for embeddings')
    parser.add_argument('--vector_path', type=str, default=VECTOR_PATH, help='Path to vector data')
    parser.add_argument('--data_dir', type=str, default=DATA_DIR, help='Directory containing data')
    parser.add_argument('--retriever_type', type=str, default=RETRIEVER, help='Directory containing data')
    parser.add_argument('--collection_name', type=str, default=SYN_COLLECTION_NAME, help='vector collection name')
    parser.add_argument('--llm_id', type=str, default=LLM_ID, help='LLM model name')
    parser.add_argument('--topk', type=int, default=5, help='Top k documents to retrieve')
    parser.add_argument('--input_file', type=str, required=True, help='File containing queries (.csv, .tsv or .txt)')
    parser.add_argument('--custom_data', action=argparse.BooleanOptionalAction, default=True, help='input is a data dictionary (default); --no-custom_data for benchmark files')
    parser.add_argument('--eval', action='store_true', help='Flag to use custom data for retriever')
    parser.add_argument('--is_omop_data', action=argparse.BooleanOptionalAction, default=True, help='search the omop vocabularies (default)')
    parser.add_argument('--output_file', type=str, required=False, help='File to save the results (default: <input>_mapped.csv for --custom_data, <input>_mapped.txt otherwise)')
    parser.add_argument('--limit', type=int, default=None, help='Only map the first N queries (for quick tests)')
    parser.add_argument('--study_context', type=str, default=None, help='optional text file describing the study (CMEO fields, one "field: value" per line), used to interpret abbreviations')
    parser.add_argument('--flag', type=str, default='inference', help='inference (default); recreate / update rebuild the old index')
    parser.add_argument('--document_file_path', type=str, required=False, help='For recreate or update documents-add in data directory')
    parser.add_argument('--embedding_type', type=str, default= 'hier', required=False, help='For recreate or update documents-add in data directory')
    
    logger.info("Parsing arguments...")
    start_time = datetime.now()
    # parser.add_argument('--custom_data',action='store_true',help='Flag to use custom data for retriever')
    args = parser.parse_args()
    if args.study_context:
        read_study_context(args.study_context)  # stop early when the file is missing or empty
        os.environ["CDE_STUDY_CONTEXT"] = os.path.abspath(args.study_context)
    # data dictionaries are written back as CSV; public benchmark datasets as the
    # query<TAB>label<TAB>domain<TAB>code file read by evaluation/eval_metrics.py
    input_base, _ = os.path.splitext(args.input_file)
    output_file = args.output_file or (
        f"{input_base}_mapped.csv" if args.custom_data else f"{input_base}_mapped.txt"
    )
    logger.info(f"Using output file: {output_file}")
    data,mapped_flag = load_data(args.input_file, load_custom=args.custom_data)
    if data is None:
        logger.error(f"Could not load queries from {args.input_file}")
        sys.exit(1)
    if args.limit is not None:
        data = data[:args.limit]
    if not mapped_flag and LLMManager.get_instance(args.llm_id) is None:
        logger.error(f"Unknown or unavailable model '{args.llm_id}' (--llm_id); see rag/manager.py")
        sys.exit(1)
    if mapped_flag:
        raise Warning("Input data is already mapped, please provide raw data for retrieval.")
    else:
        embeddings = SAPEmbeddings(model_id=args.model_id)
        sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm42-all-minilm-l6-v2-attentions")
        hybrid_search = generate_vector_index(embeddings, sparse_embeddings, docs_file= args.document_file_path,mode=args.flag,
                                            collection_name=args.collection_name, topk=args.topk)
        # compressed_hybrid_retriever =  set_compression_retriever(hybrid_search)
        athena_api_retriever = initiate_api_retriever()
        merger_retriever= set_merger_retriever(retrievers=[hybrid_search,athena_api_retriever])
        # merger_retriever = set_compression_retriever(merger_retriever)
        results=map_data(data,merger_retriever,custom_data=args.custom_data,output_file=output_file,
                llm_name=args.llm_id,topk=args.topk,do_eval=args.eval, is_omop_data=args.is_omop_data, )
        print(f"Results: {results}")
        if args.custom_data:
            append_results_to_csv(args.input_file, results, logger, output_file_path=output_file, llm_id=args.llm_id)
        else:
            save_results_for_eval(data, results, output_file)
        logger.info(f"Results saved to: {output_file}")
        logger.info(f"Total time taken: {str(datetime.now() - start_time)}")
        
    logger.handlers[0].flush()
        
        # logger.info(f"Retrieval complete, results saved to:{output_file}")
    
