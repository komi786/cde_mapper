import json
import hashlib
from langchain_huggingface import HuggingFaceEndpoint
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_together import ChatTogether
import os
from .utils import global_logger as logger

from langchain_ollama import ChatOllama
from threading import Lock
from dotenv import load_dotenv


import threading
from langchain_community.vectorstores.faiss import FAISS
from langchain_core.example_selectors import (
    SemanticSimilarityExampleSelector,
)
from typing import List, Dict, Optional, Any
from langchain_core.embeddings import Embeddings
from langchain_community.embeddings import FastEmbedEmbeddings  # noqa: F401 (kept for other users)
from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import QdrantClient
from .param import VECTOR_PATH, QDRANT_PORT


def qdrant_api_key():
    """API key for the Qdrant server from QDRANT_API_KEY (environment or .env); None if unset."""
    load_dotenv()
    return os.getenv("QDRANT_API_KEY", "").strip() or None


# Embedding model used to pick few-shot examples (clinical sentence similarity).
# Concept retrieval keeps using SapBERT (rag/bi_encoder.py); this only affects example selection.
EXAMPLE_EMBEDDING_MODEL = "FremyCompany/BioLORD-2023"
EXAMPLE_INDEX_SUFFIX = EXAMPLE_EMBEDDING_MODEL.split("/")[-1].lower()  # saved index per model


def example_embeddings():
    return HuggingFaceEmbeddings(model_name=EXAMPLE_EMBEDDING_MODEL,
                                 encode_kwargs={"normalize_embeddings": True})


class QdrantClientSingleton:
    _instance = None

    @classmethod
    def get_instance(cls, url=VECTOR_PATH, port=QDRANT_PORT, prefer_grpc=False):
        if cls._instance is None:
            cls._instance = QdrantClient(url=url, port=port, https=True, timeout=500,
                                         api_key=qdrant_api_key())
            cls._instance.get_collections()
        return cls._instance


class LLMManager:
    _instances = {}
    _lock = Lock()

    @staticmethod
    def get_instance(model="llama", hugging_face=False):
        try:
            # Create a unique key for each configuration
            key = f"{model}{'_hf' if hugging_face else ''}"
            print(f"LLMManager: Getting instance for key: {key}")
            if key not in LLMManager._instances:
                with LLMManager._lock:
                    # Double check locking pattern
                    if key not in LLMManager._instances:
                        LLMManager._instances[key] = LLMManager._load_llm(
                            model, hugging_face
                        )
            return LLMManager._instances[key]
        except Exception as e:
            logger.info(f"Error loading LLM: {e}")
            return None

    @staticmethod
    def _load_llm(model="llama3", hugging_face=False):
        load_dotenv()
        # open_ai_key = os.getenv("OPENAI_API_KEY")
        my_openai_key = os.getenv("CT_MAPPER_OPENAI_API_KEY")
        # org_id = os.getenv("OPENAI_ORG_ID")
        my_org_id = os.getenv("CT_MAPPER_OPENAI_ORG_ID")
        groq_api = os.getenv("GROQ_API_KEY")
        togather_api = os.getenv("TOGATHER_API_KEY")
        hf_key = os.getenv("HF_API_KEY")
        # mixtral_api = os.getenv("MIXTRAL_API_KEY")
        if hugging_face and "gpt" not in model:
            if model == "llama":
                active_model = HuggingFaceEndpoint(
                    endpoint_url="https://baid4h7mdw0v6bco.us-east-1.aws.endpoints.huggingface.cloud",
                    max_new_tokens=15000,
                    top_k=10,
                    top_p=0.95,
                    typical_p=0.95,
                    temperature=0,
                    repetition_penalty=1.03,
                    huggingfacehub_api_token=hf_key,
                )
            if model == "llama_medical":
                active_model = HuggingFaceEndpoint(
                    endpoint_url="https://baid4h7mdw0v6bco.us-east-1.aws.endpoints.huggingface.cloud",
                    max_new_tokens=15000,
                    top_k=10,
                    top_p=0.95,
                    typical_p=0.95,
                    temperature=0,
                    repetition_penalty=1.03,
                    huggingfacehub_api_token=hf_key,
                )
        elif model.startswith("litellm/"):
            active_model = load_litellm_model(model.split("/", 1)[1])
        else:
            if model == "llama3":
                # active_model = ChatGroq(temperature=0,groq_api_key=groq_api, model="llama-3.1-70b-versatile",max_retries=3)
                active_model = ChatTogether(
                    api_key=togather_api,
                    model="meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
                    temperature=0,
                    max_retries=3,
                )
                print("ChatTogether")
                # active_model = ChatOllama(
                #     base_url="http://ollama:11434",  # Ollama server endpoint
                #     model="llama3.1:8b",
                #     temperature=0,
                # )
            elif model == "llama3.1":
                # active_model = ChatGroq(temperature=0,groq_api_key=groq_api, model="llama-3.1-70b-versatile",max_retries=3)
                # active_model = ChatOllama(
                #     base_url="http://ollama:11434",  # Ollama server endpoint
                #     model="llama3.1:70b",
                #     temperature=0,
                # )
                active_model = ChatTogether(
                    api_key=togather_api,
                    model="meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
                    temperature=0,
                    max_retries=3,
                )

            elif model == "local_llama3.1":
                active_model = ChatOllama(
                    base_url="http://ollama:11434",  # Ollama server endpoint
                    model="llama3.1:70b",
                    temperature=0,
                )
                # active_model = ChatTogether(
                #     api_key=togather_api,
                #     model="meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
                #     temperature=0,
                #     max_retries=3,
                # )
            elif model == "deepseek_r1":
                active_model = ChatOllama(
                    base_url="http://ollama:11434",  # Ollama server endpoint
                    model="deepseek-r1:70b",
                    temperature=0,
                )
                # active_model = ChatTogether(
                #     api_key=togather_api,
                #     model="meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
                #     temperature=0,
                #     max_retries=3,
                # )
            elif model == "llama3.2":
                active_model = ChatTogether(
                    api_key=togather_api,
                    model="meta-llama/Llama-3.2-90B-Vision-Instruct-Turbo",
                    temperature=0,
                    max_retries=3,
                )
            elif model == "gpt4":
                active_model = ChatOpenAI(
                    model="gpt-4-turbo",
                    temperature=0,
                    timeout=None,
                    openai_api_key=my_openai_key,
                    organization=my_org_id,
                )
            elif model == "gpt-4o":
                active_model = ChatOpenAI(
                    model="gpt-4o",
                    temperature=0,
                    timeout=None,
                    openai_api_key=my_openai_key,
                    organization=my_org_id,
                )
            elif model == "gpt-4o-mini":
                active_model = ChatOpenAI(
                    model="gpt-4o-mini",
                    temperature=0,
                    timeout=None,
                    openai_api_key=my_openai_key,
                    organization=my_org_id,
                )
            elif model == "gpt3.5":
                active_model = ChatOpenAI(
                    model="gpt-3.5-turbo-0125",
                    temperature=0,
                    timeout=None,
                    max_retries=2,
                    openai_api_key=my_openai_key,
                    organization=my_org_id,
                )
            elif model == "gemma":
                active_model = ChatTogether(
                    api_key=togather_api,
                    model="google/gemma-2-27b-it",
                    temperature=0,
                    max_retries=3,
                )

            elif model == "mistral":
                active_model = ChatTogether(
                    api_key=togather_api,
                    model="mistralai/Mistral-7B-Instruct-v0.3",
                    temperature=0,
                    max_retries=3,
                )
            elif model == "mixtral":
                active_model = ChatTogether(
                    api_key=togather_api,
                    model="mistralai/Mixtral-8x22B-Instruct-v0.1",
                    temperature=0,
                    max_retries=3,
                )
                # active_model = ChatMistralAI(mistral_api_key=mixtral_api,model="open-mixtral-8x7b",temperature=0)
            elif model == "phi3":
                active_model = load_local_llm_instance(model_name="phi3")

        return active_model


def load_litellm_model(model_name: str):
    """Chat model served by a LiteLLM proxy (OpenAI-compatible API), e.g. --llm_id litellm/qwen3.8-g2.

    Configuration from the environment (or .env):
      LITELLM_BASE_URL          proxy URL, e.g. https://<host>/v1   (required)
      LITELLM_API_KEY           key for the proxy                    (required)
      LITELLM_REASONING_EFFORT  optional, sent only when set (e.g. low / medium / xhigh;
                                the accepted values depend on the model)
      LITELLM_THINKING          on / off (default off). Off sends
                                chat_template_kwargs.enable_thinking=false: thinking models
                                (e.g. qwen3.8-g2) answer ~4x faster with short structured
                                answers; models without thinking ignore it.
    """
    load_dotenv()
    base_url = os.getenv("LITELLM_BASE_URL", "").strip()
    api_key = os.getenv("LITELLM_API_KEY", "").strip()
    if not base_url or not api_key:
        raise ValueError(
            "LiteLLM model requested but LITELLM_BASE_URL and/or LITELLM_API_KEY are not set "
            "(environment or .env)."
        )
    if not model_name:
        raise ValueError("LiteLLM model name missing: use --llm_id litellm/<model>.")
    effort = os.getenv("LITELLM_REASONING_EFFORT", "").strip()
    thinking = os.getenv("LITELLM_THINKING", "off").strip().lower()
    if thinking not in ("on", "off"):
        raise ValueError(f"LITELLM_THINKING must be 'on' or 'off', got {thinking!r}.")
    extra_body = {}
    if effort:
        extra_body["reasoning_effort"] = effort
    if thinking == "off":
        extra_body["chat_template_kwargs"] = {"enable_thinking": False}
    return ChatOpenAI(
        model=model_name,
        base_url=base_url,
        api_key=api_key,
        temperature=0,
        max_retries=3,
        # seconds per request (CDE_LLM_TIMEOUT, default 120); the library default (600 s, then 3 retries) let one
        # hung request block a row for up to 40 minutes
        timeout=float(os.getenv("CDE_LLM_TIMEOUT", "120")),
        extra_body=extra_body or None,
    )


def load_local_llm_instance(model_name="phi3"):
    from langchain_community.llms.ollama import Ollama

    #     local_path = (
    #     "/workspace/rag_pipeline/models/Phi-3-mini-4k-instruct-onnx"  # replace with your desired local file path
    # )
    llm = Ollama(
        model=model_name
    )  # assuming you have Ollama installed and have llama3 model pulled with `ollama pull llama3 `
    return llm


class CustomSemanticSimilarityExampleSelector(SemanticSimilarityExampleSelector):
    """Custom Selector to check for existing vector store before creating a new one."""

    @classmethod
    def from_examples(
        cls,
        examples: List[Dict[str, str]],
        embeddings: Embeddings,
        vectorstore_cls: type[FAISS],
        k: int = 4,
        input_keys: Optional[List[str]] = None,
        *,
        example_keys: Optional[List[str]] = None,
        vectorstore_kwargs: Optional[Dict] = None,
        selector_path: Optional[str] = None,
        content_key: Optional[str] = None,
        **vectorstore_cls_kwargs: Any,
    ) -> "CustomSemanticSimilarityExampleSelector":
        if selector_path is None:
            selector_path = f"data/db/faiss_index_{content_key}"

        if os.path.exists(selector_path):
            print(f"Selector path exist: {selector_path}")
            # Load the existing FAISS index
            vectorstore = vectorstore_cls.load_local(
                selector_path, embeddings, allow_dangerous_deserialization=True
            )
        else:
            print(f"Selector path does not exist: {selector_path}")
            string_examples = [cls._example_to_text(eg, input_keys) for eg in examples]
            vectorstore = vectorstore_cls.from_texts(
                string_examples,
                embeddings,
                metadatas=examples,
                **vectorstore_cls_kwargs,
            )
            vectorstore.save_local(selector_path)
        return cls(
            vectorstore=vectorstore,
            k=k,
            input_keys=input_keys,
            example_keys=example_keys,
            vectorstore_kwargs=vectorstore_kwargs,
        )


class ExampleSelectorManager:
    _lock = threading.Lock()
    _selectors = {}

    @staticmethod
    def get_example_selector(
        context_key: str,
        examples: List[Dict[str, str]],
        k=4,
        score_threshold=0.6,
        selector_path=None,
    ):
        """
        Retrieves or creates a singleton example selector based on a context key.

        Args:
            context_key (str): A unique key to identify the selector configuration.
            examples (List[Dict[str, str]]): List of example dictionaries.
            embedding (Embedding): The embedding object to use.
            faiss_index (FAISS): The FAISS index object for vector storage and retrieval.
            k (int): Number of nearest neighbors to consider.
            score_threshold (float): Threshold for considering similarity scores.

        Returns:
            SemanticSimilarityExampleSelector: An initialized example selector.
        """
        # with ExampleSelectorManager._lock:
        #     if context_key not in ExampleSelectorManager._selectors:
        #         try:
        #             embedding = FastEmbedEmbeddings(model_name='BAAI/bge-small-en-v1.5')
        #             embedding._model = embedding.model_dump().get("_model")
        #             if embedding is None:
        #                 raise Exception("Embedding not initialized.")
        #             if FAISS is None:
        #                 raise Exception("FAISS not initialized.")
        #             if selector_path is None:
        #                 selector_path = f'data/output/selector_{context_key}.pkl'

        #             # Check if the selector pickle file exists
        #             if os.path.exists(selector_path):
        #                 # Load the selector object from pickle
        #                 with open(selector_path, 'rb') as f:
        #                     selector = pickle.load(f)
        #                 logger.info(f"Loaded existing selector from {selector_path}.")

        #                 # Re-initialize the embedding model
        #                 # selector.vectorstore.embedding = embedding
        #                 ExampleSelectorManager._selectors[context_key] = selector
        #             # Initialize the selector once using the provided examples and embedding
        #             else:
        #                 selector = SemanticSimilarityExampleSelector.from_examples(
        #                     examples=examples,
        #                     embeddings=embedding,
        #                     vectorstore_cls=FAISS,
        #                     k=k,
        #                     # fetch_k=20,   #only in maxmarginal relevance
        #                     vectorstore_kwargs={"fetch_k": 40, "lambda_mult": 0.5},
        #                     # ={"score_threshold": score_threshold},
        #                     input_keys=['input']  # Assuming 'input' is the key in your examples dict
        #                 )
        #                 # store selector in pkl file with respective context_key

        #                 ExampleSelectorManager._selectors[context_key] = selector
        #                 with open(selector_path, 'wb') as f:
        #                     pickle.dump(selector, f)
        #                 logger.info(f"Saved selector object to {selector_path}.")

        #                 ExampleSelectorManager._selectors[context_key] = selector
        #                 logger.info(f"Example selector initialized for context: {context_key}.")
        #         except Exception as e:
        #             logger.info(f"Error initializing example selector for {context_key}: {e}")
        #             raise
        #     return ExampleSelectorManager._selectors[context_key]

        with ExampleSelectorManager._lock:
            if context_key not in ExampleSelectorManager._selectors:
                try:
                    if selector_path is None:
                        # the saved index is named after the examples' content (inputs AND outputs: the
                        # index stores both), so changed examples get a new index instead of silently
                        # reusing the old one
                        digest = hashlib.sha1(
                            json.dumps(examples, sort_keys=True, default=str, ensure_ascii=False).encode("utf-8")
                        ).hexdigest()[:10]
                        selector_path = (
                            f"example_selector/faiss_index_{context_key}_{EXAMPLE_INDEX_SUFFIX}_{digest}"
                        )
                        os.makedirs(
                            os.path.dirname(selector_path), exist_ok=True
                        )  # Create the directory if it doesn't exist
                    # Initialize the embeddings
                    embedding = example_embeddings()
                    # Initialize the selector using the vector store
                    selector = CustomSemanticSimilarityExampleSelector.from_examples(
                        examples=examples,
                        embeddings=embedding,
                        vectorstore_cls=FAISS,
                        k=k,
                        vectorstore_kwargs={"fetch_k": 40, "lambda_mult": 0.2},
                        input_keys=[
                            "input"
                        ],  # Assuming 'input' is the key in your examples dict,
                        selector_path=selector_path,
                    )
                    ExampleSelectorManager._selectors[context_key] = selector
                    logger.info(
                        f"Example selector initialized for context: {context_key}."
                    )

                except Exception as e:
                    logger.error(
                        f"Error initializing example selector for {context_key}: {e}",
                        exc_info=True,
                    )
                    raise
            return ExampleSelectorManager._selectors[context_key]


# Usage:
# Assuming embedding and FAISS index are initialized elsewhere
# example_selector = ExampleSelectorManager.get_example_selector("default_context", examples, embedding, faiss_index)
