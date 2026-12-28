import ast
from langchain_core.prompts import (
    ChatPromptTemplate,
    PromptTemplate,
    FewShotChatMessagePromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
# import tiktoken
from .study_context import with_study_context
from .utils import load_mapping, global_logger as logger
from pydantic.v1 import ValidationError
from langchain_core.output_parsers import JsonOutputParser
from langchain.output_parsers import OutputFixingParser
from typing import List, Dict, Any
import time
from langchain_core.callbacks.base import BaseCallbackHandler
from .utils import fix_json_quotes, create_document_string
from collections import defaultdict
from functools import lru_cache
import json
import os
import random
import re
import json_repair
from . import consensus
from . import metrics
from .param import (
    MAPPING_FILE,
    DECOMPOSITION_EXAMPLES,
    LLM_ID,
    CONSENSUS_LLMS,
    CONSENSUS_SAMPLES,
    CONSENSUS_RELIABILITY_FILE,
    CONSENSUS_LOG_FILE,
    CONSENSUS_ACCEPT_THRESHOLD,
    CONSENSUS_MIN_AGREEMENT,
    OMOP_DOMAINS,
    DOMAIN_ALIASES,
)
from .py_model import QueryDecomposedModel, sanitize_keys
from .manager import LLMManager, ExampleSelectorManager

parser = JsonOutputParser()
_fixing_parsers = {}


def as_dict_list(results):
    """selection answer as a list of dicts (also when the model returns dicts as strings)"""
    if isinstance(results, dict):
        results = [results]
    if not isinstance(results, list):
        return None
    out = []
    for item in results:
        if isinstance(item, str):
            try:
                item = json.loads(item)
            except (ValueError, TypeError):
                try:
                    item = ast.literal_eval(item.strip())
                except (ValueError, SyntaxError):
                    return None
        if not isinstance(item, dict):
            return None
        out.append(item)
    return out


def parse_json_output(text, llm_name=LLM_ID):
    """parse the LLM json answer, repair it locally if needed, LLM fixer as last step"""
    if not isinstance(text, str):
        return text
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        pass
    repaired = json_repair.loads(text)
    if isinstance(repaired, (dict, list)) and repaired:
        metrics.count("json.repaired_locally")
        return repaired
    if llm_name not in _fixing_parsers:
        _fixing_parsers[llm_name] = OutputFixingParser.from_llm(
            parser=parser, llm=LLMManager.get_instance(llm_name), max_retries=3
        )
    metrics.count("json.fixed_by_llm")
    return _fixing_parsers[llm_name].parse(text)
REQUEST_LIMIT = 30
TIME_WINDOW = 60
# from langchain_core.tracers.stdout import ConsoleCallbackHandler
# import langchain
# langchain.verbose = True
# # example_selector: Optional[SemanticSimilarityExampleSelector] = None
# class CustomHandler(BaseCallbackHandler):
#     def on_llm_start(
#         self, serialized: Dict[str, Any], prompts: List[str], **kwargs: Any
#     ) -> Any:
#         formatted_prompts = "\n".join(prompts)
#         _log.info(f"Prompt:\n{formatted_prompts}")

# def is_history_relevant(history_message, query):
#     content = history_message.content
#     if match := re.match(r'query:(.*?), output:(.*)', content):
#          input_ = match.group(1).strip()
#          score = reranker.compute_score([input_,query],normalize=True)
#          logger.info(f"History Relevance score={score}")
#          if score > 0.9:
#              return True
#     return False

# # Keep track of request timestamps
# request_timestamps = deque(maxlen=30)

# def rate_limit_check(request_limit: int = REQUEST_LIMIT, time_window: int = TIME_WINDOW):
#     """
#     Limit the number of requests to `request_limit` in a given `time_window` (in seconds).
#     If the limit is reached, the function will sleep until a request is allowed.

#     :param request_limit: Maximum number of requests allowed in the time window.
#     :param time_window: Time window in seconds (e.g., 60 for one minute).
#     """
#     current_time = time.time()

#     # Remove timestamps older than the time window
#     while request_timestamps and current_time - request_timestamps[0] > time_window:
#         request_timestamps.popleft()

#     # Check if we are within the request limit
#     if len(request_timestamps) >= request_limit:
#         if request_timestamps:
#             # Calculate how long to sleep until the first timestamp is outside the time window
#             time_to_wait = time_window - (current_time - request_timestamps[0])
#             print(f"Rate limit reached. Sleeping for {time_to_wait:.2f} seconds.")

#             time.sleep(300)

#     # After sleeping (or if no sleep was needed), log the new request
#     request_timestamps.append(time.time())


def get_relevant_examples(
    query: str,
    content_key: str,
    examples: List[Dict[str, str]],
    topk=2,
    min_score=0.5,
    selector_path=None,
) -> List[Dict]:
    try:
        # Obtain the singleton example selector
        if examples is None or len(examples) == 0:
            logger.info("No examples found")
            return []
        selector = ExampleSelectorManager.get_example_selector(
            content_key, examples, k=topk, score_threshold=min_score
        )

        selected_examples = selector.select_examples({"input": f"{query}"})

        return selected_examples
    except Exception as e:
        logger.info(
            f"Error in get_relevant_examples: {e} for query:{query} and content_key:{content_key}"
        )
        return []


# def extract_ir(base_entity, associated_entities, active_model):
#     if base_entity is None or associated_entities is None or len(associated_entities) == 0:
#         return None
#     relations = ['Is attribute of','Has specimen procedure', 'Has specimen source identity', 'Has specimen source morphology', 'Has specimen source topography', 'Has specimen substance', 'Has due to', 'Has subject relationship context', 'Has dose form', 'Occurs after', 'Has associated procedure', 'Has direct procedure site', 'Has indirect procedure site', 'Has procedure device', 'Has procedure morphology', 'Has finding context', 'Has procedure context', 'Has temporal context', 'Associated with finding', 'Has surgical approach', 'Using device', 'Using energy', 'Using substance', 'Using access device', 'Has clinical course', 'Has route of administration', 'Using finding method', 'Using finding informer', 'Has off-label drug indication', 'Has drug contra-indication', 'Precise ingredient of', 'Tradename of', 'Dose form of', 'Form of', 'Ingredient of', 'Consists of', 'Is contained in', 'Reformulated in', 'Recipient category of', 'Procedure site of', 'Priority of', 'Pathological process of', 'Part of', 'Severity of', 'Revision status of', 'Access of', 'Occurrence of', 'Laterality of', 'Interprets of', 'Indirect morphology of', 'Is a', 'Indirect device of', 'Specimen of', 'Interpretation of', 'Intent of', 'Focus of', 'Definitional manifestation of', 'Active ingredient of', 'Finding site of', 'Episodicity of', 'Direct substance of', 'Direct morphology of', 'Direct device of', 'Causative agent of', 'Associated morphology of', 'Associated finding of', 'Measurement method of', 'Specimen procedure of', 'Specimen source identity of', 'Specimen source morphology of', 'Specimen source topography of', 'Specimen substance of', 'Due to of', 'Subject relationship context of', 'Dose form of', 'Occurs before', 'Associated procedure of', 'Direct procedure site of', 'Indirect procedure site of', 'Procedure device of', 'Procedure morphology of', 'Finding context of', 'Procedure context of', 'Temporal context of', 'Finding associated with', 'Surgical approach of', 'Device used by', 'Energy used by', 'Substance used by', 'Access device used by', 'Has clinical course of', 'Route of administration of', 'Finding method of', 'Finding informer of', 'Is off-label indication of', 'Is contra-indication of', 'Has ingredient', 'Ingredient of', 'Module of', 'Has Extent', 'Extent of', 'Has Approach', 'Has therapeutic class', 'Therapeutic class of', 'Drug-drug interaction for', 'Is involved in drug-drug interaction', 'Has pharmaceutical preparation', 'Pharmaceutical preparation contained in', 'Approach of', 'Has quantified form', 'Has dispensed dose form', 'Dispensed dose form of', 'Has specific active ingredient', 'Specific active ingredient of', 'Has basis of strength substance', 'Basis of strength substance of', 'Has Virtual Medicinal Product', 'Virtual Medicinal Product of', 'Has Answer', 'Answer of', 'Has Actual Medicinal Product', 'Actual Medicinal Product of', 'Is pack of', 'Has pack', 'Has trade family group', 'Trade family group of', 'Has excipient', 'Excipient of', 'Follows', 'Followed by', 'Has discontinued indicator', 'Discontinued indicator of', 'Has legal category', 'Legal category of', 'Dose form group of', 'Has dose form group', 'Has precondition', 'Precondition of', 'Has inherent location', 'Inherent location of', 'Has technique', 'Technique of', 'Has relative part', 'Relative part of', 'Has process output', 'Process output of', 'Inheres in', 'Has inherent', 'Has direct site', 'Direct site of', 'Characterizes', 'Has property type', 'Property type of', 'Panel contains', 'Contained in panel', 'Is characterized by', 'Has Module', 'Topic of', 'Has Topic', 'Has presentation strength numerator unit', 'Presentation strength numerator unit of', 'During', 'Has complication', 'Has basic dose form', 'Basic dose form of', 'Has disposition', 'Disposition of', 'Has dose form administration method', 'Dose form administration method of', 'Has dose form intended site', 'Dose form intended site of', 'Has dose form release characteristic', 'Dose form release characteristic of', 'Has dose form transformation', 'Dose form transformation of', 'Has state of matter', 'State of matter of', 'Temporally related to', 'Has temporal finding', 'Has Morphology', 'Morphology of', 'Has Measured Component', 'Measured Component of', 'Caused by', 'Causes', 'Has Etiology', 'Etiology of', 'Has Stage', 'Stage of', 'Quantified form of', 'Is a', 'Inverse is a', 'Has precise ingredient', 'Has tradename', 'Has dose form', 'Has form', 'Has ingredient', 'Constitutes', 'Contains', 'Reformulation of', 'Subsumes', 'Has recipient category', 'Has procedure site', 'Has priority', 'Has pathological process', 'Has part of', 'Has severity', 'Has revision status', 'Has access', 'Has occurrence', 'Has laterality', 'Has interprets', 'Has indirect morphology', 'Has indirect device', 'Has specimen', 'Has interpretation', 'Has intent', 'Has focus', 'Has definitional manifestation', 'Has active ingredient', 'Has finding site', 'Has episodicity', 'Has direct substance', 'Has direct morphology', 'Has direct device', 'Has causative agent', 'Has associated morphology', 'Has associated finding', 'Has measurement method', 'Has precise active ingredient', 'Precise active ingredient of', 'Has scale type', 'Has property', 'Concentration strength numerator unit of', 'Is modification of', 'Has modification of', 'Has unit', 'Unit of', 'Has method', 'Method of', 'Has time aspect', 'Time aspect of', 'Has component', 'Has end date', 'End date of', 'Has start date', 'Start date of', 'Has system', 'System of', 'Process duration', 'Process duration of', 'Has precoordinated (Question-Answer/Variable-Value) pair', 'Precoordinated (Question-Answer/Variable-Value) pair of', 'Has Category', 'Category of', 'Has biosimilar', 'Biosimilar of', 'Relative to', 'Relative to of', 'Count of active ingredients', 'Is count of active ingredients in', 'Has product characteristic', 'Product characteristic of', 'Has surface characteristic', 'Surface characteristic of', 'Has device intended site', 'Device intended site of', 'Has compositional material', 'Compositional material of', 'Has filling', 'Filling material of', 'Reference to variant', 'Variant refer to concept', 'Genomic DNA transcribes to mRNA', 'mRNA Translates to protein', 'mRNA is transcribed from genomic DNA', 'Protein is translated from mRNA', 'Has coating material', 'Coating material of', 'Has absorbability', 'Absorbability of', 'Process extends to', 'Process extends from', 'Has ingredient qualitative strength', 'Ingredient qualitative strength of', 'Has surface texture', 'Surface texture of', 'Is sterile', 'Is sterile of', 'Has target population', 'Target population of', 'Has status', 'Status of', 'Process acts on', 'Affected by process', 'Before', 'After', 'Towards', 'Subject of']
#     extracted_relations = []
#     # Refined prompt with examples
#     for secondary_entity in associated_entities:
#         base_prompt = base_prompt = f"""

#         Given the **Base Entity** (primary concept) and **associated entity** (secondary concepts), select the most appropriate relationship from the provided options.

#             **Instructions:**
#             - The relationship should describe how the **Base Entity** relates **to** the **Associated Entity**.
#             - Review the Base Entity and each Associated Entity.
#             - Use the examples below to guide your selection.
#             - Choose the relationship that best fits the direction from Base Entity to Associated Entity.
#             - Return only one relationship name as a string.
#             - Do not include any explanations or additional text. Do not use external resources.

#             **Examples:**
#                 1. Base Entity: 'chronic obstructive pulmonary disease (COPD)'
#                 Associated Entity: 'cigarette smoking'
#                 Selected Relationship: 'Has Causative Agent'

#                 2. Base Entity: 'atrial fibrillation'
#                 Associated Entity: 'left atrial appendage
#                 Selected Relationship: 'Finding site of'
#                 3 . Base Entity:diastolic phase,
#                 Associated Entity:=['longitudinal echocardiography', 'pre-discharge assessment', 'Follow-up 1 month']
#                 Selected Relationship:[]
#                 Now, apply the same logic to the following:
#                 Base Entity: {base_entity}
#                 Associated Entities: {secondary_entity}
#                 **Relationship Options:**: {', '.join([rel.lower() for rel in relations])}
#                 """
#         system = "You are a helpful assistant with expertise in the biomedical domain."
#         final_prompt = ChatPromptTemplate.from_messages([("system", system), ("human", base_prompt)])
#         chain = final_prompt | active_model
#         result = chain.invoke({"base_entity": base_entity, "secondary_entity": secondary_entity, "relations": relations}).content
#         print(f"extract_ir result={result.strip()}")
#         extracted_relations.append({
#             "subject": base_entity,
#             "predicate": result.strip(),
#             "object": secondary_entity
#         })
#     return extracted_relations


def extract_ir(base_entity, associated_entities, active_model):
    """relation between main concept and context terms (off unless CDE_RELATIONS=1)"""
    if os.getenv("CDE_RELATIONS", "0").strip() not in ("1", "true", "yes"):
        return None
    if (
        base_entity is None
        or associated_entities is None
        or len(associated_entities) == 0
    ):
        return None
    relations = [
    # Measurement/Observation
    "has unit", "unit of",
    "has measured component", "measured component of",
    "has scale type",

    # Attribute/Modifier
    "is attribute of", "has modifier",
    "has type", "type of",
    "has severity", "severity of",
    "has category", "is category of",

    # Categorical/Context
    "has finding context", "finding context of",
    "has procedure context", "procedure context of",
    "has temporal context", "temporal context of",

    # Drug/Procedure
    "has dosage", "dosage of",
    "has frequency", "frequency of",
    "has route of administration", "route of administration of",
    "has procedure device", "procedure device of",

    # Reason/Cause/Etiology
    "has reason", "is reason for",
    "has cause", "is cause of",
    "has etiology", "etiology of",

    # Associated/Linked
    "has associated finding", "finding associated with",
    "has associated morphology", "associated morphology of",

    # Outcome/Event
    "has complication", "complication of",
    "has outcome", "outcome of",

    # Temporal
    "has time aspect", "time aspect of",
    "has onset time", "onset time of",
    "has duration", "duration of",
    "has time to event", "time to event of",

    # Hierarchy
    "has occurrence", "occurrence of"
]
    # print(
    #     f"extract_ir base_entity={base_entity}, associated_entities={associated_entities}"
    # )
    # Refined prompt with examples
    base_prompt = f"""

    Given the **Base Entity** (primary concept) and **Associated Entities** (secondary concepts), select the most appropriate relationship from the provided options.

        **Instructions:**
        - The relationship should describe how the **Base Entity** relates **to** the **Associated Entity**. The relationship should be unidirectional.
        - Review the Base Entity and each Associated Entity.
        - Use the examples below to guide your selection.
        - Choose the relationship that best fits the direction from Base Entity to Associated Entity.
        - Return only one relationship name as a string.
        - Do not include any explanations or additional text. Do not use external resources.

        **Examples:**
            1. Base Entity: 'heart failure'
            Associated Entity: ['ischemic infarct']
            Selected Relationship: 'Has associated finding'
            2. Base Entity: 'gender'
            Associated Entity: ['male', 'female']
            Selected Relationship: 'Has Category'

            2. Base Entity: 'diabetes mellitus'
            Associated Entity: ['insulin']
            Selected Relationship: 'Has associated finding'

            Now, apply the same logic to the following:
            Base Entity: {base_entity}
            Associated Entities: {associated_entities}
            **Relationship Options:**: {', '.join([rel.lower() for rel in relations])}
            """

    system = "You are a helpful assistant with expertise in the biomedical domain."
    final_prompt = ChatPromptTemplate.from_messages(
        [("system", system), ("human", base_prompt)]
    )
    chain = final_prompt | active_model
    result = chain.invoke(
        {
            "base_entity": base_entity,
            "associated_entities": associated_entities,
            "relations": relations,
        }
    ).content

    # print(f"extract_ir result={result.strip()}")
    return result.strip().lower()


class CustomHandler(BaseCallbackHandler):
    def on_llm_start(
        self, serialized: Dict[str, Any], prompts: List[str], **kwargs: Any
    ) -> Any:
        formatted_prompts = "\n".join(prompts)
        print(f"Prompt:\n{formatted_prompts}")


# chat_history = []
# from langchain_core.messages import HumanMessage


def get_labels(query: List[QueryDecomposedModel]):
    labels_list = []
    for q in query:
        if q.full_query:
            labels_list.append(q.full_query)
    return labels_list


# def extract_information_for_grouped_queries(
#     query: List[QueryDecomposedModel], model_name=LLM_ID, prompt=None
# ):
#     if query:
#         # global chat_history
#         try:
#             active_model = LLMManager.get_instance(model=model_name)
#             mapping_for_domain, _, _ = load_mapping(MAPPING_FILE, "all")
#             if mapping_for_domain is None:
#                 logger.error("Failed to load mapping for domain", exc_info=True)
#                 return None
#             examples = mapping_for_domain["examples"]

#             labels_list = get_labels(query)
#             if len(labels_list) == 0:
#                 print("No labels found")
#                 return None
#             select_examples = get_relevant_examples(
#                 labels_list[0], "extract_information", examples, topk=5, min_score=0.6
#             )
#             if select_examples is None:
#                 logger.error("No relevant examples found", exc_info=True)
#                 select_examples = []
#             few_shot_prompt = FewShotChatMessagePromptTemplate(
#                 examples=select_examples,
#                 example_prompt=ChatPromptTemplate.from_messages(
#                     [("human", "{input}"), ("ai", "{output}")]
#                 ),
#                 input_variables=["input"],
#             )
#             if prompt:
#                 base_prompt = prompt
#             else:
#                 base_prompt = f"""Role: You are a helpful assistant with expertise in data science and the biomedical domain.
#                 ***Task Description:
#                     - Extract information from the provided list of medical query which includes the base entity, associated entities, categories, unit of measurement and visit information. This information will be used to link the medical query to standard medical terminologies.
#                 ** perform the following actions in order to identify relevant information from each medical query in the list:
#                     -Rewrite medical query in english language to ensure all terms are expanded to their full forms. Always translate all non-english terms to english.
#                     -Identify if there are any acronyms and abbreviations in given medical query and expand them.
#                     -Before breaking down the query, assess whether it contains more than one clinical concept.
#                     **Extract Domain: Determine the most appropriate domain from list of following domains: [Condition, Anatomic Site, Body Structure, Measurement, Procedure, Drug, Device, Unit,  Visit,  Death,  Demographics, Family History, Life Style, History of Events].
#                     **Extract Entities:
#                         - Base Entity: The primary concept mentioned in the medical query. It represents the key medical or clinical element being measured, observed, or evaluated.
#                         - Associated Entities: Extract list of associated entities like time points, anatomical locations, related procedures, or clinical events that clarify the base entity's context within the query. Don't mention entities not given in the query.
#                     **Extract Unit: Unit of measurement associated if mentioned.
#                     **Extract categories:
#                        - If mentioned, provide list of categories associated with the base entity. categories values are qualifiers that provide outcome context.
#                 **Considerations::
#                     -Don't consider categorical values as context. Assume they are categorical values.
#                     -Don't Perform an unnecessary expansion of the query to divide into base entity and associated entities.
#                     -Don't add additional unit of measurement if not mentioned in the query.
#                     - All visit started from 1 and onwards should be considered as follow-up visits.
#                     - Before breaking down the query, assess whether it contains more than one clinical concept.
#                 ** Check Examples: If examples are provided, Please use them to guide your extraction. If no examples or relevant examples are provided, generate new examples to aid the extraction process.
#                 **Desired format: Return List of Dictionaries with the following fields: 'domain', 'base_entity', 'additional_entities', 'categories' and 'unit'. I repeat, Return List of Dictionaries with the following fields: 'domain', 'base_entity', 'additional_entities', 'categories' and 'unit'. Do not add any preamble or explanations.
#                 medical query: {input}
#                 Output:
#                 """
#             final_prompt = (
#                 SystemMessagePromptTemplate.from_template(base_prompt)
#                 + few_shot_prompt
#                 + HumanMessagePromptTemplate.from_template("{input}")
#             )

#             formatted_messages = final_prompt.format_messages(
#                 input="Your input text here"
#             )

#             # Extract text content from each formatted message
#             prompt_text = "\n".join([message.content for message in formatted_messages])
#             # count token from final prompt
#             # token_count = count_tokens(prompt_text)

#             # logger.info(f"Token count for extract_information={token_count}")
#             chain = final_prompt | active_model

#             start_time = time.time()
#             result = chain.invoke({"input": query})
#             print(f"Time taken for extract information={time.time()-start_time}")
#             answer_list = []
#             if not isinstance(result, list):
#                 if isinstance(result, str):
#                     result = fixing_parser.parse(result)
#                 else:
#                     result = fixing_parser.parse(result.content)
#             for query_obj, res in zip(query, result):
#                 if not isinstance(res, dict):
#                     try:
#                         print("res=", res)
#                         res = fixing_parser.parse(res)
#                         if res is None:
#                             answer_list.append(None)
#                         elif isinstance(res, dict):
#                             res = sanitize_keys(res)
#                             res = validate_result(res)
#                             rel = extract_ir(
#                                 base_entity=res.get("base_entity", None),
#                                 associated_entities=res.get("additional_entities", [])
#                                 or res.get("categories", []),
#                                 active_model=active_model,
#                             )
#                             res["rel"] = rel
#                             res["base_entity"] = res.get("base_entity", None)
#                             res["full_query"] = query_obj.full_query
#                             res["name"] = query_obj.name
#                             res["original_label"] = query_obj.original_label
                            
#                             print(f"extract_information result={res}")
#                             answer_list.append(QueryDecomposedModel(**res))

#                     except ValidationError as e:
#                         logger.info(f"Validation Error: {e}")
#                         answer_list.append(None)
#                 else:
#                     res = sanitize_keys(res)
#                     res = validate_result(res)
#                     # chat_history.extend([HumanMessage(content=f"query:{query}, output:{result}")])
#                     rel = extract_ir(
#                         res.get("base_entity", None),
#                         res.get("additional_entities", []),
#                         active_model=active_model,
#                     )
#                     res["name"] = query_obj.name
#                     res["original_label"] = query_obj.original_label
#                     res["rel"] = rel
#                     res["full_query"] = query_obj.full_query
#                     print(f"extract_information result={res}")
#                     answer_list.append(QueryDecomposedModel(**res))
#             return answer_list
#         except Exception as e:
#             logger.info(f"Error in prompt:{e}", exc_info=True)
#             return None
#     else:
#         print("No query found")
#         return None


def decomposition_text(text: str, name: str = None, keep_case: bool = False) -> str:
    """same text format for the query and the few-shot example inputs; keep_case for the text sent to the LLM"""
    t = " ".join(str(text or "").split())
    if name and t.lower().startswith(str(name).lower() + ":"):
        t = t[len(str(name)) + 1:]
    t = re.sub(r"\s*,\s*(data type|formula|categorical values|unit|visit):\s*", lambda m: f", {m.group(1).lower()}: ", t, flags=re.I)

    def labels_only(m):
        items = [i.split("=", 1)[1] if "=" in i else i for i in m.group(2).split("|")]
        return m.group(1) + "|".join(" ".join(i.split()) for i in items if i.strip())

    t = re.sub(r"(categorical values: )([^,]*)", labels_only, t, flags=re.I)
    t = re.sub(r"(unit: )\(([^)]*)\)", r"\1\2", t, flags=re.I)
    t = t.strip()
    if keep_case:
        return t
    # everything in lower case except the unit, whose case carries meaning (mU = milliunit, MU = megaunit)
    m = re.search(r", unit: (.*?)(?=, (?:visit|formula|data type|categorical values): |$)", t)
    low = t.lower()
    return low[:m.start(1)] + m.group(1) + low[m.end(1):] if m else low


def source_spelling(value, *sources):
    """value as it is written in the source text, ignoring case"""
    v = str(value or "").strip()
    for text in sources:
        m = re.search(re.escape(v), str(text or ""), flags=re.I) if v else None
        if m:
            return m.group(0)
    return None


def apply_case(result, query):
    """lower case all text fields, keep the unit as written in the dictionary"""
    low = lambda v: v.strip().lower() if isinstance(v, str) else v
    for k in ("domain", "base_entity", "visit"):
        if k in result:
            result[k] = low(result[k])
    for k in ("additional_entities", "categories"):
        if isinstance(result.get(k), list):
            result[k] = [low(x) for x in result[k]]
    if isinstance(result.get("unit"), str) and result["unit"].strip():
        result["unit"] = (source_spelling(result["unit"], getattr(query, "unit", None), getattr(query, "full_query", None))
                          or result["unit"].strip())
    return result


def decomposition_examples():
    """few-shot examples for decomposition and the key of their index"""
    if DECOMPOSITION_EXAMPLES and os.path.exists(DECOMPOSITION_EXAMPLES):
        with open(DECOMPOSITION_EXAMPLES, encoding="utf-8") as f:
            data = json.load(f)
        return [{"input": e["input"], "output": e["output"]} for e in data["examples"]], "extract_information_v3"
    mapping_for_domain, _, _ = load_mapping(MAPPING_FILE, "all")
    return (mapping_for_domain or {}).get("examples", []), "extract_information_v2"


MEMORY_MIN_SIMILARITY = 0.82  # cosine (BioLORD); same item from another study ~0.84-0.88, related ones <0.80
MEMORY_EXAMPLES = 2


def _memory_answer(example):
    try:
        return str(json.loads(example["output"]).get("base_entity", "")).strip().lower()
    except Exception:
        return ""


def _shares_word(text, answer):
    """true if the answer shares a word with the text"""
    words = {w[:5] for w in re.findall(r"[a-z]{4,}", str(text).lower())}
    return any(w[:5] in words for w in re.findall(r"[a-z]{4,}", str(answer).lower()))


def memory_examples(query_text):
    """earlier mappings of nearly the same variable (max MEMORY_EXAMPLES)"""
    if os.getenv("CDE_MEMORY_EXAMPLES", "1").strip() in ("0", "false", "no"):
        return []
    mapping_for_domain, _, _ = load_mapping(MAPPING_FILE, "all")
    old = (mapping_for_domain or {}).get("examples", [])
    if not old:
        return []
    examples = [{**e, "input": decomposition_text(e["input"])} for e in old]
    selector = ExampleSelectorManager.get_example_selector("extract_information_memory", examples, k=MEMORY_EXAMPLES)
    hits = selector.vectorstore.similarity_search_with_score(query_text, k=MEMORY_EXAMPLES * 2)
    # normalised embeddings, squared L2 distance -> cosine similarity
    near = [{"input": d.metadata["input"], "output": d.metadata["output"]}
            for d, dist in hits if 1 - float(dist) / 2 >= MEMORY_MIN_SIMILARITY]
    # earlier mappings contain errors (e.g. "beta-blocker medication" -> "lipid modifying agents"):
    # keep one only when its answer shares a word with the variable or two earlier mappings agree
    answers = [_memory_answer(e) for e in near]
    near = [e for e, a in zip(near, answers) if _shares_word(query_text, a) or answers.count(a) > 1]
    near = _distinct_examples(near, MEMORY_EXAMPLES)
    metrics.count("examples.memory", len(near))
    return near


def _distinct_examples(examples, n):
    """keep at most n examples, one per main entity"""
    out, seen = [], set()
    for e in examples:
        try:
            key = str(json.loads(e["output"]).get("base_entity", "")).strip().lower()
        except Exception:
            key = e["input"]
        if key in seen:
            continue
        seen.add(key)
        out.append(e)
        if len(out) == n:
            break
    return out


# LOINC property of a lab result, from its unit: the property is stated by the unit, never guessed
_MOLAR = re.compile(r"mol", re.I)
_MASS = re.compile(r"^\s*(k|m|µ|μ|u|mc|n|p)?g\s*/", re.I)
_LOINC_PROPERTY = re.compile(r"\[(mass|moles)/volume\]", re.I)


def align_property_with_unit(base_entity, unit):
    """make the lab property agree with the unit (mass vs moles)"""
    if not isinstance(base_entity, str) or not isinstance(unit, str):
        return base_entity
    stated = "moles" if _MOLAR.search(unit) else "mass" if _MASS.search(unit) else None
    m = _LOINC_PROPERTY.search(base_entity)
    if not stated or not m or m.group(1).lower() == stated:
        return base_entity
    metrics.count("decomposition.property_from_unit")
    return base_entity[:m.start()] + f"[{stated}/volume]" + base_entity[m.end():]


_KEYS = r"domain|base_entity|additional_entities|categories|unit|visit"
# a repeated key ('"base_entity": "base_entity": "beta blocking agents"') is skipped, not read as the value
_FIELD = re.compile(r'"(domain|base_entity|unit|visit)"\s*:\s*(?:"(?:' + _KEYS + r')"\s*:\s*)*"([^"]*)"')
# a list ends at "]" or, when left unclosed, where the next key starts (lookahead: that key is read too)
_LIST_FIELD = re.compile(r'"(additional_entities|categories)"\s*:\s*(?:"(?:' + _KEYS + r')"\s*:\s*)*\[([^\]]*?)(?=\]|,\s*"\w+"\s*:)')


def salvage_fields(text):
    """read the fields of a broken json answer one by one"""
    if not isinstance(text, str):
        return None
    out = {"domain": None, "base_entity": None, "additional_entities": None, "categories": None,
           "unit": None, "visit": None}
    for k, v in _FIELD.findall(text):
        if out[k] is None:
            out[k] = v
    for k, v in _LIST_FIELD.findall(text):
        # split on quotes, so an item whose closing quote is missing ('"new onset, ') is kept
        items = [x.strip(" ,") for x in v.split('"') if x.strip(" ,")]
        out[k] = items or None
    if not out["base_entity"]:
        return None
    metrics.count("decomposition.salvaged_json")
    return out


def parse_decomposition(raw, model_name=LLM_ID):
    """decomposition json from the LLM answer, also when the json is broken"""
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except (TypeError, ValueError):
        pass
    try:  # local repair only: the LLM-based fixer would be a second model call per row
        repaired = json_repair.loads(raw)
    except Exception:
        repaired = None
    repaired = repaired if isinstance(repaired, dict) else {}
    salvaged = salvage_fields(raw) or {}
    if salvaged:
        metrics.count("decomposition.fields_from_text")
    for k in ("additional_entities", "categories"):  # repaired lists can swallow the keys that follow
        if isinstance(repaired.get(k), list):
            repaired[k] = [x for x in repaired[k] if isinstance(x, str) and '":' not in x and "':" not in x] or None
    repaired = {k: v for k, v in repaired.items() if re.fullmatch(r"\w+", str(k))}  # drop keys made of stray text
    merged = {**repaired, **{k: v for k, v in salvaged.items() if v is not None}}
    return merged if isinstance(merged.get("base_entity"), str) and merged["base_entity"].strip() else None


def readable_decomposition(raw):
    """true if the answer has a main entity"""
    if not isinstance(raw, str):
        return False
    try:
        return parse_decomposition(raw) is not None
    except Exception:
        return False


def extract_information(query: QueryDecomposedModel, model_name=LLM_ID, prompt=None):
    if query:
        # global chat_history
        try:
            # logger.info(f"Extracting information for query: {query.full_query}")
            active_model = LLMManager.get_instance(model=model_name)
            raw_examples, selector_key = decomposition_examples()
            if not raw_examples:
                logger.error("No decomposition examples found")
                return None
            # examples and query in the same text format (decomposition_text)
            examples = [{**e, "input": decomposition_text(e["input"])} for e in raw_examples]
            query_text = decomposition_text(query.full_query, query.name)  # to find examples
            written_text = decomposition_text(query.full_query, query.name, keep_case=True)
            logger.info(f"examples length={len(examples)} ({selector_key})")
            with metrics.timed("examples.select"):
                select_examples = get_relevant_examples(
                    query_text, selector_key, examples, topk=10, min_score=0.6
                )
            # curated examples teach the method; near-identical earlier mappings (memory) go last,
            # closest to the query
            memory = memory_examples(query_text) if selector_key == "extract_information_v3" else []
            select_examples = _distinct_examples(select_examples or [], 5 - len(memory)) + memory
            if not select_examples:
                logger.error("No relevant examples found")
            few_shot_prompt = FewShotChatMessagePromptTemplate(
                examples=select_examples,
                example_prompt=ChatPromptTemplate.from_messages(
                    [("human", "{input}"), ("ai", "{output}")]
                ),
                input_variables=["input"],
            )
            if prompt:
                base_prompt = prompt
            else:
                # base_prompt = f"""
                # **Task Description**:
                # Extract information from the provided medical query, including the base entity, associated entities, categories, and unit of measurement. This information will be used to link the medical query to standard medical terminologies.
                # **Instructions**:
                # 1. **Preprocessing**:
                # - Rewrite the medical query in English, ensuring all terms are expanded to their full forms.
                # - Translate all non-English terms to English.
                # - Identify and expand any acronyms or abbreviations in the medical query.
                # - Before breaking down the query, assess whether it contains more than one clinical concept.

                # 2. **Extraction**:
                # - **Domain**: Determine the most appropriate OHDSI OMOP domain from the following list:
                #     - [Condition, Anatomic Site, Body Structure, Measurement, Procedure, Drug, Device, Unit, Visit, Death, Demographics, Family History, Lifestyle, History of Events].
                # - **Entities**:
                #     - **Base Entity**: The primary concept mentioned in the medical query, representing the key medical or clinical element being measured, observed, or evaluated.
                #     - **Associated Entities**: List associated entities such as time points, anatomical locations, related procedures, or clinical events that provide context to the base entity.
                # - **Unit**: Specify the unit of measurement associated with the base entity, if mentioned.
                # - **Categories**: Provide a list of categories associated with the base entity, if mentioned. Categories are qualifiers that provide outcome context.
                # 3. **Considerations**:
                # - Do not consider categorical values as context; assume they are categorical values.
                # - Do not perform unnecessary expansion of the query when dividing it into base entity and associated entities.
                # - Do not add a unit of measurement if it is not mentioned in the query.
                # - All visits starting from 1 onwards should be considered as follow-up visits.

                # 4. **Examples**:
                # - If examples are provided, use them to guide your extraction.
                # - If no relevant examples are provided, generate new examples to aid the extraction process.
                # **Output Format**:
                # Provide the output in JSON format with the following fields:
                # - `domain`
                # - `base_entity`
                # - `additional_entities`
                # - `categories`
                # - `unit`
                # Do not include any preamble or explanations.
                # ---
                # **Medical Query**: {input}
                # """
                # base_prompt_v1 = f"""Role: You are a helpful assistant with expertise in data science and the biomedical domain.
                # ***Task Description:
                #     - Extract information from the provided medical query which includes the base entity, associated entities, categories, and unit of measurement. This information will be used to link the medical query to standard medical terminologies.
                # **Perform the following actions in order to identify relevant information:
                #     -Rewrite the medical query in english language to ensure all terms are expanded to their full forms. Always translate all non-english terms to english.
                #     -Identify if there are any acronyms and abbreviations in given medical query and expand them.
                #     -Before breaking down the query, assess whether it contains more than one clinical concept.
                #     **Extract Domain**: Determine the most appropriate category from list of following domains: [condition_occurrence, drug_exposure, measurement, procedure_occurrence, device_exposure, visit, person, drug_era, device_era, condition_era].
                #     **Extract Entities**:
                #         - Base Entity: The primary concept mentioned in the medical query. It represents the key medical or clinical element being measured, observed, or evaluated.
                #         - Associated Entities: Extract list of associated entities like time points, anatomical locations, related procedures, or clinical events that clarify the base entity's context within the query. Don't mention entities not given in the query.
                #     **Extract Unit**: Unit of measurement associated if mentioned.
                #     **Extract categories**:
                #        - If mentioned, provide list of categories associated with the base entity. categories values are qualifiers that provide outcome context.
                # **Considerations::
                #     -Don't consider categorical values as context. Assume they are categorical values.
                #     -Don't Perform an unnecessary expansion of the query to divide into base entity and associated entities.
                #     -Don't add additional unit of measurement if not mentioned in the query.
                #     - All visit started from 1 and onwards should be considered as follow-up visits.
                #     - Before breaking down the query, assess whether it contains more than one clinical concept.
                # ** Check Examples: If examples are provided, Please use them to guide your extraction.
                # **Desired format: Provide the output in JSON format with the following fields: 'domain', 'base_entity', 'additional_entities', 'categories' and 'unit'. I repeat, provide the output in JSON format with the following fields: 'domain', 'base_entity', 'additional_entities', 'categories' and 'unit'.Do not add any preamble or explanations.
                # medical query: {input}
                # Output:
                # """
                
                base_prompt = """You convert one variable of a clinical study data dictionary into JSON. The JSON is
                    used to search standard vocabularies (SNOMED, LOINC, RxNorm, ATC), so extract what the variable says;
                    do not guess a vocabulary name the text does not support. Follow the pattern of the examples; if an
                    example conflicts with these rules, follow the rules.

                    Fields:
                    - domain: the OMOP domain of the whole variable, one of: [__DOMAIN_LIST__]
                    - base_entity: the clinical concept the variable records, in English:
                        * abbreviations and acronyms written out ("hs-crp" -> "high sensitivity c-reactive protein")
                        * everyday, descriptive or non-English wording replaced by the clinical term with the same meaning
                            ("shortness of breath" -> "dyspnea", "get up at night to urinate" -> "nocturia", "Morbus Crohn" -> "Crohn's disease")
                        * Keep the meaning exactly: never more general or more specific.
                    - additional_entities: other context in the label (history of, adverse event, date, duration, dose, laterality (left, right, bilateral), frequency
                    body site, method, time window, reference range) or null.
                    - categories: the category labels as listed (codes removed), with abbreviations and labels that mean nothing
                    on their own written out in the context of the variable ("HFpEF" -> "heart failure with preserved ejection
                    fraction"; "I" for a Killip class variable -> "killip class i"). Never change the meaning of a category. Null when
                    the variable has no categories.
                    - data type (input only): the value type from the dictionary (numeric, categorical, date, text). A date variable
                    records when something happened: base_entity is that event or concept and the date goes to
                    additional_entities as one of: "date of diagnosis", "date of procedure", "date of event", "date of admission",
                    "date of discharge", "date of death", "date of visit"; a duration until an event is "time to event"
                    (administrative dates keep the whole phrase). A text variable may hold free text
                    with no clinical concept. If the type contradicts the unit or the categories, trust those.
                    - unit: the unit as stated in the unit field or in the label ("(mmol/L)", "[uM]"); null when not stated,
                    never guessed.
                    - visit: the visit if stated in the visit field or in the label, else null. Baseline visits -> "baseline time"; a follow-up visit with a time ->
                    "follow-up <number> <months or years, as written>" ("visit4/3months" -> "follow-up 3 months",
                    "visit 3/1 year" -> "follow-up 1 year"); a follow-up visit without a time -> "follow-up"; other visit
                    names ("end of study") as written. Several visits: all of them, joined by "|" ("baseline time|follow-up").

                    base_entity by kind of variable:
                    - Lab test WITH a unit: "<analyte> [<property>] in <specimen>". The property comes from the unit only:
                    mass unit (g, mg, µg, ng, pg per volume) -> [mass/volume]; molar unit (mol, mmol, µmol, nmol, pmol)
                    -> [moles/volume]; U/L for an enzyme -> [enzymatic activity/volume]; kU/L, IU/L, mU/L for a hormone or
                    antibody -> [units/volume]; cell counts (10^9/L, and g/l or t/l when used for cells) -> [#/volume].
                    Specimen: as stated in the label (urine, blood, serum, plasma); otherwise serum or plasma (blood counts: blood).
                    Add a method ("by automated count") only when the label states it; an abbreviation counts as stated
                    ("hs-crp" -> "... by high sensitivity method"). Other units also give the property:
                    % -> a fraction ("hematocrit (%)" -> "hematocrit [volume fraction] of blood"); a ratio unit (mg/mmol,
                    kg/m2) -> [ratio] ("body mass index [ratio]"); a rate (mL/min/1.73m2, mm/h) -> the rate.
                    - Lab test WITHOUT a unit, or a "... unit" variable: the plain analyte name (e.g. "potassium").
                    - Vital sign, body, imaging, ECG or device measure: the measure's name ("left ventricular ejection
                    fraction", "carotid intima-media thickness"); the method (echocardiography, MRI, DXA, CGM) goes to additional_entities.
                    - Condition, symptom or history: the condition. Keep qualifiers that define it ("chest pain on exertion",
                    "nocturnal cough", "type 2 diabetes mellitus"). "history of X" (also "ever", "have you ever had X") -> base_entity X with "history of" in
                    additional_entities; "family history of X" -> base_entity "family history of X".
                    - Drug: a single drug by its generic name; a drug class by its class name (e.g. "ace inhibitors"). Dose, timing and
                    "active substance" go to additional_entities.
                    - Procedure or device: the procedure or device.
                    - Event or outcome (adverse event, hospitalization, death, endpoint): the event itself
                    ("supraventricular tachycardia", "stroke", "hospital admission"); what is recorded about it (adverse event,
                    date, time to event, number of, duration, severity, adjudicated) goes to additional_entities. A composite
                    endpoint ("X or Y") -> "composite endpoint" with each component in additional_entities.
                    - Questionnaire item: the standard wording of the item when you know the item (SF-36, PHQ-9, KCCQ ...),
                    otherwise the item text as written; prefixed with the instrument when known ("sf-36: ..."). Never replace
                    it with a summary word ("fatigue") or with a different item.
                    - Questionnaire score: instrument and scale ("kccq clinical summary score").
                    - Administrative date or age (visit, birth, follow-up, consent): the whole phrase ("date of visit").

                    A condition the variable depends on ("(if infusion therapy=yes)") goes to additional_entities as the concept ("infusion therapy").
                    Never put the visit, the unit or study codes ("1.", "f2", "v3") in base_entity.
                    Never replace a concept with a more general or a more specific one (do not add "acute", a type or a site
                    the label does not state).

                    Output strict JSON with keys in this order:
                    {{"domain": "", "base_entity": "", "additional_entities": null, "categories": null, "unit": null, "visit": null}}
                    """
            base_prompt = base_prompt.replace("__DOMAIN_LIST__", ", ".join(OMOP_DOMAINS))
            final_prompt = (
                SystemMessagePromptTemplate.from_template(base_prompt)
                + few_shot_prompt
                + HumanMessagePromptTemplate.from_template("{input}")
            )

            formatted_messages = final_prompt.format_messages(
                input="Your input text here"
            )

            # Extract text content from each formatted message
            prompt_text = "\n".join([message.content for message in formatted_messages])
            prompt_text = prompt_text.replace("`", "")
            # count token from final prompt
            # token_count = count_tokens(prompt_text)
            logger.info(f"Prompt text={prompt_text}")
            # logger.info(f"Token count for extract_information={token_count}")
            chain = final_prompt | active_model

            for attempt in range(2):  # one retry when the answer is cut off or unreadable
                start_time = time.time()
                metrics.count("llm.api_calls")
                if attempt:
                    metrics.count("decomposition.retry")
                with metrics.timed("llm.decomposition"):
                    # send the plain query text (same format as the few-shot examples), not the
                    # object dump: that dump pre-filled base_entity with the raw label, which the
                    # model then copied
                    result = chain.invoke({"input": with_study_context(written_text)})
                logger.info(f"Time taken for extract information={time.time()-start_time} for result={result}")
                if isinstance(result, dict) or readable_decomposition(getattr(result, "content", None)):
                    break
                logger.info(f"Decomposition answer unreadable (attempt {attempt + 1}): {getattr(result, 'content', '')[:200]!r}")
            if not isinstance(result, dict):
                try:
                    raw = result.content
                    result = parse_decomposition(raw, model_name)
                    if not isinstance(result, dict):
                        return None
                    result = sanitize_keys(result)
                    result = validate_result(result)
                    result = apply_case(result, query)
                    try:
                        rel = extract_ir(
                            base_entity=result.get("base_entity", None),
                            associated_entities=result.get("additional_entities", [])
                            or result.get("categories", []),
                            active_model=active_model,
                        )
                    except Exception as e:
                        logger.info(f"extract_ir skipped: {e}")
                        rel = None
                    result["rel"] = rel
                    result["full_query"] = query.full_query
                    result["name"] = query.name
                    result["original_label"] = query.original_label
                    # print(f"extract_information result={result}")

                    return QueryDecomposedModel(**result)

                except ValidationError as e:
                    logger.info(f"Validation Error: {e}")
                    result = None
            else:
                result = sanitize_keys(result)
                result = validate_result(result)
                result = apply_case(result, query)
                # chat_history.extend([HumanMessage(content=f"query:{query}, output:{result}")])
                rel = extract_ir(
                    result.get("base_entity", None),
                    result.get("additional_entities", []),
                    active_model=active_model,
                )
                result["name"] = query.name
                result["original_label"] = query.original_label
                result["rel"] = rel
                result["full_query"] = query.full_query
                # print(f"extract_information result={result}")
                return QueryDecomposedModel(**result)
        except Exception as e:
            logger.info(f"Error in prompt:{e}", exc_info=True)
            return None
    else:
        return None


def normalize_domain(domain):
    """Map an extracted domain onto OMOP_DOMAINS (aliases, list output, casing)."""
    if isinstance(domain, (list, tuple)):
        domain = domain[0] if domain else None
    if not isinstance(domain, str) or not domain.strip():
        return domain
    key = domain.strip().lower()
    key = DOMAIN_ALIASES.get(key, key)
    if key not in OMOP_DOMAINS:
        logger.warning(f"Extracted domain '{domain}' is not an allowed OMOP domain")
    return key


def validate_result(result: Dict) -> Dict:
    if "domain" in result:
        result["domain"] = normalize_domain(result["domain"])
    if isinstance(result.get("additional_entities"), str):
        result["additional_entities"] = [result["additional_entities"]]
    if isinstance(result.get("additional_entities"), dict):
        result["additional_entities"] = result["additional_entities"].values()
    if isinstance(result.get("categories"), str):
        result["categories"] = [result["categories"]]
    if isinstance(result.get("categories"), dict):
        result["categories"] = result["categories"].values()
    if result.get("unit") == "":
        result["unit"] = None
    if isinstance(result.get("unit", None), list):
        if len(result["unit"]) > 0:
            result["unit"] = result["unit"][0]
    if isinstance(result.get("visit"), str):
        result["visit"] = result["visit"].strip()
    result["base_entity"] = align_property_with_unit(result.get("base_entity"), result.get("unit"))
    return result


_CHECK_PARTS = (("variable concept", "Variable Concept Name", "Variable Concept Code"),
                ("context concepts", "Additional Context Concept Name", "Additional Context Concept Code"),
                ("category concepts", "Categorical Values Concept Name", "Categorical Values Concept Code"),
                ("unit concept", "Unit Concept Name", "Unit Concept Code"),
                ("visit concept", "Visit Concept Name", "Visit Concept Code"))


def mapping_text(variable_object: Dict) -> str:
    """mapped concepts of one row as short lines"""
    lines = []
    for part, name_key, code_key in _CHECK_PARTS:
        name, code = variable_object.get(name_key), variable_object.get(code_key)
        if name in (None, "", "na") or (isinstance(name, float) and name != name):
            lines.append(f"- {part}: none")
        else:
            lines.append(f"- {part}: {name}" + (f" ({code})" if code not in (None, "", "na") else ""))
    return "\n".join(lines)


def evaluate_final_mapping(variable_object: Dict, llm_id: str = "llama3.1", source: str = None):
    """second model checks the finished mapping, text goes to the Reasoning column"""
    active_model = LLMManager.get_instance(model=llm_id)
    human_template = """Task: review an automatic mapping of one data-dictionary variable to OMOP concepts.
The mapping may be wrong: do not assume it is correct, and judge it only by what the variable states.

Variable as written in the dictionary:
{{source}}

Mapping:
{{mapping}}

Check each part against the variable:
1. Variable concept: does it mean the same as the label? Compare what is measured or recorded, specimen or body
   site, method, position or time, and the kind of concept (measurement, condition, drug, procedure, questionnaire
   item). Say when it is broader, narrower or a different thing.
2. Context concepts: is each one stated in the variable and not already part of the variable concept?
3. Category concepts: does each one mean the same as its category, in the same order? Is a category without a
   concept?
4. Unit concept: is it the stated unit (same quantity and scale)?
   A LOINC name states its property in brackets ([Moles/volume], [Mass/volume], [Molar ratio], [Enzymatic
   activity/volume]): any unit of that property at any scale fits it (nmol/l and mmol/l both fit Moles/volume).
5. Visit concept: does it match the visit or time point stated?
A part the variable states that has no concept (none) is also a problem; a part it does not state is not.

Output: one short line per problem, starting with the part, e.g.
variable concept: the label says lying, the concept is systolic blood pressure without position
If nothing is wrong write: no problems found
Last line: **Final classification:** correct | partially correct | incorrect
(correct = no problems; partially correct = the variable concept is right but another part has a problem;
incorrect = the variable concept is wrong or missing). No preamble.
"""
    system = "You are an expert in clinical data standardisation and OMOP vocabularies who checks mappings critically."
    prompt = ChatPromptTemplate.from_messages(
        [("system", system), ("human", human_template)], template_format="mustache"
    )
    if not source:
        source = f"label: {variable_object.get('VARIABLE LABEL', '')}"
    chain = prompt | active_model
    metrics.count("llm.api_calls")
    with metrics.timed("llm.final_evaluation"):
        result = chain.invoke({"source": source, "mapping": mapping_text(variable_object)}).content
    return result


# Earlier self-check prompt (told the model to take the codes as correct, so it confirmed almost every mapping):
# def evaluate_final_mapping(variable_object: Dict, llm_id: str = "llama3.1"):
#     active_model = LLMManager.get_instance(model=llm_id)
#     human_template = f""" Task: Given the variable object as input, assess the mapping accuracy. Use the provided codes and names as correct and do not infer or substitute alternate codes. Additionally, provide an evaluation:
#         - Output "correct" if all codes and domains match input fields.
#         - Output "partially correct" only if some fields are missing.
#         - Do not replace or question provided LOINC/OMOP codes unless they are obviously invalid.
#     **Final Classification: Choose one of the following final classifications and return it on a new line:
#             - correct
#             - partially correct
#             - incorrect
#     Variable : {variable_object}
#     Don't add preamble or additional information. Focus on evaluating the correctness of the mapping codes.
#     """
#     system = "You are a helpful assistant with expertise in clinical data standardization and harmonization."
#     prompt = ChatPromptTemplate.from_messages(
#         [("system", system), ("human", selection_output_format(human_template))], template_format="mustache"
#     )
#
#     # formatted_messages = prompt.format_messages(variable_object="Your input text here")
#
#     # The above code is using the `format` method on a string variable `prompt` to insert a value into
#     # the string. The value being inserted is "Your input text here" assigned to the `variable_object`
#     # placeholder in the string.
#     # Extract text content from each formatted message
#     # prompt_text = "\n".join([message.content for message in formatted_messages])
#     # count token from final prompt
#     # token_count = count_tokens(prompt_text)
#
#     # logger.info(f"Token count for evaluate_final_mapping={token_count}")
#
#     chain = prompt | active_model
#     metrics.count("llm.api_calls")
#     with metrics.timed("llm.final_evaluation"):
#         result = chain.invoke({"variable_object": variable_object}).content
#     return result


def generate_information_triples(query, active_model):
    try:
        print(f"generate_information_triples for query={query}")
        human_template = f"""Task Description:
                - Given the query,extract list of triples.
                - Each triple should consist of the following components: 'subject', 'predicate', and 'object'. The 'subject' should be the main entity, the 'predicate' should be the relationship, and the 'object' should be the associated entity.
            ** Perform the following actions in order to generate RDF triples:
                - Determine the domain of the medical query from given OHDSI OMOP standards domain list [condition, anatomic site, body structure, measurement, procedure, drug, device, unit, visit, death, demographics, family history, life style, adverse event or history of event].
                - Determine the base entity from the medical query.
                - Find additional context that aids in understanding the base entity and infer relationships between them.
                - If unit of measurement is provided, include it in the triple with the appropriate relationship to the base entity.
                - If status values are provided, include them in the triple with the appropriate relationship to the base entity.
            ** Desired Format: Only Return the output in List of dictionaries format with the following fields: 'subject', 'predicate', and 'object'. Don't add any preamble or explanations.
            Input: {input}
            """
        system = "You are a helpful assistant with expertise in semantic web and biomedical domain."
        prompt = ChatPromptTemplate.from_messages(
            [("system", system), ("human", selection_output_format(human_template))], template_format="mustache"
        )
        chain = prompt | active_model
        chain_results = chain.invoke({"input": query}).content
        # rate_limit_check()
        print(f"triple_results={chain_results}")
        save_triples_to_txt(
            query,
            chain_results,
            "data/output/gissi_llama_triples.txt",
        )
    except Exception as e:
        logger.info(f"Error loading LLM: {e}")


def save_triples_to_txt(query, triples, output_file):
    # check if file exists
    if not os.path.exists(output_file):
        # create file
        with open(output_file, "w") as f:
            f.write("query\tsubject\tpredicate\tobject\n")
    with open(output_file, "a") as f:
        for triple in triples:
            f.write(
                f"{query}\t{triple['subject']}\t{triple['predicate']}\t{triple['object']}\n"
            )



# Instructions for the selection step: a small model judges retrieved candidates for one variable.
SELECTION_INSTRUCTIONS = """You select standard vocabulary concepts for one variable of a clinical study data dictionary.
Judge each candidate concept against what the variable means, using the query and, when given, the variable
metadata (label, domain, unit, categories, visit): is it the same concept, a broader one, a narrower one,
a different concept that only shares words, or unrelated? Use the unit and the specimen to decide between
otherwise similar laboratory concepts. Never give the top grade to a candidate that only shares words, and
do not force a match when no candidate has the variable's meaning.
Respond only in the JSON format requested."""


def selection_explanations():
    """whether the selection step asks for explanations (CDE_SELECTION_EXPLANATION)"""
    return os.getenv("CDE_SELECTION_EXPLANATION", "0").strip().lower() in ("1", "true", "yes", "on")


_EXPLANATION_EDITS = [  # (with explanations, without)
    ("- Give a short, specific explanation for each score.\n", ""),
    ("each with 'answer', 'score', and 'explanation'", "each with 'answer' and 'score' only"),
    ('each containing the keys "answer", "relationship", and "explanation"',
     'each containing only the keys "answer" and "relationship"'),
    ("-- Provide a brief justification for your categorization, focusing on the term's relevance, closeness in "
     "meaning, and specificity.", "--"),
]


def selection_output_format(template):
    """The selection prompt with or without per-candidate explanations (selection_explanations)."""
    if selection_explanations():
        return template
    for with_, without in _EXPLANATION_EDITS:
        template = template.replace(with_, without)
    return template


def generate_link_prediction_prompt(query, documents, domain=None, in_context=True):
    logger.info("generate link prediction prompt")
    if in_context:
        _, _, link_prediction_examples = load_mapping(MAPPING_FILE, "all")
        if link_prediction_examples is None:
            logger.error("No link prediction examples found")
        logger.info(
            f"{len(link_prediction_examples)}:link prediction examples loaded"
        )
        examples = get_relevant_examples(
            query, "link_prediction", link_prediction_examples, topk=3, min_score=0.6
        )
        # examples = [] 
        human_template = """
         Objective:
            Determine the relationship between a given medical query and each candidate term. Your goal is to reassess and potentially adjust the existing rankings by categorizing each candidate term based on its relationship to the query.
         
        Instructions:
            - Focus on the main query. 
            - Given Context should ONLY increase a candidate’s score if the original query meaning is ambiguous or can be influenced by context.
            -- Categorization Criteria:
                * Exact Match: the same concept as the query, keeping every qualifier.
                * Synonym: the same concept, phrased differently.
                * Highly Relevant: a broader concept (correct but less specific than the query).
                * Partially Relevant: a narrower concept (adds detail the query does not state).
                * Not Relevant: a different concept that only shares words (family vs own history, another
                  specimen, another questionnaire item, the question instead of its answer), or unrelated.
            -- Provide a brief justification for your categorization, focusing on the term's relevance, closeness in meaning, and specificity.Don't classify a term higher than it deserves simply because no perfect match exists.
            
        Examples:
            If provided and relevant, use examples to guide your categorization.
        Output Format:
            Provide your response as a list of dictionaries, each containing the keys "answer", "relationship", and "explanation". Do not include any additional comments or preamble.
            
        Candidate Terms: {documents}
            
        Medical Query: {query}
        """
        system = SELECTION_INSTRUCTIONS
        # each example is {"input": ..., "output": ...} as built by load_mapping
        example_prompt = ChatPromptTemplate.from_messages(
            [("human", "{input}"), ("ai", "{output}")]
        )
        few_shot_prompt = FewShotChatMessagePromptTemplate(
            example_prompt=example_prompt, examples=examples
        )
        final_prompt = (
            SystemMessagePromptTemplate.from_template(system)
            + few_shot_prompt
            + HumanMessagePromptTemplate.from_template(selection_output_format(human_template))
        )

        # logger.info(f"final_prompt={final_prompt}")

    else:
        human_template = """
        Objective:
            Determine the relationship between a given medical query and each candidate term. Your goal is to reassess and potentially adjust the existing rankings by categorizing each candidate term based on its relationship to the query.
         
        Instructions:
            - Focus on the main query. 
            - Given Context should ONLY increase a candidate’s score if the original query meaning is ambiguous or can be influenced by context.
            -- Categorization Criteria:
                * Exact Match: the same concept as the query, keeping every qualifier.
                * Synonym: the same concept, phrased differently.
                * Highly Relevant: a broader concept (correct but less specific than the query).
                * Partially Relevant: a narrower concept (adds detail the query does not state).
                * Not Relevant: a different concept that only shares words (family vs own history, another
                  specimen, another questionnaire item, the question instead of its answer), or unrelated.
            -- Provide a brief justification for your categorization, focusing on the term's relevance, closeness in meaning, and specificity.Don't classify a term higher than it deserves simply because no perfect match exists.
        
        Output Format:
            Provide your response as a list of dictionaries, each containing the keys "answer", "relationship", and "explanation". Do not include any additional comments or preamble.
            
        Candidate Terms: {documents}
            
        Medical Query: {query}
        """
        system = SELECTION_INSTRUCTIONS
        final_prompt = ChatPromptTemplate.from_messages(
            [("system", system), ("human", selection_output_format(human_template))]
        )

    formatted_messages = final_prompt.format_messages(query=query, documents=documents)

    # Extract text content from each formatted message
    prompt_text = "\n".join([message.content for message in formatted_messages])
    # count token from final prompt
    # token_count = count_tokens(prompt_text)
    # if in_context:
    #     logger.info(
    #         f"Token count for generate_link_prediction_prompt with ICL={token_count}"
    #     )
    # else:
    #     logger.info(
    #         f"Token count for generate_link_prediction_prompt without ICL={token_count}"
    #     )
        # logger.info(f"final_prompt={final_prompt}")
    return final_prompt


def generate_ranking_prompt(query, domain=None, in_context=True, documents=None):
    logger.info("generate ranking prompt")
    if in_context:
        _, ranking_examples, _ = load_mapping(MAPPING_FILE, domain="all")
        print(f"{len(ranking_examples)}:ranking examples loaded")
        examples = get_relevant_examples(
            query, "ranking", ranking_examples, topk=3, min_score=0.6
        )
        # examples= []
        # logger.info(f"selected_examples for Ranking Prediction={examples}")
        # human_template = """Objective: Rank candidate terms from the Standard Medical Terminologies/Vocabularies (SNOMED, LOINC, MeSH, ATC, UCUM, RxNorm, OMOP Extension) based on their relevance and closeness in meaning to a given medical query.
        #     **Instructions: Reassess and rank a list of candidate terms based on their relevance and closeness in meaning to a given medical query in a clinical context. Update the existing rankings if they are incorrect where:
        #         *10: The candidate term is an accurate and an exact match/synonym to the input.
        #         *0: The candidate term is completely irrelevant to the query.
        #     **Scoring Guidance: Focus on the following aspects to determine the relevance of the candidate terms:
        #         *Exact Match: Does the term precisely match or act as a synonym for the intended concept in the query? If yes, score closer to 10.
        #         *Specificity: If the candidate terms are more specific than the query, determine which term adds relevant detail without deviating from the concept. Prioritize relevance to the core meaning of the query.
        #         *General Relevance: If the candidate terms are broad or generic, identify which term still captures the main idea or essence of the query. Consider how well it fits in a clinical context, without being overly broad or irrelevant.
        #     **Examples: if provided Follow the examples to understand how to rank candidate terms based on their relevance to the query.
        #     **Desired format: Your response should be a list of dictionaries, each containing the keys "answer", "score", and "explanation". I repeat, provide the output in list of dictionaries format with the following fields: 'answer', 'score', and 'explanation'.
        #     Begin your response with the '[' and include no extra comments or information. 
        #     Candidate Terms: {documents}
        #     Input: {query}
        #     Ranked answers:
        #     """
        human_template = """
                Objective: 
                You are a helpful assistant for medical terminology harmonization. Your job is to rank candidate terms for how well they match the MAIN QUERY. Context is provided only to clarify ambiguous queries.

                Instructions:
                - Focus on the main query.
                - Context should ONLY increase a candidate’s score if the original query meaning is ambiguous or can be influenced by context.
                - Assign each candidate a score:
                  10 = the same concept (or a synonym), keeping every qualifier of the query;
                  7 = a broader concept (correct but less specific);
                  5 = a narrower concept (adds detail the query does not state);
                  1-2 = a different concept that shares words (family vs own history, another specimen,
                        another questionnaire item, the question instead of its answer, another unit);
                  0 = unrelated.
                - Give 10 only to a candidate with the same meaning; when none has it, no candidate gets 10.
                - Penalize candidates that match only context, unless context is essential for meaning.
                - Give a short, specific explanation for each score.

                Output Format:
                Provide a list of dictionaries in JSON Format, each with 'answer', 'score', and 'explanation'. Start your response with '[' and do not include any extra commentary.

                Example: 
                If provided, utilize the examples to understand how to rank candidate terms based on their relevance to the query.


                Input: {query}
                Candidate terms: {documents}

                Rank the candidates:


        """
        system = SELECTION_INSTRUCTIONS
        # each example is {"input": ..., "output": ...} as built by load_mapping
        example_prompt = ChatPromptTemplate.from_messages(
            [("human", "{input}"), ("ai", "{output}")]
        )
        few_shot_prompt = FewShotChatMessagePromptTemplate(
            example_prompt=example_prompt,
            examples=examples,
            # partial_variables={"format_instructions":format_instructions},
        )
        final_prompt = (
            SystemMessagePromptTemplate.from_template(system)
            + few_shot_prompt
            + HumanMessagePromptTemplate.from_template(selection_output_format(human_template))
        )

        # logger.info(f"final_prompt={final_prompt}")

    else:
        # human_template = """Objective: Rank candidate terms based on their relevance and closeness in meaning to a given query.
        #     Instructions: For each given candidate term, please evaluate its relevance and closeness in contextual meaning to the given query on a scale from 0 to 10 where,
        #         -10 indicates that system answer is an accurate and an exact match(synonym) to the input.
        #         -0: The term is completely irrelevant to the query.
        #     Provide a brief justification for each score, explaining why the assigned score was chosen. Avoid assigning higher scores simply because no perfect match exists.
        #     Your response should strictly adhere to a valid JSON schema as a list of dictionaries, each containing the keys "answer", "score", and "explanation". 
        #     Begin your response with the word '[' and include no extra comments or information.
        #     Input: {query}
        #     Candidate Terms: {documents}
        #     Ranked answers:
        #     """
        # system = "You are a helpful assistant expert in medical domain and designed to output JSON"
        
        human_template = """
                Objective: 
                You are a helpful assistant for medical terminology harmonization. Your job is to rank candidate terms for how well they match the MAIN QUERY. Context is provided only to clarify ambiguous queries.

                Instructions:
                - Focus on the main query.
                - Context should ONLY increase a candidate’s score if the original query meaning is ambiguous or can be influenced by context.
                - Assign each candidate a score:
                  10 = the same concept (or a synonym), keeping every qualifier of the query;
                  7 = a broader concept (correct but less specific);
                  5 = a narrower concept (adds detail the query does not state);
                  1-2 = a different concept that shares words (family vs own history, another specimen,
                        another questionnaire item, the question instead of its answer, another unit);
                  0 = unrelated.
                - Give 10 only to a candidate with the same meaning; when none has it, no candidate gets 10.
                - Penalize candidates that match only context, unless context is essential for meaning.
                - Give a short, specific explanation for each score.

                Output Format:
                Provide a list of dictionaries in JSON, each with 'answer', 'score', and 'explanation'. Start your response with '[' and do not include any extra commentary.

                Input: {query}
                Candidate terms: {documents}

                Rank the candidates:


        """
        system = SELECTION_INSTRUCTIONS

        final_prompt = ChatPromptTemplate.from_messages(
            [("system", system), ("human", selection_output_format(human_template))]
        )
        #  print(f"template={template_.format_messages()}")

    # formatted_messages = final_prompt.format_messages(query=query, documents=documents)

    # Extract text content from each formatted message
    # prompt_text = "\n".join([message.content for message in formatted_messages])
    # count token from final prompt
    # token_count = count_tokens(prompt_text)
    # if in_context:
    #     logger.info(f"Token count for generate_ranking_prompt with ICL={token_count}")
    # else:
    #     logger.info(
    #         f"Token count for generate_ranking_prompt without ICL={token_count}"
        
    return final_prompt


# def adjust_percentile(scores, base_percentile=75):
#     score_skewness = skew(scores)
#     if score_skewness > 1:  # highly skewed distribution
#         adjusted_percentile = base_percentile - 3  # lower the percentile slightly
#     elif score_skewness < -1:  # highly negatively skewed
#         adjusted_percentile = base_percentile + 3  # increase the percentile slightly
#     else:
#         adjusted_percentile = base_percentile
#     return np.percentile(scores, adjusted_percentile)

# def calculate_dynamic_threshold(scores, base_threshold, exact_match_found):
#     if not scores:
#         return 0.0

#     max_score = max(scores) if scores else 1
#     if max_score == 0:
#         # Handle the case where all scores are zero
#         # Possibly return a zero threshold or a decision that no candidates are valid
#         # logger.info("All scores are zero, returning zero threshold")
#         return 0.0
#     normalized_scores = [score / max_score for score in scores]
#     # Use a higher base threshold if an exact match is found
#     if exact_match_found:
#         base_threshold = max(base_threshold, 8)  # Example value, adjust as needed
#     belief_threshold = adjust_percentile(normalized_scores)
#     return max(belief_threshold, base_threshold / max_score)  # Adjust base_threshold similarly


def accept_threshold():
    """share of the best grade a candidate needs to be accepted (CDE_ACCEPT_THRESHOLD)"""
    try:
        return float(os.getenv("CDE_ACCEPT_THRESHOLD", "0.8"))
    except ValueError:
        return 0.8


def align_answers(results, documents):
    """match LLM answers to the candidate text when written slightly differently"""
    norm = lambda t: " ".join(re.findall(r"[a-z0-9]+", str(t or "").lower()))  # noqa: E731
    bare = lambda t: re.sub(r"\s*\[[^\]]*\]\s*$", "", str(t))  # noqa: E731
    out = []
    for res in results or []:
        if isinstance(res, dict) and res.get("answer") not in documents:
            a = norm(res.get("answer"))
            fits = [d for d in documents if norm(d) == a] or [d for d in documents if norm(bare(d)) == a]
            if len(fits) == 1:
                res = {**res, "answer": fits[0]}
        out.append(res)
    return out


def disambiguate_same_names(docs):
    """same-named candidates get their code and parent added, ATC groups the two classes above them"""
    norm = lambda t: " ".join(re.findall(r"[a-z0-9]+", str(t or "").lower()))  # noqa: E731
    groups = defaultdict(set)
    for d in docs:
        groups[norm(d.metadata.get("label"))].add(str(d.metadata.get("sid")))
    shared = {k for k, ids in groups.items() if len(ids) > 1}
    is_atc = lambda d: str(d.metadata.get("vocab", "")).lower() == "atc"  # noqa: E731
    if not shared and not any(is_atc(d) for d in docs):
        return docs
    try:
        from . import vocab_graph
        graph = vocab_graph.get_graph()
    except Exception:
        graph = None
    for d in docs:
        same_name = norm(d.metadata.get("label")) in shared
        if not same_name and not is_atc(d):
            continue
        parts = [f"{str(d.metadata.get('vocab', '')).upper()} {d.metadata.get('scode', '')}".strip()] if same_name else []
        try:
            cid = int(str(d.metadata.get("sid")).split(".")[0])
            above = []
            while (graph is not None and len(above) < (2 if is_atc(d) else 1) and cid in graph
                   and (parents := graph.parents(cid))):
                cid = parents[0]
                above.append(graph.name(cid))
            if above:
                parts.append(f"under: {' < '.join(above)}")
        except (TypeError, ValueError):
            pass
        if parts:
            d.metadata["display"] = f"{d.metadata.get('label')} [{'; '.join(p for p in parts if p)}]"
    if shared:
        metrics.count("selection.same_name_disambiguated")
    return docs


GOOD_SCORE = 7  # "broader but correct" on the scale of the ranking prompt


def calculate_belief_scores(ranking_scores, base_threshold, exact_match_found):
    belief_scores = defaultdict(list)
    # logger.info(f"Ranking Scores")
    scores = [int(res.get("score", 0)) for res in ranking_scores]
    # logger.info(f"Ranking Score={ranking_scores}")
    if not scores:
        return None
    max_score = max(scores)
    if max_score == 0:
        print("all zeros")
        return None  # All scores are zero, indicating no suitable matches, return None
    for res in ranking_scores:
        score = int(res.get("score", 0))
        answer = res["answer"]
        belief_scores[answer].append(score)

    # Calculate average score for each document and determine belief score
    logger.info(f"selection raw scores (max {max(scores)}): "
                f"{ {a: [int(x) for x in v] for a, v in belief_scores.items()} }")
    final_belief_scores = {}
    for answer, score_list in belief_scores.items():
        avg_score = sum(score_list) / len(score_list)
        normalized_score = avg_score / max(scores)  # Normalize the score
        final_belief_scores[answer] = (
            normalized_score if normalized_score >= base_threshold else 0
        )

    # a good best candidate is kept, also when a worse one got a single higher score
    averages = {a: sum(s) / len(s) for a, s in belief_scores.items()}
    best = max(averages, key=averages.get)
    if averages[best] >= GOOD_SCORE:
        final_belief_scores[best] = max(final_belief_scores[best], base_threshold)
    # logger.info(f"Belief Scores={final_belief_scores}")
    return final_belief_scores


def create_overlapping_segments(documents, overlap=2):
    segments = []
    # Calculate the number of segments dynamically
    if len(documents) > 5:
        num_segments = max(2, len(documents) // 10)  # Adjust this formula as needed
        step_size = len(documents) // num_segments
        for i in range(0, len(documents) - step_size + 1, step_size - overlap):
            segments.append(documents[i : i + step_size])
        # Ensure the last segment reaches the end of the documents
        if segments and segments[-1][-1] != documents[-1]:
            segments.append(documents[-step_size:])
    else:
        segments = [documents]  # No need for splitting if there are fewer documents
    return segments


def get_llm_results_with_overlap(
    prompt, query, documents, max_retries=2, llm=None, llm_name="llama3.1"
):
    if len(documents) >= 5:
        overlapping_segments = create_overlapping_segments(documents, overlap=2)
    else:
        overlapping_segments = [documents]

    start_times = time.time()

    def process_half(doc_half, half_name):
        attempt = 0
        while attempt <= max_retries:
            logger.info(f"Attempt {attempt} to invoke {llm_name} ")
            try:
                chain = prompt | llm

                # config={'callbacks': [ConsoleCallbackHandler()]}) for verbose
                results = chain.invoke({"query": query, "documents": documents})
                results = results.content
                # print(f"llm results={results}")
                if results is None:
                    logger.info("Received None result, retrying...")
                    attempt += 1
                    continue
                elif isinstance(results, list) and all(
                    isinstance(item, dict) for item in results
                ):
                    return results
                elif isinstance(results, str):
                    fixed_results = as_dict_list(fix_json_quotes(results))
                    if fixed_results:
                        return fixed_results
                    else:
                        try:
                            results = as_dict_list(parse_json_output(results, llm_name))
                            if results:
                                return results
                            else:
                                logger.info(("failed to parse results"))
                                attempt += 1
                        except Exception as e:  # Broad exception handling for any error from fixing_parser
                            logger.info(f"Error in fixing_parser: {e}", exc_info=True)
                            # time.sleep(0.00005)
                            attempt += 1
                            continue  # Retry if fixing_parser parsing fails

                # logger.info(f"Results \n{results} are not in the expected format after attempts to parse, retrying...")
                else:
                    logger.info(f"error in result {type(results)}")
                    attempt += 1

            except ValidationError as e:
                logger.info(f"Validation Error: {e}")
                attempt += 1
                continue  # Retry on validation errors

            except Exception as e:
                logger.info(f"LLM Unexpected Error: {e}")
                attempt += 1
                if attempt > max_retries:
                    logger.info(
                        "Max retries reached without a valid response, returning None"
                    )
                    return None

    results = []
    for index, segment in enumerate(overlapping_segments):
        result = process_half(segment, f"segment_{index}")
        if result:
            results.extend(result)

    end_time = time.time()
    logger.info(f"Total processing time: {end_time - start_times} seconds")
    return results


RELATIONSHIP_SCORES = {
    "synonym": 10,
    "exact match": 10,
    "highly relevant": 8,
    "partially relevant": 6,
    "not relevant": 0,
}


def structured_selection(llm_name):
    """whether the selection calls send a json schema (CDE_STRUCTURED_SELECTION, LiteLLM models only)"""
    on = os.getenv("CDE_STRUCTURED_SELECTION", "1").strip().lower() in ("1", "true", "yes", "on")
    return on and str(llm_name).startswith("litellm/")


def selection_schema(kind, documents):
    """response_format for a selection call: one item per candidate, score or relationship"""
    props = {"answer": {"type": "string", "enum": list(documents)}}
    if kind == "relationship":
        props["relationship"] = {"type": "string", "enum": list(RELATIONSHIP_SCORES)}
    else:
        props["score"] = {"type": "integer", "minimum": 0, "maximum": 10}
    required = list(props)
    if selection_explanations():
        props["explanation"] = {"type": "string"}
    schema = {"type": "array", "minItems": 1,
              "items": {"type": "object", "properties": props, "required": required, "additionalProperties": False}}
    return {"type": "json_schema", "json_schema": {"name": f"selection_{kind}", "schema": schema, "strict": True}}


def _answer_text(answer):
    """answer as text, also when the model nests it in a dict or a one item list"""
    if isinstance(answer, list) and len(answer) == 1:
        answer = answer[0]
    if isinstance(answer, dict):
        texts = [v for v in answer.values() if isinstance(v, str) and v.strip()]
        answer = answer.get("answer") if isinstance(answer.get("answer"), str) else (texts[0] if len(texts) == 1 else None)
    return answer if isinstance(answer, str) and answer.strip() else None


def _score_value(score):
    """score as int 0-10, None when it is not a number"""
    if isinstance(score, bool):
        return None
    if isinstance(score, (int, float)):
        value = score
    else:
        m = re.match(r"\s*(\d+(?:\.\d+)?)", str(score or ""))
        if not m:
            return None
        value = float(m.group(1))
    return min(10, max(0, int(round(value))))


def clean_selection(results, kind):
    """keep the usable items of a selection answer, drop the ones that cannot be fixed"""
    out = []
    for item in results or []:
        if not isinstance(item, dict):
            continue
        answer = _answer_text(item.get("answer"))
        if answer is None:
            continue
        fixed = {**item, "answer": answer}
        if kind == "relationship":
            rel = str(item.get("relationship") or "").strip().lower()
            if rel not in RELATIONSHIP_SCORES:
                continue
            fixed["relationship"] = rel
        else:
            score = _score_value(item.get("score"))
            if score is None:
                continue
            fixed["score"] = score
        out.append(fixed)
    dropped = len(results or []) - len(out)
    if dropped:
        metrics.count("selection.items_dropped", dropped)
        logger.info(f"selection: dropped {dropped} malformed item(s) of {len(results)}")
    return out


def parse_selection(results, llm_name):
    """selection answer as a list of dicts, None when it cannot be parsed"""
    if isinstance(results, list):
        return [r for r in results if isinstance(r, dict)] or None
    if not isinstance(results, str):
        return None
    try:
        parsed = json.loads(results)
        if isinstance(parsed, dict):
            parsed = [parsed]
        if isinstance(parsed, list):
            return [r for r in parsed if isinstance(r, dict)] or None
    except (ValueError, TypeError):
        pass
    return as_dict_list(fix_json_quotes(results)) or as_dict_list(parse_json_output(results, llm_name))


def get_llm_results(
    prompt, query, documents, max_retries=2, llm=None, llm_name="llama3.1", kind=None
):
    """one selection call; kind "score" or "relationship" turns on the schema and the item check"""
    use_schema = bool(kind) and structured_selection(llm_name)
    attempt = 0
    results = None
    start_times = time.time()
    while attempt <= max_retries:
        logger.info(f"Attempt {attempt} to invoke {llm_name} ")
        try:
            model = llm.bind(response_format=selection_schema(kind, documents)) if use_schema else llm
            metrics.count("llm.api_calls")
            if attempt:
                metrics.count("llm.retries")
            raw = (prompt | model).invoke({"query": query, "documents": documents}).content
            parsed = parse_selection(raw, llm_name)
            if parsed and kind:
                parsed = clean_selection(parsed, kind)
            if parsed:
                results = parsed
                break
            logger.info("no valid items in the selection answer, retrying...")
        except ValidationError as e:
            logger.info(f"Validation Error: {e}")
        except Exception as e:
            logger.info(f"LLM Unexpected Error: {e}")
            if use_schema and type(e).__name__ == "BadRequestError":
                use_schema = False
                metrics.count("selection.schema_refused")
        attempt += 1
    if results is None:
        logger.info("Max retries reached without a valid response, returning None")
    logger.info(f"Total processing time: {time.time() - start_times} seconds")
    return results


def candidate_key(doc) -> str:
    """Concept identity used for voting: concept id (sid), else vocab:code, else label."""
    metadata = doc.metadata
    if metadata.get("sid") not in (None, ""):
        return str(metadata["sid"])
    if metadata.get("scode"):
        return f"{metadata.get('vocab')}:{metadata['scode']}"
    return create_document_string(doc)


@lru_cache(maxsize=1)
def _consensus_reliability() -> Dict[str, float]:
    return consensus.load_reliability(CONSENSUS_RELIABILITY_FILE)


def _log_consensus_ballots(query, domain, candidates, ballots) -> None:
    if not CONSENSUS_LOG_FILE:
        return
    try:
        os.makedirs(os.path.dirname(CONSENSUS_LOG_FILE) or ".", exist_ok=True)
        with open(CONSENSUS_LOG_FILE, "a") as file:
            file.write(
                json.dumps(
                    {
                        "query": query,
                        "domain": domain,
                        "candidates": candidates,
                        "ballots": [ballot.to_dict() for ballot in ballots],
                    }
                )
                + "\n"
            )
    except OSError as e:
        logger.warning(f"Could not log consensus ballots: {e}")


def consensus_rank(
    query,
    top_candidates,
    llm_names,
    domain=None,
    in_context=True,
    n_samples=CONSENSUS_SAMPLES,
):
    """rank candidates with several LLMs (rag.consensus), returns (docs, accepted)"""
    key_docs = {}
    candidates = []
    for doc in top_candidates:
        key = candidate_key(doc)
        candidates.append((key, create_document_string(doc)))
        key_docs.setdefault(key, doc)
    keys = list(key_docs)
    if not keys:
        return [], False
    label_index = consensus.build_label_index(candidates)
    documents = list(dict.fromkeys(label for _, label in candidates))
    ranking_prompt = generate_ranking_prompt(
        query=query, domain=domain, in_context=in_context, documents=documents
    )
    link_prediction_prompt = generate_link_prediction_prompt(
        query, documents, domain=domain, in_context=in_context
    )

    ballots = [consensus.signal_ballot("lexical", consensus.lexical_scores(query, candidates))]
    retrieval_scores = {}
    for doc in top_candidates:
        score = doc.metadata.get("score")
        if isinstance(score, (int, float)):
            key = candidate_key(doc)
            retrieval_scores[key] = max(retrieval_scores.get(key, 0.0), float(score))
    if retrieval_scores:
        ballots.append(consensus.signal_ballot("retrieval", retrieval_scores))

    for llm_name in llm_names:
        model = LLMManager.get_instance(llm_name)
        if model is None:
            logger.warning(f"Consensus: LLM '{llm_name}' is not available; skipped")
            continue
        for sample in range(n_samples):
            shuffled = list(documents)
            if sample:
                random.Random(f"{query}|{sample}").shuffle(shuffled)
            for prompt, to_ballot in (
                (ranking_prompt, consensus.ballot_from_ranking),
                (link_prediction_prompt, consensus.ballot_from_link_prediction),
            ):
                with metrics.timed("llm.consensus"):
                    results = get_llm_results(
                        prompt=prompt, query=query, documents=shuffled, llm=model, llm_name=llm_name
                    )
                ballot = to_ballot(llm_name, results, label_index)
                # a failed call is not a "none of these" vote
                if ballot.answered:
                    ballots.append(ballot)

    result = consensus.aggregate(
        ballots,
        keys,
        reliability=_consensus_reliability(),
        accept_threshold=CONSENSUS_ACCEPT_THRESHOLD,
        min_agreement=CONSENSUS_MIN_AGREEMENT,
    )
    _log_consensus_ballots(query, domain, candidates, ballots)
    logger.info(
        f"Consensus for {query}: decision={result.decision} confidence={result.confidence:.3f} "
        f"agreement={result.agreement:.2f} none={result.null_probability:.2f} "
        f"weights={result.model_weights} ranking={result.ranking[:3]}"
    )
    if result.decision == "reject":
        return [], False
    ranked_docs = []
    for key, probability in result.ranking:
        doc = key_docs[key]
        doc.metadata["belief_score"] = probability
        doc.metadata["consensus_confidence"] = result.confidence
        doc.metadata["consensus_decision"] = result.decision
        ranked_docs.append(doc)
    return ranked_docs, result.decision == "accept"


def pass_to_chat_llm_chain(
    query,
    top_candidates,
    n_prompts=1,
    threshold=None,
    llm_name="llama",
    domain=None,
    prompt_stage: int = 2,
    in_context=True,
):
    # print(f"llm reranking for query={query} and top_candidates={top_candidates}")
    if threshold is None:
        threshold = accept_threshold()
    relationship_scores = RELATIONSHIP_SCORES
    # def calculate_final_score(doc,ranking_scores):
    #     try:
    #         normalized_label = create_document_string(doc)
    #         scores = [int(result['score']) for result in ranking_scores if normalize(result['answer']) == normalized_label]
    #         final_score = np.mean(scores) if scores else 0
    #         # logger.info(f"Final Score for {normalized_label}: {final_score}")
    #         return final_score
    #     except Exception as e:
    #         logger.info(f"Error in calculate_final_score: {e}")
    #         return 0
    logger.info(
        f"pass_to_chat_llm_chain for query={query} with top_candidates={top_candidates}"
    )
    if CONSENSUS_LLMS:
        # multi-LLM consensus replaces the single-LLM belief averaging below;
        # the LLMs come from param.CONSENSUS_LLMS (llm_name and threshold are not used)
        try:
            return consensus_rank(
                query, top_candidates, CONSENSUS_LLMS, domain=domain, in_context=in_context
            )
        except Exception as e:
            logger.error(f"Error in consensus ranking: {e}", exc_info=True)
            return [], False
    try:
        try:
            model = LLMManager.get_instance(llm_name)
        except Exception as e:
            logger.info(f"Error loading LLM: {e}")
        # _, ranking_examples = load_mapping(MAPPING_FILE, None)
        disambiguate_same_names(top_candidates)
        seen = set()
        documents = []
        exact_match_found_classification = False
        exact_match_found_rank = False
        for doc in top_candidates:
            doc_str = create_document_string(doc)
            if doc_str not in seen:
                seen.add(doc_str)
                documents.append(doc_str)
        ranking_scores = []
        link_predictions_results = []

        for _ in range(n_prompts):  # Assume n_prompts is 3
            ranking_prompt = generate_ranking_prompt(
                query=query, domain=domain, in_context=in_context, documents=documents
            )
            metrics.seen("llm.ranking.query", f"{domain}|{query}")
            with metrics.timed("llm.ranking"):
                ranking_results = get_llm_results(
                    prompt=ranking_prompt,
                    query=query,
                    documents=documents,
                    llm=model,
                    llm_name=llm_name,
                    kind="score",
                )
            if ranking_results:
                ranking_scores.extend(ranking_results)
                for result in ranking_results:
                    if isinstance(result, dict) and int(result.get("score", 0)) == 10:
                        exact_match_found_rank = (
                            True if result["answer"] in documents else False
                        )
                        logger.info(
                            f"Exact match by score in Ranking: {result['answer']} = {exact_match_found_rank}. Does it exist in original documents={result['answer'] in documents}"
                        )
            link_predictions_results = []
            if prompt_stage == 2:
                link_prediction_prompt = generate_link_prediction_prompt(
                    query, documents, domain=domain, in_context=in_context
                )
                with metrics.timed("llm.link_prediction"):
                    lp_results = get_llm_results(
                        prompt=link_prediction_prompt,
                        query=query,
                        documents=documents,
                        llm=model,
                        llm_name=llm_name,
                        kind="relationship",
                    )
                if lp_results:
                    for res in lp_results:
                        if isinstance(res, dict):
                            res["score"] = relationship_scores.get(
                                res.get("relationship", "").strip().lower(), 0
                            )
                    link_predictions_results.extend(lp_results)
                    for res in lp_results:
                        if isinstance(res, dict) and (
                            res["relationship"] == "exact match"
                            or res["relationship"] == "synonym"
                        ):
                            exact_match_found_classification = True
                            # if res['answer'] not in documents:
                            logger.info(
                                f"Exact match found in Link Prediction: {res['answer']} = {exact_match_found_classification}. Does it exist in original documents={res['answer'] in documents}"
                            )
                    # print(f"{lp_results}")
        combined_scores = ranking_scores + link_predictions_results
        if isinstance(combined_scores, str):
            print(f"combined_scores={combined_scores}")
        exact_match_found = exact_match_found_rank and exact_match_found_classification
        print(f"exact_match_found={exact_match_found} in ranking={exact_match_found_rank} in classification={exact_match_found_classification}")
        combined_scores = align_answers(combined_scores, documents)
        avg_belief_scores = calculate_belief_scores(
            combined_scores, threshold, exact_match_found=exact_match_found
        )
        if avg_belief_scores is None:
            if ranking_scores or link_predictions_results:
                # scored and rejected, unlike a call without an answer
                for doc in top_candidates:
                    doc.metadata["belief_score"] = 0
            return [], False
        sorted_belief_scores = sorted(
            avg_belief_scores.items(), key=lambda item: item[1], reverse=True
        )
        sorted_belief_scores = dict(sorted_belief_scores)
        logger.info(f"belief_threshold={threshold}" 
                    f" belief_scores={sorted_belief_scores}")
        for doc in top_candidates:
            doc_string = create_document_string(doc)
            doc.metadata["belief_score"] = sorted_belief_scores.get(doc_string, 0)
        filtered_candidates = [
            doc
            for doc in top_candidates
            if sorted_belief_scores.get(create_document_string(doc), 0) >= threshold
        ]
        doc_string_to_doc = {create_document_string(doc): doc for doc in filtered_candidates}
        sorted_filtered_candidates = [
                doc_string_to_doc[doc_str]
                for doc_str, score in sorted_belief_scores.items()
                if score >= threshold and doc_str in doc_string_to_doc
            ]
        # sorted_filtered_candidates = sorted(
        #     filtered_candidates,
        #     key=lambda doc: doc.metadata["belief_score"],
        #     reverse=True,
        # )
        # print(
        #     f"filtered_candidates={[doc.metadata['label'] for doc in sorted_filtered_candidates]}"
        # )
        print(f"sorted_filtered_candidates={sorted_filtered_candidates}")
        return sorted_filtered_candidates, exact_match_found

    except Exception as e:
        logger.info(f"Error in multi stage llm ranking: {e}")
        return [], False


def get_json_output(input_text: str):
    llm = LLMManager.get_instance("gpt3.5")
    prompt = PromptTemplate(
        template=f"""
                    Convert the given input into a valid JSON format. The input provided is:
                    {input_text}
                    You should return a list of dictionaries where each dictionary includes 'answer' and 'score' keys.
                    Json Output:
                    """,
        input_variables=["input_text"],
    )
    chain = prompt | llm | JsonOutputParser()
    results = chain.invoke({"input_text": input_text})
    # rate_limit_check()
    # logger.info(f"json results={results}")
    return results


#   Task: Determine the relationship between a given medical query and candidate terms from standard medical terminologies aka. vocabularies (SNOMED, LOINC, MeSH, UCUM, ATC, RxNorm, OMOP Extension etc). You must determine relationship of each candidate term with given medical query in clinical/medical context.
#     ** Categorization Criteria:
#         Exact Match: The term is identical in meaning and context to the query.
#         Synonym: The term has the same meaning as the query but may be phrased differently.
#         Highly Relevant: The term is very closely related to the query but not synonymous.
#         Partially Relevant: The term is broadly related to the query but there are significant differences.
#         Not Relevant: The term has no significant relation to the query.

#     **Task Requirements: Answer following questions to determine the relationship between the medical query and candidate terms:
#             -Does the candidate term accurately represent the query with respect to its context?
#             -Is there any term that is an exact match to the query with respect to its context??
#             -If all terms are specific than the query, which one is the closest match with respect to its context??
#             -If all terms are broad or generic, which one is the most relevant to determine exact match with respect to its context??
#     Provide a brief justification for your categorization, focusing on relevance, closeness in meaning, and specificity in the context of the query.Do not assign higher scores just because there is not a perfect or accurate match.
#     Check Examples: If examples are provided and aligned with the current medical query, use them to guide your categorization. If they are provided but not aligned, create new relevant examples using the same format. If no examples are provided, generate new examples to illustrate how to categorize the relationships.
#     **Desired format: Your response should be a list of dictionaries, each containing the keys "answer", "relationship", and "explanation". I repeat, provide the output in list of dictionaries format with the following fields: 'answer', 'relationship', and 'explanation'.
#     Do not add any preamble or additional comments.
#     Medical Query: {query}
# Candidate Terms: {documents}


# def count_tokens(prompt_text: str, model_name: str = "gpt-3.5-turbo") -> int:
#     """
#     Count the number of tokens in the given prompt text for the specified model.

#     :param prompt_text: The text prompt for which to count tokens.
#     :param model_name: The name of the model (e.g., "gpt-3.5-turbo", "llama3.1").
#     :return: The total number of tokens in the prompt.
#     """
#     try:
#         # For models that work with tiktoken (like GPT)
#         encoding = tiktoken.encoding_for_model(model_name)
#         return len(encoding.encode(prompt_text))
#     except Exception as e:
#         print(f"tiktoken failed for model {model_name}: {e}")

#     try:
#         # For models like LLaMA that may use a different tokenizer
#         from transformers import LlamaTokenizer

#         tokenizer = LlamaTokenizer.from_pretrained(model_name)
#         return len(tokenizer.encode(prompt_text))
#     except Exception as e:
#         print(f"Hugging Face tokenizer failed for model {model_name}: {e}")

#     # Fallback if no tokenizer is available
#     print("Warning: Using a simple word count as a fallback method.")
#     return len(prompt_text.split())
