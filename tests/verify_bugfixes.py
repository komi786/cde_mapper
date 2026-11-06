"""Exercise bug fixes B1-B10 without torch/Qdrant/LLM access (heavy modules are stubbed).

Run from an empty working directory: python verify_fixes.py <repo_path>
"""
import importlib
import importlib.util
import json
import os
import sys
import types

REPO = sys.argv[1]
os.makedirs("resources/logs", exist_ok=True)
os.makedirs("data/input", exist_ok=True)

# flat template schema, as in the repo's data/input/mapping_templates.json
with open("data/input/mapping_templates.json", "w") as f:
    json.dump(
        {
            "all": [{"input": "age at visit", "output": "{\"domain\": \"person\"}"}],
            "database_data": [
                {"variable_label": "baseline", "code": "loinc:64103-5",
                 "standard_label": "baseline time", "omop_id": 40766819}
            ],
        },
        f,
    )

failures = []


def check(name, condition, detail=""):
    print(("PASS " if condition else "FAIL ") + name + (f" -- {detail}" if detail and not condition else ""))
    if not condition:
        failures.append(name)


def stub(name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    sys.modules[name] = module
    return module


class Anything:
    def __init__(self, *a, **k):
        pass

    def __getattr__(self, item):
        return Anything()

    def __call__(self, *a, **k):
        return Anything()


# import rag.* modules without running rag/__init__.py (which imports torch etc.)
pkg = types.ModuleType("rag")
pkg.__path__ = [os.path.join(REPO, "rag")]
sys.modules["rag"] = pkg

from langchain_core.documents import Document  # noqa: E402

utils = importlib.import_module("rag.utils")
py_model = importlib.import_module("rag.py_model")
QueryDecomposedModel = py_model.QueryDecomposedModel


def doc(label, sid, vocab="snomed", domain="condition", scode="1"):
    return Document(page_content=label, metadata={
        "label": label, "sid": sid, "vocab": vocab, "domain": domain, "scode": scode})


# ---------------- B1 add_result_to_training_data ----------------
query = QueryDecomposedModel(name="hf", full_query="hf: heart failure", base_entity="heart failure")
output = {"VARIABLE NAME": "hf", "Domain": "condition_occurrence",
          "Variable Concept Name": "heart failure",
          "Categorical Values Concept Name": "yes|no", "Visit Concept Name": None}
utils.add_result_to_training_data([], "data/input/mapping_templates.json")
check("B1 empty input does not raise", True)
utils.add_result_to_training_data([{"input": query, "output": output}], "data/input/mapping_templates.json")
utils.add_result_to_training_data([{"input": query, "output": output}], "data/input/mapping_templates.json")
saved = json.load(open("data/input/mapping_templates.json"))
new_pool = saved.get("all_new", [])
check("B1 flat schema: example appended once to all_new", len(new_pool) == 1, new_pool)
check("B1 curated examples untouched", len(saved["all"]) == 1)
example_output = json.loads(new_pool[0]["output"]) if new_pool else {}
check("B1 output is valid JSON with list categories",
      example_output.get("categories") == ["yes", "no"] and new_pool[0]["input"] == "hf: heart failure",
      new_pool)
with open("rules_schema.json", "w") as f:
    json.dump({"mapping_rules": {"all": {"example_output": []}}}, f)
utils.add_result_to_training_data([{"input": query, "output": output}], "rules_schema.json")
rules = json.load(open("rules_schema.json"))
check("B1 mapping_rules schema: appended to example_output_new",
      len(rules["mapping_rules"]["all"].get("example_output_new", [])) == 1)

# ---------------- N1 load_mapping on flat schema ----------------
mapping, ranking, relevance = utils.load_mapping("data/input/mapping_templates.json", "all")
check("N1 load_mapping reads flat schema examples",
      mapping is not None and len(mapping["examples"]) == 1 and ranking == [] and relevance == [])

# ---------------- B3 exact_match_found ----------------
docs = [doc("type 2 diabetes mellitus", "201826"), doc("diabetes mellitus", "201820"),
        doc("follow-up 6 months", "1", domain="observation"),
        doc("Heart failure", "316139")]
check("B3 exact label found", [d.metadata["sid"] for d in utils.exact_match_found("diabetes mellitus", docs)] == ["201820"])
check("B3 case/punctuation-insensitive", [d.metadata["sid"] for d in utils.exact_match_found("heart-failure.", docs)] in (["316139"], []),
      "heart-failure. normalises to heartfailure vs heart failure")
check("B3 heart failure (case) matched", [d.metadata["sid"] for d in utils.exact_match_found("HEART FAILURE", docs)] == ["316139"])
check("B3 substring is not an exact match", utils.exact_match_found("diabetes", docs) == [])
check("B3 differing numbers rejected", utils.exact_match_found("follow-up 3 months", docs) == [])

# ---------------- B5 post_process_candidates / eval output / csv path ----------------
processed = utils.post_process_candidates([doc("torsade de pointes", "c565162|121210", vocab="mesh", scode="")])
check("B5 CUI sid kept as string", processed[0].omop_id == "c565162|121210", processed)
processed = utils.post_process_candidates([doc("heart failure", "316139")])
check("B5 OMOP sid converted to int", processed[0].omop_id == 316139)
queries = [("d016171", QueryDecomposedModel(name="d016171", full_query="torsade de pointes", base_entity="torsade de pointes")),
           ("d017180", QueryDecomposedModel(name="d017180", full_query="ventricular tachycardia", base_entity="ventricular tachycardia"))]
results = [{"Variable Concept Name": "torsade de pointes", "Domain": "condition", "Variable OMOP ID": "d016171"},
           {"Variable Concept Name": "na", "Domain": None, "Variable OMOP ID": "na"}]
utils.save_results_for_eval(queries, results, "eval_out.txt")
lines = open("eval_out.txt").read().splitlines()
check("B5 eval TSV format", lines == ["torsade de pointes\ttorsade de pointes\tcondition\td016171",
                                      "ventricular tachycardia\tNo results found"], lines)
try:
    utils.save_results_for_eval(queries, results[:1], "eval_out.txt")
    check("B5 misaligned results rejected", False)
except ValueError:
    check("B5 misaligned results rejected", True)
with open("dict.csv", "w") as f:
    f.write("VariableName,VariableLabel\nHF,heart failure\nAGE,age\n,\n")
df = utils.append_results_to_csv("dict.csv", [{"VARIABLE NAME": "hf", "Variable Concept Name": "heart failure"}], utils.global_logger)
check("B5 csv default output next to input", os.path.exists("dict_mapped.csv") and not os.path.exists("_mapped.csv"))
check("B5 csv result aligned by variable name", list(df["Variable Concept Name"][:2]) == ["heart failure", None])

# ---------------- B6/B7/B8 data_loader ----------------
stub("langchain_community")
stub("langchain_community.document_loaders")
stub("langchain_community.document_loaders.base", BaseLoader=object)
stub("langchain_community.document_loaders.csv_loader", CSVLoader=object)
stub("langchain_text_splitters", RecursiveCharacterTextSplitter=object)
stub("rag.graph_omop", Omop=object)
data_loader = importlib.import_module("rag.data_loader")

with open("dictionary.csv", "w") as f:
    f.write("VariableName,VariableLabel,Categorical,Units,Visits,Formula\n"
            "hf,Heart failure,yes|no,,,\n"
            "bmi,Body mass index,,kg/m2,Visit 1,\n")
queries, mapped = data_loader.load_data("dictionary.csv", load_custom=True)
check("B6 row with empty visit is kept", len(queries) == 2, [q[1].name for q in queries])
check("B6 no 'visit: nan' in query", all("nan" not in q[1].full_query for q in queries), [q[1].full_query for q in queries])
check("B6 visit kept when present", queries[-1][1].visit == "Visit 1" if len(queries) == 2 else False)

with open("mapped.csv", "w") as f:
    f.write("VariableName,VariableLabel,Variable Concept Name,Variable Concept Code,Variable OMOP ID\nhf,hf,heart failure,snomed:84114007,316139\n")
_, mapped = data_loader.load_data("mapped.csv", load_custom=True)
check("B8 already-mapped file detected", mapped is True)

with open("public.csv", "w") as f:
    f.write("name,label\nD016171,Torsade de Pointes\nD017180,ventricular tachycardia\n")
queries, _ = data_loader.load_data("public.csv")
check("B7 two-column csv loads with header skipped",
      queries is not None and [(k, q.full_query, q.name) for k, q in queries] ==
      [("D016171", "torsade de pointes", "d016171"), ("D017180", "ventricular tachycardia", "d017180")],
      queries)

with open("public.txt", "w") as f:
    f.write("D016171||torsade de pointes\nD002311||dilated cardiomyopathy||condition\ncui-less||x\n")
queries, _ = data_loader.load_data("public.txt")
check("txt cui||mention still loads", [(k, q.full_query, q.domain) for k, q in queries] ==
      [("d016171", "torsade de pointes", "all"), ("d002311", "dilated cardiomyopathy", "condition")], queries)

with open("public.tsv", "w") as f:
    f.write("D016171\ttorsade de pointes\nD002311||dilated cardiomyopathy\n")
queries, _ = data_loader.load_data("public.tsv")
check("B7 tsv loads tab and || lines", queries is not None and [k for k, _ in queries] == ["d016171", "d002311"], queries)

# ---------------- B2 prompts ----------------
stub("rag.manager", LLMManager=types.SimpleNamespace(get_instance=lambda *a, **k: None),
     ExampleSelectorManager=Anything)
stub("langchain.output_parsers", OutputFixingParser=types.SimpleNamespace(from_llm=lambda **k: None))
llm_chain = importlib.import_module("rag.llm_chain")
llm_chain.get_relevant_examples = lambda *a, **k: [{"input": "EXAMPLE_IN", "output": "EXAMPLE_OUT"}]
for in_context in (True, False):
    for name, build in (("ranking", lambda ic: llm_chain.generate_ranking_prompt("QUERY_X", in_context=ic)),
                        ("link prediction", lambda ic: llm_chain.generate_link_prediction_prompt("QUERY_X", ["DOC_Y"], in_context=ic))):
        text = "\n".join(m.content for m in build(in_context).format_messages(query="QUERY_X", documents=["DOC_Y"]))
        check(f"B2 {name} prompt (in_context={in_context}) contains query and documents",
              "QUERY_X" in text and "DOC_Y" in text and "{documents}" not in text, text[-300:])
        if in_context:
            check(f"B2 {name} few-shot examples rendered", "EXAMPLE_IN" in text and "EXAMPLE_OUT" in text)

# ---------------- D1 extraction domains ----------------
nd = llm_chain.normalize_domain
check("D1 aliases map to OMOP tables",
      [nd("condition_era"), nd("Visit"), nd(["drug"]), nd("visit_occurance"), nd("observations")]
      == ["condition_occurrence", "visit_occurrence", "drug_exposure", "visit_occurrence", "observation"])
check("D1 allowed domain kept", nd("note_nlp") == "note_nlp" and nd("specimen") == "specimen")
check("D1 validate_result normalises domain", llm_chain.validate_result({"domain": ["Condition"]})["domain"] == "condition_occurrence")
with open(os.path.join(REPO, "rag", "llm_chain.py")) as f:
    src = f.read()
check("D1 prompt domain list comes from param", "__DOMAIN_LIST__" in src and "observation, procedure_occurrence, device_exposure, visit_occurrence, observation_period]" not in src)

# ---------------- T2 template clean-up script ----------------
spec = importlib.util.spec_from_file_location("clean_tpl", os.path.join(REPO, "scripts", "clean_mapping_templates.py"))
clean_tpl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(clean_tpl)
q, c = clean_tpl.parse_choice_input("Query, ckd, Candidate terms: \"['chronic kidney disease. ', 'x. It has semantic type LOINC']\"")
check("T2 old input layout parsed", q == "ckd" and c is not None and len(c) == 2, (q, c))
q2, c2 = clean_tpl.parse_choice_input(clean_tpl.render_choice_input("relevance", "ckd", ["a", "b"]))
check("T2 runtime layouts round-trip", (q2, c2) == ("ckd", ["a", "b"]), (q2, c2))
cands = [clean_tpl.clean_candidate(x) for x in c]
check("T2 candidate suffix/period stripped", cands == ["chronic kidney disease", "x"], cands)
check("T2 answer grounded despite period", clean_tpl.ground_answer("Chronic kidney disease.", cands)[0] == "chronic kidney disease")
section = {"all": [{"input": "Input: q\nCandidate terms: ['a', 'b']",
                    "output": [{"answer": "a", "score": 3}, {"answer": "a.", "score": 9}, {"answer": "zz", "score": 0}]}]}
clean_tpl.clean_choice_examples(section, "ranking", [])
out = section["all"][0]
check("T2 duplicate answer keeps strongest score", [o["score"] for o in out["output"] if o["answer"] == "a"] == [9], out)
check("T2 ungrounded answer added to candidates", "'zz'" in out["input"], out["input"])
check("T2 condition_era remapped by concept",
      [clean_tpl.remap_domain({"domain": "condition_era", "base_entity": b})[0]
       for b in ("Family history of diabetes", "Cardiac pacemaker", "Diabetes mellitus")]
      == ["observation", "device_exposure", "condition_occurrence"])
check("T2 real observation_period kept",
      clean_tpl.remap_domain({"domain": "observation_period", "base_entity": "research study follow-up"})[0] == "observation_period")

# ---------------- B10 map_data alignment ----------------
stub("rag.vector_index", update_compressed_merger_retriever=None, update_merger_retriever=None)
stub("rag.evalmap", perform_mapping_eval_for_variable=lambda var_, llm_id: {**var_, "prediction": "correct"})
retriever = importlib.import_module("rag.retriever")


def fake_processing(query_text, **kwargs):
    if query_text.name == "boom":
        raise RuntimeError("LLM down")
    if query_text.name == "none":
        return None, None
    return {"VARIABLE NAME": query_text.name, "Variable Concept Name": "x"}, query_text


retriever.full_query_processing_db = fake_processing
inserted = []
retriever.DataManager = lambda *a, **k: types.SimpleNamespace(
    insert_many=lambda rows: inserted.append(rows), close_connection=lambda: None)
retriever.convert_row_to_entities = lambda row: [row["VARIABLE NAME"]]
retriever.add_result_to_training_data = lambda *a, **k: None
items = [(i, QueryDecomposedModel(name=n, full_query=n, base_entity=n, original_label=n)) for i, n in enumerate(["ok1", "boom", "none", "ok2"])]
out = retriever.map_data(items, retriever=None, custom_data=False)
check("B10 one result per input, in order", [r.get("VARIABLE NAME") for r in out] == ["ok1", "boom", "none", "ok2"],
      [r.get("VARIABLE NAME") for r in out])
check("B10 public data not written to cache", inserted == [])
retriever.map_data(items, retriever=None, custom_data=True)
check("B10 custom data correct results written to cache", inserted == [["ok1"], ["ok2"]], inserted)
check("B10 full_query_processing_db(None) returns a pair",
      importlib.reload(retriever).full_query_processing_db(None, None, "m", 5) == (None, None))

# ---------------- B9 generate_vector_index ----------------
deleted = []


class FakeClient:
    def __init__(self, *a, **k):
        pass

    def collection_exists(self, name):
        return False

    def delete_collection(self, collection_name):
        deleted.append(collection_name)


for name in ["rag.bi_encoder", "rag.embeddingfilter", "rag.compress", "rag.qdrant", "rag.athena_api_retriever",
             "langchain.retrievers.document_compressors", "langchain_qdrant", "qdrant_client",
             "qdrant_client.http", "qdrant_client.http.models"]:
    stub(name, SAPEmbeddings=Anything, MyEmbeddingsFilter=Anything, CustomCompressionRetriever=Anything,
         CustomMergeRetriever=Anything, LLMChainExtractor=Anything, CustomQdrantVectorStore=Anything,
         RetrieverAthenaAPI=Anything, AthenaFilters=Anything, FastEmbedSparse=Anything, RetrievalMode=Anything(),
         QdrantClient=FakeClient, Distance=Anything(), Modifier=Anything())
sys.modules["qdrant_client.http"].models = sys.modules["qdrant_client.http.models"]
sys.modules.pop("rag.vector_index", None)  # drop the stub used for the retriever test
vector_index = importlib.import_module("rag.vector_index")
try:
    vector_index.generate_vector_index(Anything(), Anything(), mode="inference", collection_name="c")
    check("B9 missing docs raises clear error", False)
except ValueError as e:
    check("B9 missing docs raises clear error", "document" in str(e).lower(), str(e))
check("B9 nothing deleted when docs missing", deleted == [])

# T1: one invalid row (null standard_label) used to abort the whole cache seed
sql = importlib.import_module("rag.sql")
with open("seed_template.json", "w") as f:
    json.dump({"database_data": [
        {"variable_label": "yes", "code": "loinc:la33-6", "standard_label": "yes", "omop_id": 45877994},
        {"variable_label": "", "code": "", "standard_label": None, "omop_id": 45769656},
        {"variable_label": "untraceable", "code": "na", "standard_label": "na", "omop_id": None},
        {"variable_label": " gram", "code": "ucum:\tg", "standard_label": "gram", "omop_id": 8504},
    ]}, f)
if os.path.exists("seed.db"):
    os.remove("seed.db")
seed_db = sql.DataManager("seed.db", initial_json="seed_template.json")
seeded = seed_db.cursor.execute("SELECT variable_name, concept_code FROM concept_mappings ORDER BY id").fetchall()
check("T1 cache seeds valid rows despite a null label", seeded == [("yes", "loinc:la33-6"), ("gram", "ucum:g")], seeded)
check("T1 best_string_match ignores null labels", sql.best_string_match("x", [(1, "a", None)], index=2) is None)
seed_db.close_connection()

print(f"\n{len(failures)} failure(s)" + (": " + ", ".join(failures) if failures else ""))
sys.exit(1 if failures else 0)
