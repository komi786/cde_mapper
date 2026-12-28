"""Pipeline tests (no LLM or Qdrant needed).

python tests/test_pipeline.py
"""
import importlib
import importlib.util
import json
import os
import sys
import types

import tempfile

REPO = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.chdir(tempfile.mkdtemp(prefix="cde_test_"))  # test files (dict.csv, seed.db, data/input/...) never touch the repo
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
utils.VOCAB_CACHE.clear()
utils.select_vocabulary(config_path=os.path.join(REPO, "data/input/mapping_templates.json"), domain="observation")  # the repo's own lists
both = [doc("Follow-up time", "2000000001", vocab="icare4cvd", domain="observation"), doc("Follow-up time", "1", vocab="snomed", domain="observation")]
check("B3 project concept is accepted as exact match", len(utils.exact_match_found("follow-up time", both[:1], domain="observation")) == 1)
check("B3 standard code comes before the project code", utils.exact_match_found("follow-up time", both, domain="observation")[0].metadata["vocab"] == "snomed")
check("B3 project concept is a preferred candidate", [len(g) for g in utils.candidate_rounds(both, "observation")] == [2])
cached = [doc("Follow-up time", "1", vocab="omop", domain="observation")]
check("B3 OMOP Extension as written in the cache is accepted", len(utils.exact_match_found("follow-up time", cached, domain="observation")) == 1)
check("B3 vocabulary of another type is still left out",
      utils.exact_match_found("follow-up time", [doc("Follow-up time", "1", vocab="ucum", domain="observation")], domain="observation") == [])
utils.VOCAB_CACHE.clear()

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

# ---------------- B11 repeated words are kept in the query text ----------------
with open("repeats.csv", "w") as f:
    f.write("VariableName,VariableLabel,VarType,Categorical,Units,Visits\n"
            "time – diagnosis to dm,Time – diagnosis to DM,float,,days,\n"
            "diet,Diet as diabetes therapy (only if diabetes = yes),int,0=did not take part|1=did not sign,,\n"
            "height,Height to nearest cm,float,,cm,\n"
            "pv,Pulmonary valve velocity month 18 month 18,float,,,\n")
queries, _ = data_loader.load_data("repeats.csv", load_custom=True)
texts = [q[1].full_query for q in queries]
check("B11 label equal to the name is kept", "dm: Time – diagnosis to DM" in texts[0], texts[0])
check("B11 repeated word in a label is kept", "only if diabetes = yes" in texts[1], texts[1])
check("B11 repeated words in categories are kept", "0=did not take part|1=did not sign" in texts[1], texts[1])
check("B11 unit also named in the label is kept", "unit: cm" in texts[2], texts[2])
check("B11 phrase written twice in a row is kept once", texts[3].count("month 18") == 1, texts[3])

# ---------------- S1 optional study context ----------------
sc = importlib.import_module("rag.study_context")
os.environ.pop(sc.ENV, None)
check("S1 no context -> variable text unchanged", sc.with_study_context("dm") == "dm")
with open("context.txt", "w") as f:
    f.write("Morbidity: heart failure\nPI Email Address: someone@example.org\nage group inclusion criterion: age >= 60\n"
            "comparator:\n")
os.environ[sc.ENV] = "context.txt"
text = sc.with_study_context("dm")
check("S1 CMEO fields are used", "morbidity: heart failure" in text and "age group inclusion criterion" in text, text)
check("S1 other and empty fields are left out", "example.org" not in text and "comparator" not in text, text)
check("S1 variable comes last", text.endswith("Variable: dm"), text)
text = sc.understood_meaning("distant metastasis", ["time to event"])
check("S1 selection gets the understood meaning, not the study context",
      text.strip() == "the variable means: distant metastasis, time to event", text)
os.environ.pop(sc.ENV)
check("S1 context can be switched off again", sc.with_study_context("dm") == "dm" and sc.understood_meaning("dm") == "")

# ---------------- C1 dictionary input formats and categorical validation ----------------
pc = data_loader.parse_categorical
check("C1 code=label parsed", pc("1=Yes|0=No") == ([("1", "Yes"), ("0", "No")], None), pc("1=Yes|0=No"))
check("C1 split on first '='", pc("1=bmi>=30|0=bmi<30")[0] == [("1", "bmi>=30"), ("0", "bmi<30")], pc("1=bmi>=30|0=bmi<30"))
check("C1 empty cell -> no categories, no problem", pc(float("nan")) == (None, None) and pc("  ") == (None, None))
for bad in ["yes|no", "1=yes; 0=no", "1=yes, 0=no", "1=yes\n0=no", "1=|0=no", "=yes|0=no", "1=yes|1=no"]:
    check(f"C1 invalid categories rejected: {bad!r}", pc(bad)[0] is None and pc(bad)[1], pc(bad))

with open("dutch.csv", "w", encoding="cp1252") as f:
    f.write("Variable Name;Variable  Label;Categorical;Units\n"
            "rook;roken café;1=ja|0=nee;\n"
            "hf;heart failure;yes|no;\n")
queries, _ = data_loader.load_data("dutch.csv", load_custom=True)
check("C1 ';' + cp1252 + header variants load", len(queries) == 2 and queries[0][1].name == "rook", [q[1] for q in queries])
check("C1 valid categories kept as labels", queries[0][1].categories == ["ja", "nee"] if queries else False)
check("C1 codes kept in query text", "1=ja|0=nee" in queries[0][1].full_query if queries else False)
check("C1 invalid categories: variable kept, categories dropped",
      len(queries) == 2 and queries[1][1].name == "hf" and not queries[1][1].categories)
check("C1 report written", os.path.exists("dutch_category_issues.csv")
      and "hf" in open("dutch_category_issues.csv").read())

try:
    import openpyxl  # noqa: F401
    pd_ = importlib.import_module("pandas")
    pd_.DataFrame({"VARIABLENAME": ["sbp"], "VARIABLELABEL": ["systolic blood pressure"], "UNITS": ["mmHg"]}).to_excel("dict.xlsx", index=False)
    queries, _ = data_loader.load_data("dict.xlsx", load_custom=True)
    check("C1 xlsx loads, unit keeps its case", len(queries) == 1 and queries[0][1].unit == "mmHg", queries)
except ImportError:
    print("SKIP C1 xlsx (openpyxl not installed)")

with open("nolabel.csv", "w") as f:
    f.write("foo,bar\n1,2\n")
queries, _ = data_loader.load_data("nolabel.csv", load_custom=True)
check("C1 no name/label column -> nothing loaded", queries == [], queries)

with open("emptylabel.csv", "w") as f:
    f.write("VariableName,VariableLabel,Definition\necg_pack,,256 channel ECGs were made\nx_raw,,\nsbp,systolic blood pressure,\n")
queries, _ = data_loader.load_data("emptylabel.csv", load_custom=True)
check("C2 empty label -> definition used, never 'na'", [q[1].base_entity for q in queries]
      == ["256 channel ecgs were made", "systolic blood pressure"], [q[1].base_entity for q in queries])
check("C2 no label and no definition -> row skipped", "x_raw" not in [q[1].name for q in queries])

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
     ExampleSelectorManager=Anything, qdrant_api_key=lambda: None)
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
spec = importlib.util.spec_from_file_location("clean_tpl", os.path.join(REPO, "extras", "scripts", "clean_mapping_templates.py"))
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
# self-judged ("correct") results must not feed the cache; only reviewed mappings may (review workflow)
check("B10 custom data: self-judged results not written to cache", inserted == [], inserted)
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
seed_db.cursor.execute("INSERT INTO concept_mappings (variable_name, standard_label, omop_id) VALUES ('no label', NULL, 1)")
check("T1 label lookup ignores null labels", seed_db.find_by_label("x") is None)
seed_db.close_connection()

# ---------------- T3 cache conflicts resolved by dictionary frequency ----------------
rows = [
    {"variable_label": "male", "code": "gender:m", "standard_label": "male", "omop_id": 8507},
    {"variable_label": "male", "code": "loinc:la2-8", "standard_label": "male", "omop_id": 45880669},
    {"variable_label": "tie", "code": "a", "standard_label": "tie", "omop_id": 1},
    {"variable_label": "tie", "code": "b", "standard_label": "tie", "omop_id": 2},
]
review = []
out, _ = clean_tpl.clean_cache(rows, review, {("male", 45880669): 25, ("male", 8507): 1})
picked = {r["variable_label"]: (r["omop_id"], r["frequency"]) for r in out}
check("T3 most frequent mapping kept", picked.get("male") == (45880669, 25), picked)
check("T3 tied label kept (first row), not dropped", picked.get("tie") == (1, 0), picked)
check("T3 conflicts reported", {r["rule"] for r in review} == {"most frequent in dictionaries", "tie, kept first row"}, review)

import sqlite3  # noqa: E402
if os.path.exists("old.db"):
    os.remove("old.db")
con = sqlite3.connect("old.db")
con.execute("CREATE TABLE concept_mappings (id INTEGER PRIMARY KEY AUTOINCREMENT, variable_name TEXT UNIQUE,"
            " standard_label TEXT, concept_code TEXT, omop_id INTEGER)")
con.commit()
con.close()
with open("freq_template.json", "w") as f:
    json.dump({"database_data": [
        {"variable_label": "male", "code": "gender:m", "standard_label": "male", "omop_id": 8507, "frequency": 1},
        {"variable_label": "male", "code": "loinc:la2-8", "standard_label": "male", "omop_id": 45880669, "frequency": 25},
    ]}, f)
old_db = sql.DataManager("old.db", initial_json="freq_template.json")
got = old_db.cursor.execute("SELECT variable_name, omop_id, frequency FROM concept_mappings").fetchall()
check("T3 old cache gets frequency column; seed keeps most frequent row", got == [("male", 45880669, 25)], got)
check("T3 lookup tuple layout unchanged", old_db.find_by_variable("male")[4] == 45880669)
old_db.close_connection()

# ---------------- T4 cache lookup needs the same words ----------------
if os.path.exists("words.db"):
    os.remove("words.db")
words_db = sql.DataManager("words.db")
for i, name in enumerate(("nonischemic cardiomyopathy", "noncompliance with medication regimen", "beta-blocker", "age < 65",
                          '"primary"', "ace inhibitors, plain", "ace inhibitors plain"), start=1):
    words_db.insert_mapping(name, f"{name} label", f"code:{i}", i)
def cached(term, find=words_db.find_by_variable):
    row = find(term)
    return row and row[4]
for term, expected in (("ischemic cardiomyopathy", None), ("compliance with medication regimen", None), ("Beta blockers", 3),
                       ("age > 65", None), ("Age <65", 4), ("primary", None), ("ace-inhibitors plain", None),
                       ("ace inhibitors, plain", 6), ("?", None)):
    check(f"T4 variable lookup: {term} -> {expected}", cached(term) == expected, cached(term))
for term, expected in (("ischemic cardiomyopathy label", None), ("beta blocker labels", 3)):
    check(f"T4 label lookup: {term} -> {expected}", cached(term, words_db.find_by_label) == expected, cached(term, words_db.find_by_label))
words_db.close_connection()

# ---------------- O1 output codes and ids ----------------
class _G:
    _c = {8840: {"code": "mg/dL", "vocab": "UCUM"}, 45876662: {"code": "LA6270-8", "vocab": "LOINC"},
          2000000004: {"code": "fu36m", "vocab": "iCARE4CVD"}}
    def __contains__(self, i): return i in self._c
    def concept(self, i): return self._c[i]
check("O1 id float -> whole number", utils.output_id_text(8840.0) == "8840" and utils.output_id_text("8840.0") == "8840")
check("O1 several ids kept, empty -> None", utils.output_id_text("45878245|45877994") == "45878245|45877994"
      and utils.output_id_text(float("nan")) is None and utils.output_id_text("") is None)
check("O1 code spelled as in vocabulary", utils.output_code_text("ucum:mg/dl", "8840", _G()) == "ucum:mg/dL")
check("O1 several codes matched by position", utils.output_code_text("loinc:la6270-8|snomed:15240007", "45876662|4034855", _G())
      == "loinc:LA6270-8|snomed:15240007")
check("O1 project concept takes graph spelling", utils.output_code_text("icare4cvd:FU36M", "2000000004", _G()) == "icare4cvd:fu36m")
check("O1 length mismatch / no graph kept as is", utils.output_code_text("a:x|b:y", "8840", _G()) == "a:x|b:y"
      and utils.output_code_text("ucum:mg/dl", "8840", None) == "ucum:mg/dl")
cols = {"Unit OMOP ID": [8840.0, None], "Unit Concept Code": ["ucum:mg/dl", None], "Variable Concept Name": ["x", "y"]}
utils.canonical_output_columns(cols, _G())
check("O1 columns normalised in place, names untouched", cols["Unit OMOP ID"] == ["8840", None]
      and cols["Unit Concept Code"] == ["ucum:mg/dL", None] and list(cols) == ["Unit OMOP ID", "Unit Concept Code", "Variable Concept Name"], cols)

# ---------------- R1 malformed selection items ----------------
from langchain_core.prompts import ChatPromptTemplate  # noqa: E402
from langchain_core.runnables import RunnableLambda  # noqa: E402

cs = llm_chain.clean_selection
got = cs([{"answer": "a", "score": "8"}, {"answer": {"answer": "b"}, "score": 7.0}, {"answer": "c", "score": "score"},
          {"score": 5}, "junk", {"answer": ["d"], "score": "10/10"}], "score")
check("R1 scores coerced, nested answer unwrapped, bad items dropped",
      got == [{"answer": "a", "score": 8}, {"answer": "b", "score": 7}, {"answer": "d", "score": 10}], got)
got = cs([{"answer": "a", "relationship": "Exact Match"}, {"answer": "b"}, {"answer": "c", "relationship": "maybe"}], "relationship")
check("R1 relationship lower-cased, missing or unknown dropped", got == [{"answer": "a", "relationship": "exact match"}], got)
fmt = llm_chain.selection_schema("relationship", ["a", "b"])["json_schema"]["schema"]["items"]["properties"]
check("R1 schema lists the candidates and the relationship labels", fmt["answer"]["enum"] == ["a", "b"]
      and fmt["relationship"]["enum"] == list(llm_chain.RELATIONSHIP_SCORES), fmt)
check("R1 schema only for LiteLLM models", llm_chain.structured_selection("litellm/x") and not llm_chain.structured_selection("llama3.1"))
replies = iter(['[{"answer": "a", "score": "score"}]', '[{"answer": "a", "score": "9"}, {"answer": {"x": 1}, "score": 3}]'])
fake_llm = RunnableLambda(lambda _: types.SimpleNamespace(content=next(replies)))
got = llm_chain.get_llm_results(ChatPromptTemplate.from_messages([("human", "{query} {documents}")]), "q", ["a"],
                                llm=fake_llm, llm_name="fake", kind="score")
check("R1 answer without valid items is retried, then cleaned", got == [{"answer": "a", "score": 9}], got)
check("R1 belief scores from cleaned items", llm_chain.calculate_belief_scores(got, 0.8, False) == {"a": 1.0})

# ---------------- R2 a category is not mapped to its own variable ----------------
asked = {}
def fake_rank(query, docs, **k):
    asked["query"], asked["ids"] = query, [d.metadata["sid"] for d in docs]
    return [], False
retriever.find_entity_in_db = lambda value, db: []
retriever.retriever_docs = lambda *a, **k: [doc("Employment status", "4073163", domain="observation"),
                                            doc("Employed", 4162944.0, domain="observation")]
retriever.exact_match_found = lambda **k: []
retriever.pass_to_chat_llm_chain = fake_rank
retriever.vocab_graph = types.SimpleNamespace(answer_docs=lambda ids: [], rank_answers=lambda v, a: [])
res = retriever.process_values_db("employment status", ["Employee"], None, "fake", domain="all", values_type="categories",
                                  variable_ids=[4073163], variable_label="Employment", variable_names=["Employment status"])
check("R2 variable concept removed from the answer candidates", asked.get("ids") == [4162944.0], asked)
check("R2 ranking query names the variable and its concept", "answer to: Employment" in asked.get("query", "")
      and "variable concept: Employment status" in asked["query"] and "not a valid answer" in asked["query"], asked)
check("R2 nothing fits -> na", [m.label for m in res["Employee"]] == ["na"], res)
retriever.retriever_docs = lambda *a, **k: [doc("Employment status", "4073163.0", domain="observation")]
asked.clear()
res = retriever.process_values_db("employment status", ["Employee"], None, "fake", domain="all", values_type="categories",
                                  variable_ids=["4073163"], variable_label="Employment", variable_names=["Employment status"])
check("R2 only the variable concept found -> na without an LLM call", not asked and [m.label for m in res["Employee"]] == ["na"], res)
retriever.find_entity_in_db = lambda value, db: [types.SimpleNamespace(label="Employment status", omop_id=4073163)]
res = retriever.process_values_db("employment status", ["Employee"], None, "fake", domain="all", values_type="categories",
                                  variable_ids=[4073163], variable_label="Employment", variable_names=["Employment status"])
check("R2 cached category equal to the variable concept is not used", [m.label for m in res["Employee"]] == ["na"], res)

# ---------------- R5 second-choice vocabularies ----------------
def second_choice(value, accept=None, answered=True):
    """categories asked per LLM call and the result when only the second choice may fit"""
    calls = []

    def fake(query, docs, **k):
        calls.append([d.metadata["vocab"] for d in docs])
        if answered:
            for d in docs:
                d.metadata["belief_score"] = 0
        return [d for d in docs if d.metadata["vocab"] == accept], False
    retriever.pass_to_chat_llm_chain = fake
    retriever.exact_match_found = lambda **k: []
    retriever.find_entity_in_db = lambda value, db: []
    retriever.retriever_docs = lambda *a, **k: [doc("some answer", "1", vocab="loinc")]
    retriever.second_choice_docs = lambda *a, **k: [doc("other answer", "2", vocab="omop extension")]
    out = retriever.process_values_db("score", [value], None, "fake", domain="all", values_type="categories",
                                      variable_ids=[9], variable_label="Score", variable_names=["Score"])
    return calls, [m.label for m in out[value]]


real_second_choice_docs = retriever.second_choice_docs
check("R5 first choice accepted: second choice not asked", second_choice("a", "loinc") == ([["loinc"]], ["some answer"]))
check("R5 first choice rejected: second choice asked",
      second_choice("a", "omop extension") == ([["loinc"], ["omop extension"]], ["other answer"]))
check("R5 nothing accepted -> na", second_choice("a") == ([["loinc"], ["omop extension"]], ["na"]))
check("R5 failed LLM call does not start the second choice", second_choice("a", answered=False) == ([["loinc"]], ["na"]))
retriever.second_choice_docs = real_second_choice_docs
rules = json.load(open(os.path.join(REPO, "data/input/mapping_templates.json"), encoding="utf-8"))["vocabulary_rules"]["search"]["types"]
check("R5 no vocabulary is both first and second choice", all(not set(r["first"]) & set(r["second"]) for r in rules.values()), rules)

# ---------------- R4 RxNorm in the search for categories ----------------
vector_index.rest = types.SimpleNamespace(**{n: types.SimpleNamespace for n in ("Filter", "FieldCondition", "MatchAny", "MatchValue")})
searched = vector_index.update_qdrant_search_filter(types.SimpleNamespace(search_kwargs={}), domain="all").search_kwargs["filter"]
check("R4 categories are searched in RxNorm", "rxnorm" in searched.must[0].match.any, searched.must[0].match.any)

# ---------------- R3 second round with the other vocabularies ----------------
utils.VOCAB_CACHE.clear()
utils.select_vocabulary(config_path=os.path.join(REPO, "data/input/mapping_templates.json"), domain="drug_exposure")
def rounds(accept=None, answered=True, vocabs=("rxnorm", "snomed")):
    """vocabularies shown to the LLM per round, and the accepted label"""
    shown = []
    def rank(query, docs, **k):
        shown.append([d.metadata["vocab"] for d in docs])
        if answered:
            for d in docs:
                d.metadata["belief_score"] = 0
        return [d for d in docs if d.metadata["vocab"] == accept], False
    retriever.pass_to_chat_llm_chain = rank
    found, _ = retriever.process_retrieved_docs(
        "potassium binder", [doc(f"{v} concept", str(i), vocab=v, domain="drug") for i, v in enumerate(vocabs)], "fake", "drug_exposure")
    return shown, [m.label for m in found]
check("R3 preferred code accepted: no second round", rounds("rxnorm") == ([["rxnorm"]], ["rxnorm concept"]))
check("R3 preferred codes rejected: the others are tried", rounds("snomed") == ([["rxnorm"], ["snomed"]], ["snomed concept"]))
check("R3 nothing accepted in both rounds -> no code", rounds() == ([["rxnorm"], ["snomed"]], []))
check("R3 failed LLM call does not start a second round", rounds("snomed", answered=False) == ([["rxnorm"]], []))
check("R3 no preferred candidate: the others are ranked directly", rounds("snomed", vocabs=("snomed",)) == ([["snomed"]], ["snomed concept"]))
real_results, real_manager = llm_chain.get_llm_results, llm_chain.LLMManager
llm_chain.LLMManager = types.SimpleNamespace(get_instance=lambda name: None)
for name, reply, expected in (("rejected candidates are marked as scored", lambda docs, kind: [
        {"answer": docs[0], "score": 0} if kind == "score" else {"answer": docs[0], "relationship": "not relevant"}], True),
        ("no answer leaves them unmarked", lambda docs, kind: None, False)):
    llm_chain.get_llm_results = lambda documents, kind, **k: reply(documents, kind)
    one = doc("some drug", "1", vocab="rxnorm", domain="drug")
    ranked = llm_chain.pass_to_chat_llm_chain("q", [one], llm_name="fake", domain="drug_exposure")
    check(f"R3 {name}", ranked == ([], False) and ("belief_score" in one.metadata) == expected, (ranked, one.metadata))
llm_chain.get_llm_results, llm_chain.LLMManager = real_results, real_manager
utils.VOCAB_CACHE.clear()

# ---------------- R6 accepting the best candidate ----------------
def belief(**scores):
    return llm_chain.calculate_belief_scores([{"answer": a, "score": s} for a, l in scores.items() for s in l], 0.8, False)
check("R6 good best candidate kept despite one odd high score", belief(good=[7, 8], odd=[2, 10]) == {"good": 0.8, "odd": 0})
check("R6 weak best candidate still rejected", belief(weak=[5, 6], odd=[1, 8]) == {"weak": 0, "odd": 0})
check("R6 clear winner unchanged", belief(best=[10, 10], broader=[7, 8]) == {"best": 1.0, "broader": 0})

# ---------------- R7 classes above ATC groups ----------------
class FakeGraph(dict):
    """concept id -> (name, parent ids)"""
    def parents(self, cid):
        return self[cid][1]
    def name(self, cid):
        return self[cid][0]
fake_graph = FakeGraph({1: ("agents, non-steroids", [2]), 2: ("agents", [3]), 3: ("ophthalmologicals", [4]), 4: ("sensory organs", []),
                        5: ("iron in serum", [6]), 6: ("chemistry", [7]), 7: ("laboratory", []), 8: ("Iron in serum", [6])})
import rag  # noqa: E402
real_graph_module = sys.modules.get("rag.vocab_graph")
had_graph, old_graph = hasattr(rag, "vocab_graph"), getattr(rag, "vocab_graph", None)
sys.modules["rag.vocab_graph"] = rag.vocab_graph = types.SimpleNamespace(get_graph=lambda: fake_graph)
def shown(*docs):
    return [utils.create_document_string(d) for d in llm_chain.disambiguate_same_names(list(docs))]
got = shown(doc("agents, non-steroids", "1", vocab="atc", scode="s01bc"), doc("iron in serum", "5", vocab="loinc"))
check("R7 ATC group shows two classes above it, others keep their name",
      got == ["agents, non-steroids [under: agents < ophthalmologicals]", "iron in serum"], got)
got = shown(doc("iron in serum", "5", vocab="loinc", scode="a"), doc("Iron in serum", "8", vocab="snomed", scode="b"))
check("R7 same names still show code and one parent",
      got == ["iron in serum [LOINC a; under: chemistry]", "Iron in serum [SNOMED b; under: chemistry]"], got)
check("R7 ATC group without parents keeps its name", shown(doc("sensory organs", "4", vocab="atc")) == ["sensory organs"])
if real_graph_module is None:
    del sys.modules["rag.vocab_graph"]
else:
    sys.modules["rag.vocab_graph"] = real_graph_module
if had_graph:
    rag.vocab_graph = old_graph
else:
    del rag.vocab_graph

# ---------------- R8 step 1 sees the text as written in the dictionary ----------------
with open("case.csv", "w") as f:
    f.write("VariableName,VariableLabel,VarType,Categorical,Units,Visits\n"
            "HTX,HTx yes/no at Baseline,int,0=No|1=LBBB,mU/L,Visit1/baseline\n")
queries, _ = data_loader.load_data("case.csv", load_custom=True)
q = queries[0][1]
check("R8 text for the LLM keeps the case",
      llm_chain.decomposition_text(q.full_query, q.name, keep_case=True).startswith("HTx yes/no, data type: categorical, categorical values: No|LBBB, unit: mU/L"),
      llm_chain.decomposition_text(q.full_query, q.name, keep_case=True))
check("R8 text to find examples stays lower case", llm_chain.decomposition_text(q.full_query, q.name).startswith("htx yes/no, data type"))
check("R8 label and categories for the search stay lower case",
      (q.original_label, q.base_entity, q.categories) == ("htx yes/no", "htx yes/no", ["no", "lbbb"]), (q.original_label, q.base_entity, q.categories))

# ---------------- A codebase assessment 2026-12-27 ----------------
from rag import py_model
from rag import visits as rv
for given, visit, wanted in [
        ("anemia at visit month 12 Y/N", "month 12", "anemia"), ("Dasi index at Month 12 visit", "month 12", "Dasi index"),
        ("which Nitrate at visit 1 year", "month 12", "which Nitrate"), ("digitalis at 3 year follow up", "Visit10/36months", "digitalis"),
        ("ECG date at visit 3(at 1 month follow-up)", "Visit3/1month", "ECG date"), ("digitalis at end of study", "Visit99/endofstudy", "digitalis"),
        ("SBP at baseline recumbent position", "month 0/ baseline", "SBP recumbent position"),
        ("NT-proBNP 9 month follow-up", "9-month follow-up", "NT-proBNP"), ("anemia at month 6", "month 3", "anemia at month 6"),
        ("death after at visit month 1", "month 1", "death after at visit month 1"),
        ("weight 6 months before baseline visit", "baseline", "weight 6 months before baseline visit"),
        ("taking ace prior to baseline", "prior baseline", "taking ace"), ("NSAID use before baseline", "prior baseline", "NSAID use"),
        ("taking ace prior to baseline", "baseline", "taking ace prior to baseline"),
        ("weight (kg) 6 months before baseline visit", "prior to baseline visit", "weight (kg) 6 months before baseline visit"),
        ("edema before baseline Y/N", "month 0/ baseline", "edema before baseline Y/N"),
        ("any oedema between baseline and month 1", "month 1", "any oedema between baseline and month 1"),
        ("at baseline", "baseline", "at baseline"), ("anemia y/n", "baseline", "anemia y/n"),
        ("treatment at home", "baseline", "treatment at home"), ("anemia at baseline", None, "anemia at baseline")]:
    check(f"A1 {given!r} without its visit {visit!r}", rv.label_without_visit(given, visit) == wanted, rv.label_without_visit(given, visit))
check("V1 visit names to look up", rv.visit_terms("Visit10/36months") == ["visit10/36months", "follow-up 3 years", "follow-up 36 months"]
      and rv.visit_terms("Month 0/ baseline")[-1] == "baseline time" and rv.visit_terms("prior baseline") == ["prior baseline"]
      and rv.visit_terms("study days") == ["study days"], str(rv.visit_terms("Visit10/36months")))

nonisch = [doc("Nonischemic congestive cardiomyopathy", "1", vocab="snomed", domain="condition")]
check("A2 opposite name is not an exact match",
      utils.exact_match_found("ischemic congestive cardiomyopathy", nonisch, domain="condition_occurrence") == [])
others = [doc("Others", "1", vocab="snomed", domain="observation"), doc("Other", "2", vocab="loinc", domain="observation")]
check("A2 identical spelling comes before a plural", utils.exact_match_found("other", others)[0].metadata["sid"] == "2")
check("A2 opposite name is not the same name",
      not retriever.same_name("ischemic congestive cardiomyopathy", "Nonischemic congestive cardiomyopathy"))
check("A2 plural and capitals are the same name", retriever.same_name("Beta blockers", "beta blocker"))
check("A2 negation is seen", retriever.is_negated("no diabetes") and not retriever.is_negated("diabetes") and not retriever.is_negated("normal"))

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "input", "mapping_templates.json")) as f:
    real_rules = json.load(f)["vocabulary_rules"]
utils.load_vocabulary_cached = lambda: real_rules
for vocab, prefix in [("icare4cvd", "icare"), ("omop extension", "omop"), ("rxnorm extension", "rxnorm_extension"), ("snomed", "snomed")]:
    got = utils.post_process_candidates([doc("x", "1", vocab=vocab, domain="observation")])[0].code
    check(f"A3 code prefix of {vocab}", got.startswith(prefix + ":"), got)

model = py_model.QueryDecomposedModel(name="n", base_entity="b", categories=["a"], unit=["mmol/L"],
                                      additional_entities="Left Arm")
check("A4 model accepts a missing query", model.categories is None)
check("A4 unit list gives one unit with its case", model.unit == "mmol/L", model.unit)
check("A4 context text becomes a list", model.additional_entities == ["left arm"], model.additional_entities)

with open("semi.csv", "w") as f:
    f.write("Variable Name;Variable Label\nhb;Haemoglobin\n")
saved = utils.append_results_to_csv("semi.csv", [{"VARIABLE NAME": "hb", "Variable Concept Code": "loinc:718-7", "Variable OMOP ID": 1}],
                                    utils.global_logger, output_file_path="semi_mapped.csv")
check("A5 results are saved for a semicolon file with spaced headers",
      list(saved["Variable Concept Code"]) == ["loinc:718-7"] and "Variable Label" in saved.columns, str(list(saved.columns))[:80])

# ---------------- G vocabulary graph: replacements and comparison ----------------
import importlib.util
_spec = importlib.util.spec_from_file_location("real_vocab_graph", os.path.join(REPO, "rag", "vocab_graph.py"))
real_graph = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(real_graph)
os.makedirs("athena", exist_ok=True)
concepts = [(1, "digoxin", "Drug", "RxNorm", "Ingredient", "S", "3407", ""), (2, "digoxin; oral", "Drug", "ATC", "ATC 5th", "C", "C01AA05", ""),
            (3, "old heart rate", "Measurement", "SNOMED", "Observable", "", "11", "D"), (4, "heart rate", "Measurement", "LOINC", "Lab Test", "S", "8867-4", ""),
            (5, "old, no replacement", "Measurement", "SNOMED", "Observable", "", "12", "D"), (6, "vital sign", "Measurement", "SNOMED", "Procedure", "S", "13", ""),
            (7, "glucose mass", "Measurement", "LOINC", "Lab Test", "S", "2345-7", ""), (8, "glucose moles", "Measurement", "LOINC", "Lab Test", "S", "14749-6", ""),
            (9, "Glucose", "Measurement", "LOINC", "LOINC Component", "", "LP1", ""), (10, "MCnc", "Measurement", "LOINC", "LOINC Component", "", "LP2", ""),
            (11, "SCnc", "Measurement", "LOINC", "LOINC Component", "", "LP3", ""), (12, "a street", "Geography", "OSM", "Street", "S", "1", ""),
            (13, "BRCA1 variant", "Measurement", "OMOP Genomic", "Gene Variant", "S", "OMOP1", "")]
links = [(2, 1, "ATC - RxNorm pr lat"), (3, 4, "Maps to"), (4, 6, "Is a"), (6, 4, "Subsumes"), (3, 6, "Is a"), (4, 5, "Has Answer"),
         (7, 9, "Has component"), (8, 9, "Has component"), (7, 10, "Has property"), (8, 11, "Has property")]
with open("athena/CONCEPT.csv", "w") as f:
    f.write("concept_id\tconcept_name\tdomain_id\tvocabulary_id\tconcept_class_id\tstandard_concept\tconcept_code\tinvalid_reason\n")
    f.writelines("\t".join(map(str, c)) + "\n" for c in concepts)
with open("athena/CONCEPT_RELATIONSHIP.csv", "w") as f:
    f.write("concept_id_1\tconcept_id_2\trelationship_id\tinvalid_reason\n")
    f.writelines(f"{a}\t{b}\t{r}\t\n" for a, b, r in links)
with open("athena/CONCEPT_SYNONYM.csv", "w") as f:
    f.write("concept_id\tconcept_synonym_name\tlanguage_concept_id\n")
real_graph.build("athena", None, "g.npz")
g = real_graph.VocabGraph("g.npz")
check("G1 deprecated concept is kept only with a replacement", 3 in g and 5 not in g)
check("G1 deprecated concept is marked and has no other links", g.concept(3)["deprecated"] and g.parents(3) == [] and not g.concept(4)["deprecated"])
check("G1 deprecated answers stay out of the answer list", g.answers(4) == [])
check("G1 genomic concepts in, map data out", 13 in g and 12 not in g)
for (a, b), wanted in {(1, 1): "same", (2, 1): "same meaning", (1, 2): "same meaning", (3, 4): "same standard", (4, 6): "broader",
                       (6, 4): "narrower", (7, 8): "same test", (1, 4): "different"}.items():
    check(f"G2 comparison {a} {b} is {wanted}", g.comparison(a, b)[0] == wanted, str(g.comparison(a, b)))
check("G2 the differing LOINC part is named", g.comparison(7, 8)[1] == "property", str(g.comparison(7, 8)))

# ---------------- V2 the same variable at several visits is mapped once ----------------
with open("visits.csv", "w") as f:
    f.write("VariableName,VariableLabel,VarType,Categorical,Units,Visits\n"
            "hb0,Haemoglobin at baseline,float,,g/dL,month 0/ baseline\nhb3,Haemoglobin at visit month 3,float,,g/dL,month 3\n"
            "hbm,Haemoglobin at visit month 3,float,,mmol/L,month 3\ndm,Diabetes at baseline,int,0=no|1=yes,,month 0/ baseline\n"
            "dm2,Diabetes at baseline,int,0=no|1=yes|2=unknown,,month 0/ baseline\nhb6,Haemoglobin at visit month 6,float,,g/dL,\n")
rows, _ = data_loader.load_data("visits.csv", load_custom=True)
seen, seen_visits = [], []
old_mapping, old_visit = retriever.full_query_processing_db, retriever.map_visit


def fake_mapping(query_text, **k):
    seen.append(query_text)
    return {"Variable Concept Code": f"code of {query_text.original_label} {query_text.unit}"}, query_text


def fake_visit(visit, *a):
    seen_visits.append(visit)
    return {"Visit Concept Name": f"concept of {visit}"}


retriever.full_query_processing_db, retriever.map_visit = fake_mapping, fake_visit
out = retriever.map_data(rows, retriever=None, custom_data=True)
retriever.full_query_processing_db, retriever.map_visit = old_mapping, old_visit
check("V2 six rows, five variables", len(out) == 6 and len(seen) == 5, f"{len(out)} rows, {len(seen)} mapped")
check("V2 each visit is mapped once", sorted(seen_visits) == ["month 0/ baseline", "month 3"], str(seen_visits))
check("V2 the visit column is not sent with the variable", all("visit:" not in q.full_query and q.visit is None for q in seen))
check("V2 every row keeps its own name", [r["VARIABLE NAME"] for r in out] == ["hb0", "hb3", "hbm", "dm", "dm2", "hb6"], str([r["VARIABLE NAME"] for r in out]))
check("V2 rows of a group share the code, not the visit", out[0]["Variable Concept Code"] == out[1]["Variable Concept Code"]
      and [r.get("Visit Concept Name") for r in out[:2]] == ["concept of month 0/ baseline", "concept of month 3"])
check("V2 another unit is another variable", out[1]["Variable Concept Code"] != out[2]["Variable Concept Code"])
check("V2 without a visits column the label keeps its visit", "month 6" in rows[5][1].full_query, rows[5][1].full_query)

print(f"\n{len(failures)} failure(s)" + (": " + ", ".join(failures) if failures else ""))
sys.exit(1 if failures else 0)
