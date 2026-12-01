"""Checks for rag/consensus.py and llm_chain.consensus_rank (no LLM, torch or Qdrant needed).

Run: python tests/test_consensus.py [repo_path]  (repo_path defaults to this repo; all test files are
written to a temporary folder, never into the repo)
"""
import importlib
import json
import os
import sys
import types

import tempfile

REPO = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.chdir(tempfile.mkdtemp(prefix="cde_test_"))  # test files (dict.csv, seed.db, data/input/...) never touch the repo
os.makedirs("resources/logs", exist_ok=True)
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


pkg = types.ModuleType("rag")
pkg.__path__ = [os.path.join(REPO, "rag")]
sys.modules["rag"] = pkg
from langchain_core.documents import Document  # noqa: E402

consensus = importlib.import_module("rag.consensus")
C = consensus

CANDIDATES = [("1", "heart failure"), ("2", "cardiac arrest"), ("3", "heart disease")]
KEYS = [k for k, _ in CANDIDATES]
INDEX = C.build_label_index(CANDIDATES)


def ranking(model, scores):
    """scores: {label: 0..10}"""
    return C.ballot_from_ranking(model, [{"answer": a, "score": s} for a, s in scores.items()], INDEX)


def link(model, relationships):
    return C.ballot_from_link_prediction(
        model, [{"answer": a, "relationship": r} for a, r in relationships.items()], INDEX)


# ---------------- grounding
check("grounding: case and punctuation", C.ground_answer("Heart Failure.", INDEX) == ["1"])
check("grounding: different number is not grounded",
      C.ground_answer("type 1 diabetes", C.build_label_index([("9", "type 2 diabetes")])) == [])
check("grounding: unknown answer counted as hallucination",
      ranking("m", {"made up concept": 9}).hallucinated == 1)
shared = C.build_label_index([("10", "heart rate"), ("11", "heart rate")])
check("grounding: shared label credits every candidate",
      C.ballot_from_ranking("m", [{"answer": "heart rate", "score": 10}], shared).scores == {"10": 1.0, "11": 1.0})

# ---------------- all candidates poor: legacy accepts, consensus rejects
poor = [ranking(m, {"heart failure": 3, "cardiac arrest": 2, "heart disease": 2}) for m in ("a", "b")]
result = C.aggregate(poor, KEYS)
check("poor candidates are rejected (NULL dominates)", result.decision == "reject", result)
stub("rag.manager", LLMManager=types.SimpleNamespace(get_instance=lambda *a, **k: None),
     ExampleSelectorManager=object)
stub("langchain.output_parsers", OutputFixingParser=types.SimpleNamespace(from_llm=lambda **k: None))
llm_chain = importlib.import_module("rag.llm_chain")
legacy = llm_chain.calculate_belief_scores(
    [{"answer": "heart failure", "score": 3}, {"answer": "cardiac arrest", "score": 2}], 0.8, False)
check("legacy belief gives a 3/10 candidate belief 1.0 (the flaw being fixed)",
      legacy["heart failure"] == 1.0, legacy)

# ---------------- strong agreement -> accept
strong = []
for model in ("a", "b", "c"):
    strong.append(ranking(model, {"heart failure": 10, "cardiac arrest": 3, "heart disease": 5}))
    strong.append(link(model, {"heart failure": "exact match", "cardiac arrest": "not relevant",
                               "heart disease": "partially relevant"}))
result = C.aggregate(strong, KEYS)
check("agreeing models -> accept top candidate", result.decision == "accept" and result.top == "1", result)
check("agreement is 1.0 when all models agree", abs(result.agreement - 1.0) < 1e-9, result.agreement)

# ---------------- split vote -> review
split = [ranking("a", {"heart failure": 10, "cardiac arrest": 4}),
         ranking("b", {"cardiac arrest": 10, "heart failure": 4})]
result = C.aggregate(split, KEYS)
check("evenly split strong models -> review (not reject)", result.decision == "review", result)

# ---------------- repetition does not outvote other models
repeated = [ranking("loud", {"cardiac arrest": 10, "heart failure": 2}) for _ in range(5)]
repeated += [ranking("x", {"heart failure": 10, "cardiac arrest": 2}),
             ranking("y", {"heart failure": 10, "cardiac arrest": 2})]
result = C.aggregate(repeated, KEYS)
check("one model asked 5 times does not outvote two models", result.top == "1", result.ranking)

# ---------------- reliability weighting
disagree = [ranking("good", {"heart failure": 10, "cardiac arrest": 3}),
            ranking("bad", {"cardiac arrest": 10, "heart failure": 3})]
result = C.aggregate(disagree, KEYS, reliability={"good": 0.95, "bad": 0.6})
check("reliable model wins a disagreement", result.top == "1", result.ranking)
result = C.aggregate(disagree, KEYS, reliability={"good": 0.6, "bad": 0.95})
check("...and loses when the other model is more reliable", result.top == "2", result.ranking)

# ---------------- hallucination lowers weight
noisy = ranking("noisy", {"cardiac arrest": 10, "invented a": 9, "invented b": 9, "invented c": 9})
clean = ranking("clean", {"heart failure": 10})
result = C.aggregate([noisy, clean], KEYS)
check("hallucinating model gets lower weight",
      result.model_weights["noisy"] < result.model_weights["clean"] and result.top == "1", result)

# ---------------- signals rank but never vote NULL
lexical = C.signal_ballot("lexical", C.lexical_scores("heart failure", CANDIDATES))
dist = C.ballot_distribution(lexical, KEYS)
check("signal ballot puts no mass on NULL", dist[C.NULL] == 0.0)

# ---------------- reliability estimation
records, gold = [], []
for i in range(30):
    records.append(([ranking("good", {"heart failure": 10, "cardiac arrest": 2}),
                     ranking("bad", {"cardiac arrest": 10, "heart failure": 2} if i % 3 else {"heart failure": 10})],
                    KEYS))
    gold.append({"1"})
rel = C.estimate_reliability(records, gold)
check("gold reliability: good > bad", rel["good"] > 0.9 and rel["bad"] < 0.5, rel)
unsup_records = [([ranking("a", {"heart failure": 10}), ranking("b", {"heart failure": 10}),
                   ranking("c", {"cardiac arrest": 10} if i % 2 else {"heart disease": 10})], KEYS)
                 for i in range(20)]
rel = C.estimate_reliability_unsupervised(unsup_records)
check("unsupervised reliability: outlier model lowest", rel["c"] < rel["a"] and rel["c"] < rel["b"], rel)

# ---------------- calibration
results = [C.ConsensusResult([("1", 0.8)], 0.0, c, 1.0, "accept", {}) for c in (0.9, 0.8, 0.7, 0.6, 0.5, 0.4)]
gold = [{"1"}, {"1"}, {"1"}, {"2"}, {"1"}, {"2"}]
cal = C.calibrate_accept_threshold(results, gold, target_precision=0.75)
check("calibration picks lowest threshold meeting precision",
      cal["threshold"] == 0.5 and abs(cal["precision"] - 0.8) < 1e-9 and abs(cal["coverage"] - 5 / 6) < 1e-9, cal)
check("calibration returns None when target unreachable",
      C.calibrate_accept_threshold(results[3:4], gold[3:4], 0.9)["threshold"] is None)

# ---------------- consensus_rank integration (fake LLMs)
def doc(label, sid):
    return Document(page_content=label, metadata={"label": label, "sid": sid, "vocab": "snomed", "scode": sid,
                                                  "domain": "condition"})


answers = {
    "a": {"ranking": [{"answer": "heart failure", "score": 10}, {"answer": "cardiac arrest", "score": 2}],
          "link": [{"answer": "heart failure", "relationship": "exact match"}]},
    "b": {"ranking": [{"answer": "Heart failure", "score": 9}],
          "link": [{"answer": "heart failure", "relationship": "synonym"}]},
    "broken": {"ranking": None, "link": None},
}
seen_orders = []


def fake_get_llm_results(prompt, query, documents, llm, llm_name, max_retries=2):
    seen_orders.append(tuple(documents))
    kind = "link" if prompt is LINK_PROMPT else "ranking"
    return answers[llm_name][kind]


LINK_PROMPT, RANK_PROMPT = object(), object()
llm_chain.generate_link_prediction_prompt = lambda *a, **k: LINK_PROMPT
llm_chain.generate_ranking_prompt = lambda *a, **k: RANK_PROMPT
llm_chain.get_llm_results = fake_get_llm_results
llm_chain.LLMManager = types.SimpleNamespace(get_instance=lambda name: None if name == "missing" else name)
llm_chain.CONSENSUS_LOG_FILE = "ballots.jsonl"
llm_chain._consensus_reliability.cache_clear()
llm_chain.CONSENSUS_RELIABILITY_FILE = "no_such_file.json"

docs = [doc("heart failure", "316139"), doc("cardiac arrest", "321042"), doc("heart disease", "321588")]
ranked, accepted = llm_chain.consensus_rank("heart failure", docs, ["a", "b", "broken", "missing"], n_samples=3)
check("consensus_rank returns best candidate first and accepts",
      accepted and ranked[0].metadata["sid"] == "316139" and ranked[0].metadata["consensus_decision"] == "accept",
      [(d.metadata["sid"], d.metadata.get("belief_score")) for d in ranked])
check("samples use different candidate orders", len(set(seen_orders)) > 1)
logged = [json.loads(line) for line in open("ballots.jsonl")]
check("failed LLM calls are not logged as ballots",
      all(b["model"] != "broken" for b in logged[-1]["ballots"]))
check("ballot log round-trips into Ballot objects",
      all(isinstance(C.Ballot.from_dict(b), C.Ballot) for b in logged[-1]["ballots"]))

answers["a"]["ranking"] = [{"answer": "heart failure", "score": 2}]
answers["a"]["link"] = [{"answer": "heart failure", "relationship": "not relevant"}]
answers["b"]["ranking"] = [{"answer": "cardiac arrest", "score": 1}]
answers["b"]["link"] = [{"answer": "cardiac arrest", "relationship": "not relevant"}]
ranked, accepted = llm_chain.consensus_rank("heart failure", docs, ["a", "b"], n_samples=2)
check("consensus_rank returns [] when all candidates are rejected", ranked == [] and not accepted)

llm_chain.CONSENSUS_LLMS = []
called = []
llm_chain.consensus_rank = lambda *a, **k: called.append(1) or ([], False)
llm_chain.pass_to_chat_llm_chain("q", docs, llm_name="a")
check("legacy path used when CONSENSUS_LLMS is empty", called == [])
llm_chain.CONSENSUS_LLMS = ["a"]
llm_chain.pass_to_chat_llm_chain("q", docs, llm_name="a")
check("consensus path used when CONSENSUS_LLMS is set", called == [1])

print(f"\n{len(failures)} failure(s)" + (": " + ", ".join(failures) if failures else ""))
sys.exit(1 if failures else 0)
