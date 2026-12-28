"""Qdrant concept collection: one point per concept (SapBERT + BioLORD + lexical vectors).

build:  python -m rag.concept_collection --collection <name> [--limit N] [--recreate]
update: python -m rag.concept_collection --collection <name> --only <ids>
"""

import argparse
import json
import os
import time

import numpy as np

from .vocab_graph import DEFAULT_PATH as GRAPH_PATH

SAP = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
BIO = "FremyCompany/BioLORD-2023"
MODELS = {"sapbert": (SAP, 64, "cls"), "biolord": (BIO, 128, "mean")}
VOCABS = {"SNOMED", "LOINC", "RxNorm", "RxNorm Extension", "ATC", "UCUM", "OMOP Extension", "CDISC", "iCARE4CVD",
          "UK Biobank", "Gender", "Race", "Ethnicity", "Visit", "Type Concept", "Condition Status", "Episode"}
NON_STANDARD_INCLUDED = {"CDISC"}
RXNORM_KEEP_CLASSES = {"Ingredient"}
MAX_SYNONYMS = 10
HASH_FEATURES = 2 ** 20
VOCAB_DIR = os.path.dirname(GRAPH_PATH)


# ---------- concept selection ----------
KEYWORD_LIST_SEMICOLONS = 4  # LOINC related-names keyword lists: many short items separated by ";"


def _name_key(text):
    """text key to compare a synonym with the name"""
    import re
    t = re.sub(r"\s*\([^()]*\)\s*$", "", str(text).lower())
    return re.sub(r"[^0-9a-z]", "", t)


def concept_texts(name, synonyms):
    """texts of one concept: name, then synonyms"""
    import re
    key, seen, dense, lexical_only = _name_key(name), set(), [name], []
    for s in synonyms:
        k = _name_key(s)
        if k == key or k in seen or not re.search(r"[A-Za-z]", s):
            continue  # the name again (tag, case, punctuation), a repeat, or no letters at all
        seen.add(k)
        if s.count(";") >= KEYWORD_LIST_SEMICOLONS:
            lexical_only.append(s)  # keyword list: lexical matching only
        elif len(dense) <= MAX_SYNONYMS:
            dense.append(s)
    return dense, lexical_only


ATC5_LINK = "ATC - RxNorm pr lat"  # ATC 5th code -> its RxNorm ingredient(s)
ATC5_SKIP = __import__("re").compile(r"\band\b|\bwith\b|combination|,|\(\d+[A-Z][a-z]?\)")  # combinations, isotopes


def atc5_synonyms_enabled():
    """add ATC 5th names as synonyms of RxNorm ingredients (CDE_ATC5_SYNONYMS)"""
    return os.getenv("CDE_ATC5_SYNONYMS", "1").strip() not in ("0", "false", "no")


def atc5_ingredient_synonyms(g):
    """{RxNorm ingredient id: [ATC 5th name]} from the graph"""
    names = {}
    for atc in g.relations_sources(ATC5_LINK):
        c = g.concept(atc)
        if c["class"].lower() != "atc 5th":
            continue
        name = c["name"].split(";")[0].strip()
        if not name or ATC5_SKIP.search(name):
            continue
        targets = g.related(atc, ATC5_LINK)
        if len(targets) > 1:
            targets = [t for t in targets if _name_key(g.name(t)) == _name_key(name)]
        if len(targets) == 1:
            names.setdefault(targets[0], {}).setdefault(_name_key(name), name)
    out = {}
    for t, by_key in names.items():
        other = [n for k, n in by_key.items() if k != _name_key(g.name(t))]
        if len(other) == 1:
            out[t] = other
    return out


EXTRA_SYNONYMS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "input", "concept_synonyms.csv")


def extra_synonyms(path=EXTRA_SYNONYMS):
    """{concept id: [synonym]} from data/input/concept_synonyms.csv (optional)"""
    import csv
    out = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if (r.get("concept_id") or "").strip().isdigit() and (r.get("synonym") or "").strip():
                    out.setdefault(int(r["concept_id"]), []).append(r["synonym"].strip())
    return out


def select_concepts(graph_path=GRAPH_PATH):
    """[(concept_id, dense texts, lexical-only texts, payload)] for the concepts in the collection."""
    from .vocab_graph import VocabGraph
    g = VocabGraph(graph_path)
    a = g._a
    vocab = np.array(g._tables["vocab"])[a["vocab_code"]]
    std = np.array(g._tables["std"])[a["std_code"]]
    cls = np.array(g._tables["class"])[a["class_code"]]
    keep = np.isin(vocab, list(VOCABS)) & (np.isin(std, ["S", "C"]) | np.isin(vocab, list(NON_STANDARD_INCLUDED)))
    keep &= ~np.isin(vocab, ["RxNorm", "RxNorm Extension"]) | np.isin(cls, list(RXNORM_KEEP_CLASSES))
    keep &= ~g.deprecated
    has_answers = set(g.relations_sources("Has Answer")) | set(g.relations_sources("Has precoord pair"))
    extra = atc5_ingredient_synonyms(g) if atc5_synonyms_enabled() else {}
    for cid, names in extra_synonyms().items():
        extra[cid] = names + extra.get(cid, [])
    out = []
    for k in np.flatnonzero(keep):
        cid = int(g.ids[k])
        c = g.concept(cid)
        dense, lexical_only = concept_texts(c["name"], extra.get(cid, []) + c["synonyms"])
        payload = {"concept_id": cid, "name": c["name"], "code": c["code"], "vocab": c["vocab"].lower(),
                   "domain": c["domain"].lower(), "concept_class": c["class"].lower(),
                   "standard": c["std"] or "N", "has_answers": cid in has_answers, "synonyms": dense[1:]}
        out.append((cid, dense, lexical_only, payload))
    return out


# ---------- dense encoders ----------
class Encoder:
    def __init__(self, model_id, max_len, pooling, device=None):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.device = device or ("mps" if torch.backends.mps.is_available() else
                                 "cuda" if torch.cuda.is_available() else "cpu")
        cache = os.path.join("resources", "models")
        self.tok = AutoTokenizer.from_pretrained(model_id, cache_dir=cache)
        self.model = AutoModel.from_pretrained(model_id, cache_dir=cache).to(self.device).eval()
        self.max_len, self.pooling = max_len, pooling

    def __call__(self, texts, batch=256):
        out = []
        with self.torch.no_grad():
            for s in range(0, len(texts), batch):
                x = self.tok(texts[s:s + batch], padding=True, truncation=True, max_length=self.max_len,
                             return_tensors="pt").to(self.device)
                h = self.model(**x).last_hidden_state
                if self.pooling == "cls":
                    v = h[:, 0]
                else:
                    m = x["attention_mask"].unsqueeze(-1).float()
                    v = (h * m).sum(1) / m.sum(1).clamp(min=1)
                out.append(self.torch.nn.functional.normalize(v, dim=-1).float().cpu().numpy())
        return np.vstack(out) if out else np.zeros((0, 768), np.float32)


# ---------- lexical (sparse) ----------
def _hasher():
    from sklearn.feature_extraction.text import HashingVectorizer
    return HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=HASH_FEATURES, alternate_sign=False,
                             norm=None, lowercase=True)


def fit_lexical(texts, path):
    h = _hasher()
    df = np.zeros(HASH_FEATURES, dtype=np.int64)
    for s in range(0, len(texts), 50_000):
        X = h.transform(texts[s:s + 50_000])
        X.data[:] = 1
        df += np.asarray(X.sum(axis=0)).ravel().astype(np.int64)
    n = len(texts)
    idf = (np.log((1 + n) / (1 + df)) + 1).astype(np.float32)
    idf[df < 2] = 0  # n-grams seen once carry no matching signal (as min_df=2 in the experiment)
    np.savez_compressed(path, idf=idf, n=n)
    return idf


class Lexical:
    def __init__(self, path):
        self.idf = np.load(path)["idf"]
        self.h = _hasher()

    def __call__(self, texts):
        X = self.h.transform(texts).tocsr()
        X.data = (1 + np.log(X.data)) * self.idf[X.indices]
        out = []
        for r in range(X.shape[0]):
            lo, hi = X.indptr[r], X.indptr[r + 1]
            idx, val = X.indices[lo:hi], X.data[lo:hi]
            nz = val > 0
            idx, val = idx[nz], val[nz]
            norm = float(np.sqrt((val ** 2).sum())) or 1.0
            out.append((idx.tolist(), (val / norm).tolist()))
        return out


def concept_lexical(lex, text_lists):
    """One sparse vector per concept: sum of its texts' L2-normalised vectors, renormalised."""
    flat = [t for ts in text_lists for t in ts]
    vecs = lex(flat)
    out, pos = [], 0
    for ts in text_lists:
        acc = {}
        for idx, val in vecs[pos:pos + len(ts)]:
            for i, v in zip(idx, val):
                acc[i] = acc.get(i, 0.0) + v
        pos += len(ts)
        norm = float(np.sqrt(sum(v * v for v in acc.values()))) or 1.0
        keys = sorted(acc)
        out.append((keys, [acc[i] / norm for i in keys]))
    return out


# ---------- Qdrant ----------
def client():
    from dotenv import load_dotenv
    from qdrant_client import QdrantClient
    from .manager import qdrant_api_key
    from .param import QDRANT_PORT, VECTOR_PATH
    load_dotenv(".env")
    return QdrantClient(url=VECTOR_PATH, port=QDRANT_PORT, https=True, timeout=300, api_key=qdrant_api_key())


def create(qc, name, recreate=False):
    from qdrant_client import models as m
    if qc.collection_exists(name):
        if not recreate:
            return
        qc.delete_collection(name)
    mv = m.MultiVectorConfig(comparator=m.MultiVectorComparator.MAX_SIM)
    qc.create_collection(
        name,
        vectors_config={k: m.VectorParams(size=768, distance=m.Distance.COSINE, on_disk=True, multivector_config=mv)
                        for k in MODELS},
        sparse_vectors_config={"lexical": m.SparseVectorParams(index=m.SparseIndexParams(on_disk=True))},
        quantization_config=m.ScalarQuantization(scalar=m.ScalarQuantizationConfig(
            type=m.ScalarType.INT8, quantile=0.99, always_ram=True)),
        hnsw_config=m.HnswConfigDiff(m=16, ef_construct=100),
        optimizers_config=m.OptimizersConfigDiff(indexing_threshold=0),  # index once, after the upload
        on_disk_payload=True,
    )
    for field, kind in (("concept_id", m.PayloadSchemaType.INTEGER), ("vocab", m.PayloadSchemaType.KEYWORD),
                        ("domain", m.PayloadSchemaType.KEYWORD), ("standard", m.PayloadSchemaType.KEYWORD),
                        ("concept_class", m.PayloadSchemaType.KEYWORD)):
        qc.create_payload_index(name, field, kind)


def _upload(qc, name, points):
    for attempt in range(5):
        try:
            qc.upsert(name, points=points, wait=False)
            return
        except Exception as e:  # network hiccup: retry the same request
            print(f"upload retry {attempt + 1}: {e}", flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"upload failed at concept {points[0].id}")


def build(name, limit=None, recreate=False, max_texts=500, block=4000):
    """embed all concepts and upload them to the collection"""
    from qdrant_client import models as m
    t0 = time.time()
    concepts = select_concepts()
    concepts.sort(key=lambda c: c[0])
    if limit:
        concepts = concepts[:limit]
    n_dense = sum(len(c[1]) for c in concepts)
    print(f"concepts {len(concepts):,}, dense texts {n_dense:,}, lexical-only texts "
          f"{sum(len(c[2]) for c in concepts):,} ({time.time() - t0:.0f} s)", flush=True)
    lex_path = os.path.join(VOCAB_DIR, f"{name}_lexical.npz")
    progress = os.path.join(VOCAB_DIR, f"{name}.progress")
    qc = client()
    if recreate:
        for p in (progress, lex_path):
            if os.path.exists(p):
                os.remove(p)
    create(qc, name, recreate)
    if not os.path.exists(lex_path):
        fit_lexical([t for c in concepts for t in c[1] + c[2]], lex_path)
    lex = Lexical(lex_path)
    enc = {k: Encoder(*v) for k, v in MODELS.items()}
    start = int(open(progress).read()) if os.path.exists(progress) else 0
    for s in range(start, len(concepts), block):
        part = concepts[s:s + block]
        flat = [t for c in part for t in c[1]]
        order = sorted(range(len(flat)), key=lambda i: len(flat[i]))  # similar lengths batch faster
        dense = {}
        for k, e in enc.items():
            v = e([flat[i] for i in order])
            dense[k] = np.empty_like(v)
            dense[k][order] = v
        sparse = concept_lexical(lex, [c[1] + c[2] for c in part])
        points, n_txt, pos = [], 0, 0
        for c, (idx, val) in zip(part, sparse):
            n = len(c[1])
            vec = {k: dense[k][pos:pos + n].tolist() for k in MODELS}
            vec["lexical"] = m.SparseVector(indices=idx, values=val)
            pos += n
            if points and n_txt + n > max_texts:
                _upload(qc, name, points)
                points, n_txt = [], 0
            points.append(m.PointStruct(id=c[0], vector=vec, payload=c[3]))
            n_txt += n
        if points:
            _upload(qc, name, points)
        with open(progress, "w") as f:
            f.write(str(s + len(part)))
        done = s + len(part)
        rate = (done - start) / max(time.time() - t0, 1)
        print(f"  {done:,}/{len(concepts):,} concepts, {rate:.0f}/s, eta {(len(concepts) - done) / max(rate, 1) / 60:.0f} min",
              flush=True)
    qc.update_collection(name, optimizer_config=m.OptimizersConfigDiff(indexing_threshold=20000))
    with open(os.path.join(VOCAB_DIR, f"{name}.json"), "w") as f:
        json.dump({"collection": name, "concepts": len(concepts), "dense_texts": n_dense, "models": MODELS,
                   "graph": GRAPH_PATH, "built": time.strftime("%Y-%m-%d %H:%M")}, f, indent=1)
    print(f"done in {(time.time() - t0) / 60:.0f} min; indexing continues on the server", flush=True)


def update_concepts(name, concept_ids):
    """re-embed and replace only the given concepts"""
    from qdrant_client import models as m
    lex_path = os.path.join(VOCAB_DIR, f"{name}_lexical.npz")
    if not os.path.exists(lex_path):
        raise SystemExit(f"{lex_path} is missing: copy it from where the collection was built")
    wanted = set(int(i) for i in concept_ids)
    part = [c for c in select_concepts() if c[0] in wanted]
    missing = wanted - {c[0] for c in part}
    if missing:
        raise SystemExit(f"not among the collection's concepts: {sorted(missing)}")
    qc = client()
    if not qc.collection_exists(name):
        raise SystemExit(f"collection {name} does not exist")
    enc = {k: Encoder(*v) for k, v in MODELS.items()}
    flat = [t for c in part for t in c[1]]
    dense = {k: e(flat) for k, e in enc.items()}
    sparse = concept_lexical(Lexical(lex_path), [c[1] + c[2] for c in part])
    points, pos = [], 0
    for c, (idx, val) in zip(part, sparse):
        n = len(c[1])
        vec = {k: dense[k][pos:pos + n].tolist() for k in MODELS}
        vec["lexical"] = m.SparseVector(indices=idx, values=val)
        pos += n
        points.append(m.PointStruct(id=c[0], vector=vec, payload=c[3]))
        print(f"  {c[0]} {c[1][0]!r}: texts {c[1]}", flush=True)
    qc.upsert(name, points=points, wait=True)
    print(f"updated {len(points)} concepts in {name}", flush=True)


# ---------- search ----------
RRF_K = 61  # Qdrant counts ranks from 0: k=61 equals the k=60 used in the storage test
HNSW_EF = 512
DEPTH = 50


class ConceptSearch:
    """search the collection, returns [(concept_id, payload, score)]"""

    def __init__(self, name, qc=None):
        self.name = name
        self.qc = qc or client()
        self.enc = {k: Encoder(*v) for k, v in MODELS.items()}
        self.lex = Lexical(os.path.join(VOCAB_DIR, f"{name}_lexical.npz"))

    def ranked(self, query, k=DEPTH, query_filter=None):
        from qdrant_client import models as m
        params = m.SearchParams(hnsw_ef=HNSW_EF, quantization=m.QuantizationSearchParams(rescore=True, oversampling=2.0))
        pre = [m.Prefetch(query=[self.enc[v]([query])[0].tolist()], using=v, limit=DEPTH, filter=query_filter,
                          params=params) for v in MODELS]
        idx, val = self.lex([query])[0]
        if idx:
            pre.append(m.Prefetch(query=m.SparseVector(indices=idx, values=val), using="lexical", limit=DEPTH,
                                  filter=query_filter))
        fusion = m.RrfQuery(rrf=m.Rrf(k=RRF_K))  # needs qdrant-client >= 1.16
        res = self.qc.query_points(self.name, prefetch=pre, query=fusion, limit=k, with_payload=True)
        return [(int(p.id), p.payload, p.score) for p in res.points]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--collection", required=True)
    ap.add_argument("--limit", type=int, default=None, help="first N concepts only (smoke test)")
    ap.add_argument("--recreate", action="store_true")
    ap.add_argument("--max-texts", type=int, default=500, help="texts per upload request (32 MB server limit)")
    ap.add_argument("--only", default=None, help="comma-separated concept ids: re-embed and replace only these "
                                                "in an existing collection")
    a = ap.parse_args()
    if a.only:
        update_concepts(a.collection, [i for i in a.only.replace(" ", "").split(",") if i])
        return
    build(a.collection, a.limit, a.recreate, a.max_texts)


if __name__ == "__main__":
    main()
