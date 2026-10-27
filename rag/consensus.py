"""Reliability-weighted consensus for choosing a concept from retrieved candidates.

Replaces the plain average in ``llm_chain.calculate_belief_scores``, which divides every
score by the best score of the query: when all candidates score 3/10 the best one still
gets belief 1.0 and passes any threshold. It also keys votes by whatever text the LLM
returned and treats two prompts of the same model as independent voters.

How a decision is made
1. Ground: every LLM answer is matched back to a retrieved candidate (same normalised
   label, or near-identical with equal numbers). Answers that match nothing are counted
   as hallucinations of that model.
2. Ballot: each prompt run becomes a ballot of absolute scores in [0, 1] plus a
   "none of these" option (NULL) scored ``1 - best score``, so a query whose candidates
   are all poor puts its mass on NULL instead of on the least bad candidate.
3. Model opinion: all ballots of one model (ranking and link-prediction prompts, several
   samples with shuffled candidate order) are averaged into one distribution, so a model
   asked five times cannot outvote two other models. Its weight is the log-odds of its
   reliability, scaled by its self-consistency and its hallucination rate.
4. Pool: model opinions and non-LLM signals (lexical similarity, retrieval score) are
   combined with a weighted linear opinion pool. Signals cannot vote for NULL.
5. Decide: ``confidence = P(top) - max(P(second), P(NULL))``.
   reject  - NULL is at least as likely as the top candidate,
   accept  - confidence >= accept_threshold and enough weighted models agree,
   review  - everything else (route to a human).
   ``calibrate_accept_threshold`` picks the threshold from gold data for a target precision.

Reliability per model comes from gold labels (``estimate_reliability``: public benchmark
datasets or human-reviewed mappings) or, without labels, from leave-one-out agreement
with the other models (``estimate_reliability_unsupervised``).
"""

import json
import math
import os
from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from rapidfuzz import fuzz

from .utils import NUMBER_PATTERN, normalize_label

NULL = "__none__"

# link-prediction relationship -> score in [0, 1]
RELATIONSHIP_SCORES = {
    "exact match": 1.0,
    "synonym": 1.0,
    "highly relevant": 0.7,
    "partially relevant": 0.4,
    "not relevant": 0.0,
}
# fuzz.ratio needed to ground an LLM answer onto a candidate label
GROUNDING_CUTOFF = 95.0
# reliability assumed for a model / signal without fitted reliability
DEFAULT_MODEL_RELIABILITY = 0.75
DEFAULT_SIGNAL_RELIABILITY = 0.6
SIGNAL_PREFIX = "signal:"
# reliabilities are clipped so every voter keeps a small positive weight
MIN_RELIABILITY = 0.55
MAX_RELIABILITY = 0.99
# uncalibrated defaults; replace with calibrate_accept_threshold() on gold data
DEFAULT_ACCEPT_THRESHOLD = 0.25
DEFAULT_MIN_AGREEMENT = 0.6


@dataclass
class Ballot:
    """Scores one voter gave in one prompt run, keyed by candidate key."""

    model: str
    scores: Dict[str, float] = field(default_factory=dict)
    hallucinated: int = 0
    answered: int = 0
    allow_null: bool = True

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "scores": self.scores,
            "hallucinated": self.hallucinated,
            "answered": self.answered,
            "allow_null": self.allow_null,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Ballot":
        return cls(**data)


@dataclass
class ConsensusResult:
    ranking: List[Tuple[str, float]]  # candidate keys with pooled probability, best first
    null_probability: float
    confidence: float
    agreement: float
    decision: str  # "accept" | "review" | "reject"
    model_weights: Dict[str, float]

    @property
    def top(self) -> Optional[str]:
        return self.ranking[0][0] if self.ranking else None


# ---------------------------------------------------------------- grounding

def build_label_index(candidates: Sequence[Tuple[str, str]]) -> Dict[str, List[str]]:
    """Map normalised label -> candidate keys. ``candidates`` is ``[(key, label), ...]``;
    several keys may share a label (e.g. the same term in SNOMED and LOINC)."""
    index: Dict[str, List[str]] = {}
    for key, label in candidates:
        keys = index.setdefault(normalize_label(label), [])
        if key not in keys:
            keys.append(key)
    return index


def ground_answer(answer, label_index: Dict[str, List[str]]) -> List[str]:
    """Candidate keys an LLM answer refers to; empty when it matches no candidate."""
    if answer is None:
        return []
    norm = normalize_label(str(answer))
    if norm in label_index:
        return label_index[norm]
    numbers = set(NUMBER_PATTERN.findall(norm))
    best_keys, best_score = [], GROUNDING_CUTOFF
    for label, keys in label_index.items():
        score = fuzz.ratio(norm, label)
        if score >= best_score and set(NUMBER_PATTERN.findall(label)) == numbers:
            best_keys, best_score = keys, score
    return best_keys


def _parse_score(value) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _add_vote(ballot: Ballot, answer, score: Optional[float], label_index) -> None:
    if score is None:
        return
    ballot.answered += 1
    keys = ground_answer(answer, label_index)
    if not keys:
        ballot.hallucinated += 1
        return
    score = min(1.0, max(0.0, score))
    for key in keys:
        # an answer repeated in one run counts once, with its best score
        ballot.scores[key] = max(ballot.scores.get(key, 0.0), score)


def ballot_from_ranking(model: str, results: Iterable[dict], label_index) -> Ballot:
    """Ranking prompt output: ``[{"answer": label, "score": 0..10}, ...]``."""
    ballot = Ballot(model=model)
    for item in results or []:
        if isinstance(item, dict):
            score = _parse_score(item.get("score"))
            _add_vote(ballot, item.get("answer"), None if score is None else score / 10.0, label_index)
    return ballot


def ballot_from_link_prediction(model: str, results: Iterable[dict], label_index) -> Ballot:
    """Link-prediction prompt output: ``[{"answer": label, "relationship": ...}, ...]``."""
    ballot = Ballot(model=model)
    for item in results or []:
        if isinstance(item, dict):
            relationship = str(item.get("relationship", "")).strip().lower()
            _add_vote(ballot, item.get("answer"), RELATIONSHIP_SCORES.get(relationship), label_index)
    return ballot


def signal_ballot(name: str, scores: Dict[str, float]) -> Ballot:
    """Non-LLM evidence (scores in [0, 1]); it ranks candidates but never votes for NULL."""
    return Ballot(model=f"{SIGNAL_PREFIX}{name}", scores=dict(scores), allow_null=False)


def lexical_scores(query: str, candidates: Sequence[Tuple[str, str]]) -> Dict[str, float]:
    norm_query = normalize_label(query)
    scores: Dict[str, float] = {}
    for key, label in candidates:
        score = fuzz.ratio(norm_query, normalize_label(label)) / 100.0
        scores[key] = max(scores.get(key, 0.0), score)
    return scores


# ---------------------------------------------------------------- aggregation

def ballot_distribution(ballot: Ballot, keys: Sequence[str]) -> Optional[Dict[str, float]]:
    values = {key: min(1.0, max(0.0, ballot.scores.get(key, 0.0))) for key in keys}
    best = max(values.values(), default=0.0)
    values[NULL] = (1.0 - best) if ballot.allow_null else 0.0
    total = sum(values.values())
    if total <= 0:
        return None
    return {key: value / total for key, value in values.items()}


def _argmax(distribution: Dict[str, float], keys: Sequence[str]) -> str:
    # ties go to NULL first, then to the earlier (better retrieved) candidate
    order = [NULL] + list(keys)
    return max(order, key=lambda key: (distribution.get(key, 0.0), -order.index(key)))


def _logit(probability: float) -> float:
    probability = min(MAX_RELIABILITY, max(MIN_RELIABILITY, probability))
    return math.log(probability / (1.0 - probability))


def _default_reliability(model: str) -> float:
    return DEFAULT_SIGNAL_RELIABILITY if model.startswith(SIGNAL_PREFIX) else DEFAULT_MODEL_RELIABILITY


def model_opinions(ballots: Sequence[Ballot], keys: Sequence[str]) -> Dict[str, dict]:
    """Average each model's ballots; report self-consistency and hallucination rate."""
    grouped: Dict[str, List[Ballot]] = {}
    for ballot in ballots:
        grouped.setdefault(ballot.model, []).append(ballot)
    opinions = {}
    for model, model_ballots in grouped.items():
        distributions = [d for d in (ballot_distribution(b, keys) for b in model_ballots) if d]
        if not distributions:
            continue
        mean = {
            key: sum(d[key] for d in distributions) / len(distributions)
            for key in list(keys) + [NULL]
        }
        tops = [_argmax(d, keys) for d in distributions]
        pairs = list(combinations(tops, 2))
        consistency = sum(a == b for a, b in pairs) / len(pairs) if pairs else 1.0
        answered = sum(b.answered for b in model_ballots)
        hallucination_rate = sum(b.hallucinated for b in model_ballots) / answered if answered else 0.0
        opinions[model] = {
            "distribution": mean,
            "consistency": consistency,
            "hallucination_rate": hallucination_rate,
        }
    return opinions


def aggregate(
    ballots: Sequence[Ballot],
    keys: Sequence[str],
    reliability: Optional[Dict[str, float]] = None,
    accept_threshold: float = DEFAULT_ACCEPT_THRESHOLD,
    min_agreement: float = DEFAULT_MIN_AGREEMENT,
) -> ConsensusResult:
    """Pool ballots over candidate ``keys`` (retrieval order, used to break ties)."""
    reliability = reliability or {}
    opinions = model_opinions(ballots, keys)
    weights = {}
    for model, opinion in opinions.items():
        base = _logit(reliability.get(model, _default_reliability(model)))
        weights[model] = (
            base * (0.5 + 0.5 * opinion["consistency"]) * (1.0 - opinion["hallucination_rate"])
        )
    total_weight = sum(weights.values())
    if not keys or total_weight <= 0:
        return ConsensusResult([], 1.0, 0.0, 0.0, "reject", weights)

    pooled = {
        key: sum(weights[m] * opinions[m]["distribution"][key] for m in opinions) / total_weight
        for key in list(keys) + [NULL]
    }
    ranking = sorted(
        ((key, pooled[key]) for key in keys),
        key=lambda item: (-item[1], list(keys).index(item[0])),
    )
    top_key, top_p = ranking[0]
    second_p = ranking[1][1] if len(ranking) > 1 else 0.0
    null_p = pooled[NULL]
    confidence = top_p - max(second_p, null_p)
    agreement = sum(
        weights[m] for m in opinions if _argmax(opinions[m]["distribution"], keys) == top_key
    ) / total_weight

    if top_p <= null_p:
        decision = "reject"
    elif confidence >= accept_threshold and agreement >= min_agreement:
        decision = "accept"
    else:
        decision = "review"
    return ConsensusResult(ranking, null_p, confidence, agreement, decision, weights)


# ---------------------------------------------------------------- reliability & calibration

def _model_top(ballots: Sequence[Ballot], keys: Sequence[str]) -> Dict[str, str]:
    return {m: _argmax(o["distribution"], keys) for m, o in model_opinions(ballots, keys).items()}


def estimate_reliability(
    records: Sequence[Tuple[Sequence[Ballot], Sequence[str]]], gold: Sequence[Set[str]]
) -> Dict[str, float]:
    """Per-model accuracy (Laplace smoothed) against gold candidate keys.

    ``records[i]`` is ``(ballots, keys)`` for query i and ``gold[i]`` its correct keys
    (empty set: no candidate is correct, so NULL is the right answer)."""
    correct: Dict[str, int] = {}
    seen: Dict[str, int] = {}
    for (ballots, keys), gold_keys in zip(records, gold):
        for model, top in _model_top(ballots, keys).items():
            seen[model] = seen.get(model, 0) + 1
            is_correct = top in gold_keys if gold_keys else top == NULL
            correct[model] = correct.get(model, 0) + int(is_correct)
    return {m: (correct.get(m, 0) + 1) / (seen[m] + 2) for m in seen}


def estimate_reliability_unsupervised(
    records: Sequence[Tuple[Sequence[Ballot], Sequence[str]]], iterations: int = 5
) -> Dict[str, float]:
    """Reliability without labels: each model's agreement with the consensus of the
    *other* models (leave-one-out), re-weighted for a few rounds. Needs >= 2 LLMs."""
    reliability: Dict[str, float] = {}
    for _ in range(iterations):
        agree: Dict[str, int] = {}
        seen: Dict[str, int] = {}
        for ballots, keys in records:
            tops = _model_top(ballots, keys)
            for model, top in tops.items():
                if model.startswith(SIGNAL_PREFIX):
                    continue
                others = [b for b in ballots if b.model != model]
                if not others:
                    continue
                consensus = aggregate(others, keys, reliability)
                reference = consensus.top if consensus.decision != "reject" else NULL
                seen[model] = seen.get(model, 0) + 1
                agree[model] = agree.get(model, 0) + int(top == reference)
        reliability = {m: (agree.get(m, 0) + 1) / (seen[m] + 2) for m in seen}
    return reliability


def calibrate_accept_threshold(
    results: Sequence[ConsensusResult],
    gold: Sequence[Set[str]],
    target_precision: float = 0.95,
    min_agreement: float = DEFAULT_MIN_AGREEMENT,
) -> dict:
    """Lowest confidence threshold whose auto-accepted mappings reach ``target_precision``
    on gold data. Returns ``{"threshold", "precision", "coverage"}``; threshold is None
    when no threshold reaches the target."""
    scored = sorted(
        (
            (r.confidence, bool(g) and r.top in g)
            for r, g in zip(results, gold)
            if r.top is not None and r.decision != "reject" and r.agreement >= min_agreement
        ),
        key=lambda item: -item[0],
    )
    best = {"threshold": None, "precision": None, "coverage": 0.0}
    correct = 0
    for index, (confidence, is_correct) in enumerate(scored, start=1):
        correct += int(is_correct)
        # only cut between different confidence values
        if index < len(scored) and scored[index][0] == confidence:
            continue
        precision = correct / index
        if precision >= target_precision:
            best = {"threshold": confidence, "precision": precision, "coverage": index / len(results)}
    return best


def save_reliability(reliability: Dict[str, float], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as file:
        json.dump(reliability, file, indent=2)


def load_reliability(path: Optional[str]) -> Dict[str, float]:
    if not path or not os.path.exists(path):
        return {}
    with open(path) as file:
        return {k: float(v) for k, v in json.load(file).items()}
