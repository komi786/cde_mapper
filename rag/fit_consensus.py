"""Fit per-LLM reliability and the accept threshold for consensus ranking.

Reads the ballots logged by ``llm_chain.consensus_rank`` (``param.CONSENSUS_LOG_FILE``).

With ``--gold`` (a ``cui||mention`` file, e.g. a public benchmark query file or reviewed
mappings exported in the same format) reliability is each LLM's accuracy against gold,
and the accept threshold is calibrated for ``--target_precision`` on a held-out half.
Without gold, reliability is estimated from agreement between the LLMs.

    python -m rag.fit_consensus --gold data/eval_datasets/original_bc5cdr-disease/test_queries.txt
"""

import argparse
import json

from .consensus import (
    DEFAULT_MIN_AGREEMENT,
    Ballot,
    aggregate,
    calibrate_accept_threshold,
    estimate_reliability,
    estimate_reliability_unsupervised,
    save_reliability,
)
from .param import CONSENSUS_LOG_FILE, CONSENSUS_RELIABILITY_FILE
from .utils import normalize_label


def load_ballot_log(path):
    records, queries = [], []
    with open(path) as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            keys = list(dict.fromkeys(key for key, _ in entry["candidates"]))
            records.append(([Ballot.from_dict(b) for b in entry["ballots"]], keys))
            queries.append(entry["query"])
    return records, queries


def load_gold(path):
    """``cui||mention`` lines -> {normalised mention: set of lower-cased ids}."""
    gold = {}
    with open(path) as file:
        for line in file:
            parts = line.strip().split("||")
            if len(parts) >= 2:
                ids = {cui.strip().lower() for cui in parts[0].split("|") if cui.strip()}
                gold.setdefault(normalize_label(parts[1]), set()).update(ids)
    return gold


def gold_keys_for(keys, gold_ids):
    # candidate keys are concept sids; public datasets store several CUIs as "c1|c2"
    return {key for key in keys if set(str(key).lower().split("|")) & gold_ids}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log", default=CONSENSUS_LOG_FILE, help="ballot log (JSONL)")
    parser.add_argument("--gold", default=None, help="cui||mention gold file")
    parser.add_argument("--output", default=CONSENSUS_RELIABILITY_FILE, help="reliability JSON to write")
    parser.add_argument("--target_precision", type=float, default=0.95)
    parser.add_argument("--min_agreement", type=float, default=DEFAULT_MIN_AGREEMENT)
    args = parser.parse_args()

    records, queries = load_ballot_log(args.log)
    print(f"Loaded {len(records)} logged queries from {args.log}")

    if args.gold:
        gold_map = load_gold(args.gold)
        labelled = [
            (record, gold_keys_for(record[1], gold_map[normalize_label(query)]))
            for record, query in zip(records, queries)
            if normalize_label(query) in gold_map
        ]
        print(f"{len(labelled)} queries have gold labels")
        # fit on one half, calibrate on the other, so the threshold is not optimistic
        fit_part = labelled[0::2] if len(labelled) >= 20 else labelled
        calibration_part = labelled[1::2] if len(labelled) >= 20 else labelled
        reliability = estimate_reliability([r for r, _ in fit_part], [g for _, g in fit_part])
        results = [
            aggregate(ballots, keys, reliability, min_agreement=args.min_agreement)
            for (ballots, keys), _ in calibration_part
        ]
        calibration = calibrate_accept_threshold(
            results, [g for _, g in calibration_part], args.target_precision, args.min_agreement
        )
        print(f"Calibration (target precision {args.target_precision}): {calibration}")
        print("Set param.CONSENSUS_ACCEPT_THRESHOLD to the threshold above.")
    else:
        reliability = estimate_reliability_unsupervised(records)

    save_reliability(reliability, args.output)
    print(f"Reliability: {reliability}")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
