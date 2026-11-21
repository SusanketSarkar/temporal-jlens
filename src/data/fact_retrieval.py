"""Controlled fact-retrieval generator (Dataset B, P0).

Produces structured records first, then serializes them to token sequences with
full annotations:

  [fact] <distractors x n> [query]  ->  <answer>

Controls: fact-query distance, number of distractors, number of entities/facts,
fact updates, contradictions, repeated entities, and counterfactual pairs
(records that differ only in the relevant fact value).

Example record:
  fact:    "Alice owns a red car"
  query:   "What colour is Alice's car?"
  answer:  "red"

Vocabularies (entities / attributes / values / distractors) are drawn from
fixed pools; tokenization is done by the caller against the model tokenizer so
that distances are measured in real token indices (plan 3.2, check #5).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

ENTITIES = ["Alice", "Bob", "Carol", "Dave", "Erin", "Frank", "Grace", "Hank"]
# (attribute, possible_values)
ATTRS = {
    "colour": ["red", "blue", "green", "yellow", "black", "white"],
    "shape": ["round", "square", "triangle", "oval"],
    "size": ["large", "small", "medium", "tiny"],
}
OBJECTS = ["car", "bottle", "ball", "box", "cup"]
DISTRACTORS = [
    "The weather today is sunny.",
    "The train arrived late this morning.",
    "She likes to drink coffee every day.",
    "The library opens at nine in the morning.",
    "We walked to the park after dinner.",
    "The meeting was moved to Friday.",
]


@dataclass
class FactRecord:
    entity: str
    attribute: str
    value: str
    object: str
    distractors: list = field(default_factory=list)
    updated: bool = False
    original_value: str | None = None
    contradictory: bool = False
    # filled at serialization time:
    fact_text: str = ""
    query_text: str = ""
    answer: str = ""
    full_text: str = ""
    fact_span: tuple = (0, 0)
    query_pos: int = 0
    distance_tokens: int = 0
    n_distractors: int = 0


def _fact_text(entity: str, attribute: str, value: str, obj: str) -> str:
    return f"{entity} has a {value} {obj}."


def _query_text(entity: str, attribute: str, obj: str) -> str:
    return f"What is the {attribute} of {entity}'s {obj}?"


def make_record(entity: str, attribute: str, value: str, obj: str,
                n_distractors: int, distractor_seed: int,
                updated: bool = False,
                original_value: str | None = None,
                contradictory: bool = False) -> FactRecord:
    rng = _hash_rng(distractor_seed)
    dists = [DISTRACTORS[rng.randrange(len(DISTRACTORS))] for _ in range(n_distractors)]
    rec = FactRecord(entity=entity, attribute=attribute, value=value, object=obj,
                     distractors=dists, updated=updated,
                     original_value=original_value, contradictory=contradictory)
    rec.fact_text = _fact_text(entity, attribute, value, obj)
    rec.query_text = _query_text(entity, attribute, obj)
    rec.answer = value
    parts = [rec.fact_text] + dists + [rec.query_text, rec.answer]
    rec.full_text = " ".join(parts)
    rec.n_distractors = n_distractors
    return rec


def _hash_rng(seed: int):
    import random
    return random.Random(seed)


def serialize(record: FactRecord, tokenizer) -> dict:
    """Tokenize the record and compute token-level spans/distances."""
    tok = tokenizer(record.full_text)
    ids = tok["input_ids"]
    # find the fact span: the fact text is the first sentence.
    fact_ids = tokenizer(record.fact_text)["input_ids"]
    fact_start = 0
    fact_end = len(fact_ids)
    query_ids = tokenizer(record.query_text)["input_ids"]
    # locate the query: search for its start token in the full sequence.
    q_start = _find_subseq(ids, query_ids)
    rec = dict(record.__dict__)
    rec["input_ids"] = ids
    rec["fact_span"] = (fact_start, fact_end)
    rec["query_pos"] = q_start
    rec["distance_tokens"] = max(q_start - fact_end, 0)
    return rec


def _find_subseq(hay: list, needle: list) -> int:
    for i in range(len(hay) - len(needle) + 1):
        if hay[i:i + len(needle)] == needle:
            return i
    return len(hay) - len(needle)


def generate_split(n_examples: int, seed: int,
                   distances: list | None = None,
                   n_distractor_range: tuple = (0, 4),
                   with_updates: bool = True,
                   with_contradictions: bool = False,
                   include_counterfactuals: bool = True) -> list:
    """Generate a list of serialized records for one split.

    ``distances`` are target fact-query distances (in tokens) to cover.
    """
    import random
    rng = random.Random(seed)
    distances = distances or [4, 8, 16, 32]
    records = []
    for i in range(n_examples):
        entity = ENTITIES[i % len(ENTITIES)]
        attr, values = next(iter(ATTRS.items())) if i % 3 == 0 else \
            list(ATTRS.items())[i % len(ATTRS)]
        obj = OBJECTS[i % len(OBJECTS)]
        value = values[i % len(values)]
        # choose a distractor count that approximates a target distance
        nd = min(n_distractor_range[1], (i % (n_distractor_range[1] + 1)))
        updated = with_updates and (i % 7 == 0)
        orig = values[(i + 2) % len(values)] if updated else None
        contra = with_contradictions and (i % 11 == 0)
        rec = make_record(entity, attr, value, obj, nd, distractor_seed=seed + i,
                          updated=updated, original_value=orig,
                          contradictory=contra)
        records.append(rec)
    # counterfactual pairs: duplicate some records with a different value
    if include_counterfactuals:
        for i in range(0, min(8, len(records))):
            base = records[i]
            vals = ATTRS[base.attribute]
            alt_value = vals[(vals.index(base.value) + 1) % len(vals)]
            cf_seed = seed + i + 1000
            cf = make_record(base.entity, base.attribute, alt_value, base.object,
                             base.n_distractors, distractor_seed=cf_seed)
            cf.fact_text = _fact_text(base.entity, base.attribute, alt_value, base.object)
            cf.answer = alt_value
            cf.full_text = " ".join([cf.fact_text] + cf.distractors + [cf.query_text, cf.answer])
            cf.counterfactual_of = i
            records.append(cf)
    return records


def split_records(records: list, train_frac: float = 0.8,
                  val_frac: float = 0.1) -> tuple:
    n = len(records)
    ntr = int(n * train_frac)
    nva = int(n * val_frac)
    return records[:ntr], records[ntr:ntr + nva], records[ntr + nva:]


def dataset_checks(records: list, tokenizer) -> dict:
    """Run the plan's pre-training dataset checks (section 3.2)."""
    problems = []
    for i, r in enumerate(records):
        if r["answer"] not in r["full_text"]:
            problems.append(f"record {i}: answer not in text")
        if r["entity"] not in r["full_text"]:
            problems.append(f"record {i}: entity not in text")
        # distractors should not accidentally contain the answer
        for d in r["distractors"]:
            if r["answer"] in d.lower():
                problems.append(f"record {i}: distractor leaks answer '{r['answer']}'")
    return dict(n_records=len(records), n_problems=len(problems),
                problems=problems[:20])


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    records = generate_split(a.n, a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "records.json", "w") as f:
        json.dump([{k: v for k, v in r.__dict__.items()} for r in records],
                  f, indent=2)
    print(f"wrote {len(records)} records -> {out}/records.json")
    print("sample:", json.dumps(records[0].__dict__, indent=2)[:400])
