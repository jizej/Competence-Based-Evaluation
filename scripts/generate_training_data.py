"""Generate SFT training data for invariance fine-tuning.

Trains on a held-in set of fact-agnostic relations and writes a chat-formatted
JSONL ready for `trl`'s SFTTrainer. The held-out relations (`pos`, `depth`) are
NOT touched here — they remain the OOD evaluation surface, served by the
existing datasets in data/datasets/.

Design choices (see README and prior conversation):
- Only fact-agnostic relations are used, so the model can't exploit world
  knowledge to short-circuit the rules.
- n is skewed toward small values where the algorithm is actually learnable.
- Each ordering is expanded across (org/eqv) × (is_fwd) × (answer) to give
  the model exposure to flipped relations and both yes/no targets.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from invariance_bench.question_generation import (
    RELATION_ENTITY_DEFAULTS,
    _load_entity_pools,
    generate_order_question,
)


# Fact-agnostic relations only. `pos` and `depth` are held out for OOD eval.
# `pos` uses the unbounded `names` pool; `depth` uses `spatial_objects`.
TRAIN_RELATIONS = [
    "arrival",
    "priority",
    "proximity",
    "seniority",
    "spatial_lr",
    "spatial_ud",
]


def _max_n_for_relation(reln: str) -> int | None:
    """Return the max n a relation can support, or None if unbounded (uses `names`)."""
    pool_key = RELATION_ENTITY_DEFAULTS.get(reln, "names")
    if pool_key == "names":
        return None
    pools = _load_entity_pools()
    return len(pools.get(pool_key, []))

# n distribution skewed toward small values. (n, weight) pairs — the weight is
# the relative number of orderings sampled at that n.
N_DISTRIBUTION = [
    (4, 30),
    (8, 25),
    (16, 20),
    (32, 15),
    (64, 7),
    (128, 3),
]

# Each ordering yields 4 (is_fwd, answer) combinations × 2 forms (org, eqv) = 8 rows.
COMB = [(True, True), (True, False), (False, True), (False, False)]


def _expand_n_schedule(orderings_per_relation: int, max_n: int | None) -> list[int]:
    """Turn the (n, weight) distribution into a list of n's totaling roughly
    orderings_per_relation entries.

    If max_n is set, n's exceeding it are dropped and their weight is
    redistributed to the remaining buckets so the total count is preserved.
    """
    usable = [(n, w) for n, w in N_DISTRIBUTION if max_n is None or n <= max_n]
    if not usable:
        raise ValueError(f"max_n={max_n} excludes every bucket in N_DISTRIBUTION")
    total_weight = sum(w for _, w in usable)
    schedule: list[int] = []
    for n, w in usable:
        count = round(orderings_per_relation * w / total_weight)
        schedule.extend([n] * count)
    random.shuffle(schedule)
    return schedule


def _build_record(question: str, answer: str, system_prompt: str | None) -> dict:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": question})
    messages.append({"role": "assistant", "content": answer})
    return {"messages": messages}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./data/datasets"),
        help="Where to write train.jsonl / val.jsonl",
    )
    parser.add_argument(
        "--orderings-per-relation",
        type=int,
        default=5000,
        help="Unique orderings per held-in relation. Each yields 8 SFT rows.",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.05,
        help="Fraction of orderings held out as in-distribution validation.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--system-prompt",
        type=str,
        default="You are a helpful assistant. Answer logical reasoning questions concisely.",
        help="System prompt to bake into each record. Pass empty string to omit.",
    )
    parser.add_argument(
        "--filename-prefix",
        type=str,
        default="invariance_sft",
    )
    parser.add_argument(
        "--shuffle-names-display",
        action="store_true",
        help="Shuffle the names list shown in the prompt so it does NOT match "
             "the linear-chain order. Removes the names-list-reveals-the-answer leak.",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    system_prompt = args.system_prompt or None

    train_records: list[dict] = []
    val_records: list[dict] = []
    counts_per_relation: dict[str, dict[str, int]] = {}

    for reln in TRAIN_RELATIONS:
        max_n = _max_n_for_relation(reln)
        n_schedule = _expand_n_schedule(args.orderings_per_relation, max_n)
        n_train_split = int(len(n_schedule) * (1 - args.val_fraction))
        per_relation_train = 0
        per_relation_val = 0

        for idx, n in enumerate(n_schedule):
            is_val = idx >= n_train_split
            target = val_records if is_val else train_records
            min_distance = max(1, int(0.2 * n))

            for is_fwd, answer in COMB:
                org_q, eqv_q, _, ans_bool = generate_order_question(
                    n,
                    entity_types="auto",
                    reln=reln,
                    is_fwd=is_fwd,
                    answer=answer,
                    min_distance=min(n - 1, min_distance),
                    shuffle_names_display=args.shuffle_names_display,
                )
                ans_str = "yes" if ans_bool else "no"
                target.append(_build_record(org_q, ans_str, system_prompt))
                target.append(_build_record(eqv_q, ans_str, system_prompt))

            if is_val:
                per_relation_val += 1
            else:
                per_relation_train += 1

        counts_per_relation[reln] = {
            "orderings_train": per_relation_train,
            "orderings_val": per_relation_val,
        }
        print(
            f"{reln:12s}  train_orderings={per_relation_train:5d}  val_orderings={per_relation_val:5d}"
        )

    random.shuffle(train_records)
    random.shuffle(val_records)

    train_path = args.output_dir / f"{args.filename_prefix}_train.jsonl"
    val_path = args.output_dir / f"{args.filename_prefix}_val.jsonl"
    meta_path = args.output_dir / f"{args.filename_prefix}_meta.json"

    with open(train_path, "w") as f:
        for r in train_records:
            f.write(json.dumps(r) + "\n")
    with open(val_path, "w") as f:
        for r in val_records:
            f.write(json.dumps(r) + "\n")

    meta = {
        "train_relations": TRAIN_RELATIONS,
        "held_out_relations": ["pos", "depth"],
        "n_distribution": N_DISTRIBUTION,
        "orderings_per_relation": args.orderings_per_relation,
        "val_fraction": args.val_fraction,
        "seed": args.seed,
        "system_prompt": system_prompt,
        "shuffle_names_display": args.shuffle_names_display,
        "counts_per_relation": counts_per_relation,
        "total_train_rows": len(train_records),
        "total_val_rows": len(val_records),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print()
    print(f"Wrote {len(train_records):,} train rows -> {train_path}")
    print(f"Wrote {len(val_records):,} val rows   -> {val_path}")
    print(f"Wrote meta                              -> {meta_path}")


if __name__ == "__main__":
    main()
