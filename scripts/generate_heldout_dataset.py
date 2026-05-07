"""Generate held-out yes/no datasets for a single relation.

Used for evaluating fine-tuned models on relations not seen during training
(e.g. `pos`, `depth`). Mirrors the format of generate_dataset.py but allows
specifying the relation and respects the entity-pool size cap.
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


COMB = [(True, True), (True, False), (False, True), (False, False)]


def _max_n_for_relation(reln: str) -> int | None:
    pool_key = RELATION_ENTITY_DEFAULTS.get(reln, "names")
    if pool_key == "names":
        return None
    return len(_load_entity_pools().get(pool_key, []))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--reln", required=True, help="Relation type, e.g. depth, pos")
    p.add_argument("--output-dir", type=Path, default=Path("./data/datasets"))
    p.add_argument(
        "--n-values",
        type=int,
        nargs="+",
        default=[4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048],
    )
    p.add_argument("--samples-per-n", type=int, default=100)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument(
        "--shuffle-names-display",
        action="store_true",
        help="Shuffle the names list shown in the prompt so it does NOT match "
             "the linear-chain order. Removes the 'names list reveals the answer' leak.",
    )
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)

    max_n = _max_n_for_relation(args.reln)
    n_values = [n for n in args.n_values if max_n is None or n <= max_n]
    print(f"Relation '{args.reln}' max_n={max_n}, using n={n_values}")

    org_records: list[dict] = []
    eqv_records: list[dict] = []

    for is_fwd, ans in COMB:
        for n in n_values:
            min_distance = max(1, int(0.2 * n))
            for _ in range(args.samples_per_n):
                org_q, eqv_q, _, ans_bool = generate_order_question(
                    n,
                    entity_types="auto",
                    reln=args.reln,
                    is_fwd=is_fwd,
                    answer=ans,
                    min_distance=min(n - 1, min_distance),
                    shuffle_names_display=args.shuffle_names_display,
                )
                ans_str = "yes" if ans_bool else "no"
                org_records.append({"question": org_q, "answer": ans_str, "is_fwd": is_fwd, "num_elements": n})
                eqv_records.append({"question": eqv_q, "answer": ans_str, "is_fwd": is_fwd, "num_elements": n})

    # Match the existing filename scheme so analyze.py's parse_dataset_settings works.
    # original_questions_<reln>_base2_maxExpX_minExpY.jsonl  -> we emit a custom prefix.
    n_min, n_max = min(n_values), max(n_values)
    leak_tag = "_shufnames" if args.shuffle_names_display else ""
    suffix = f"{args.reln}_minN{n_min}_maxN{n_max}{leak_tag}.jsonl"
    org_path = args.output_dir / f"original_questions_{suffix}"
    eqv_path = args.output_dir / f"equivalent_questions_{suffix}"

    with open(org_path, "w") as f:
        for r in org_records:
            f.write(json.dumps(r) + "\n")
    with open(eqv_path, "w") as f:
        for r in eqv_records:
            f.write(json.dumps(r) + "\n")

    print(f"Wrote {len(org_records):,} rows -> {org_path}")
    print(f"Wrote {len(eqv_records):,} rows -> {eqv_path}")


if __name__ == "__main__":
    main()
