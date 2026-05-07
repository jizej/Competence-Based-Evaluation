"""Generate paired datasets at varying transformation distances.

Produces original + equivalent question pairs where the equivalent
differs from the original by a controlled fraction of relation flips.
This allows plotting consistency vs. transformation distance.

Usage:
    python generate_distance_sweep.py --num-elements 8 --samples 100
    python generate_distance_sweep.py --num-elements 8 16 32 --samples 50
"""

import argparse
import json
from pathlib import Path

from invariance_bench.question_generation import (
    get_linear_ordering,
    sample_equivalent_ordering,
    _generate_question_with_fixed_entities,
)

DISTANCE_FRACTIONS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
COMB = [(True, True), (True, False), (False, True), (False, False)]


def generate_distance_sweep(num_elements: int, samples_per_comb: int, output_dir: Path):
    """Generate paired datasets for each distance fraction."""
    output_dir.mkdir(parents=True, exist_ok=True)

    for frac in DISTANCE_FRACTIONS:
        min_dist = max(1, int(frac * (num_elements - 1))) if frac > 0 else 0
        tag = f"n{num_elements}_dist{frac:.1f}"

        org_questions = []
        eqv_questions = []

        for is_fwd, answer in COMB:
            for _ in range(samples_per_comb):
                ordering = get_linear_ordering(num_elements, [], 'names')

                first_name = ordering.names[ordering.relns[0].src]
                last_name = ordering.names[ordering.relns[-1].dest]

                org_q = _generate_question_with_fixed_entities(
                    ordering, is_fwd, answer, 'names', 'pos', first_name, last_name
                )

                if min_dist == 0:
                    # Distance 0: same ordering, different shuffle only
                    eqv_q = _generate_question_with_fixed_entities(
                        ordering, is_fwd, answer, 'names', 'pos', first_name, last_name
                    )
                else:
                    eqv_order = sample_equivalent_ordering(ordering, min_distance=min_dist)
                    eqv_q = _generate_question_with_fixed_entities(
                        eqv_order, is_fwd, answer, 'names', 'pos', first_name, last_name
                    )

                record = {
                    "answer": "yes" if answer else "no",
                    "is_fwd": is_fwd,
                    "num_elements": num_elements,
                    "distance_fraction": frac,
                    "min_distance": min_dist,
                }
                org_questions.append({**record, "question": org_q})
                eqv_questions.append({**record, "question": eqv_q})

        org_path = output_dir / f"original_{tag}.jsonl"
        eqv_path = output_dir / f"equivalent_{tag}.jsonl"

        with open(org_path, "w") as f:
            for q in org_questions:
                f.write(json.dumps(q) + "\n")

        with open(eqv_path, "w") as f:
            for q in eqv_questions:
                f.write(json.dumps(q) + "\n")

        print(f"  {tag}: {len(org_questions)} pairs (min_distance={min_dist})")


def main():
    parser = argparse.ArgumentParser(description="Generate distance sweep datasets")
    parser.add_argument("--num-elements", type=int, nargs="+", default=[8, 16, 32],
                        help="Number of elements to generate for")
    parser.add_argument("--samples", type=int, default=100,
                        help="Samples per (is_fwd, answer) combination per distance")
    parser.add_argument("--output-dir", type=str, default="data/datasets/distance_sweep",
                        help="Output directory")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    for n in args.num_elements:
        print(f"Generating distance sweep for num_elements={n}")
        generate_distance_sweep(n, args.samples, output_dir)

    print(f"\nDone. Files written to {output_dir}/")


if __name__ == "__main__":
    main()
