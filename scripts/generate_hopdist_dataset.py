"""Generate paired datasets with varying query hop distances.

This isolates multi-hop reasoning ability from problem size by fixing n
and varying how many hops apart the queried entities are.

Usage:
    python generate_hopdist_dataset.py --num-elements 16 --samples 100
    python generate_hopdist_dataset.py --num-elements 32 64 --samples 50
"""

import argparse
import json
from pathlib import Path

from invariance_bench.question_generation import generate_order_question

COMB = [(True, True), (True, False), (False, True), (False, False)]


def generate_hopdist_dataset(num_elements: int, samples_per_comb: int, output_dir: Path):
    """Generate paired datasets for each query hop distance at fixed n."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Distances: 1, 2, 4, 8, ... up to n-1 (powers of 2), plus n-1 itself
    distances = []
    d = 1
    while d < num_elements - 1:
        distances.append(d)
        d *= 2
    if num_elements - 1 not in distances:
        distances.append(num_elements - 1)

    for dist in distances:
        tag = f"n{num_elements}_hops{dist}"

        org_questions = []
        eqv_questions = []

        for is_fwd, answer in COMB:
            for _ in range(samples_per_comb):
                q = generate_order_question(
                    num_elements,
                    is_fwd=is_fwd,
                    answer=answer,
                    min_distance=min(num_elements - 1, max(1, int(0.2 * (num_elements - 1)))),
                    query_distance=dist,
                )

                record = {
                    "answer": "yes" if q[3] else "no",
                    "is_fwd": q[2],
                    "num_elements": num_elements,
                    "query_distance": dist,
                }
                org_questions.append({**record, "question": q[0]})
                eqv_questions.append({**record, "question": q[1]})

        org_path = output_dir / f"original_{tag}.jsonl"
        eqv_path = output_dir / f"equivalent_{tag}.jsonl"

        with open(org_path, "w") as f:
            for q in org_questions:
                f.write(json.dumps(q) + "\n")

        with open(eqv_path, "w") as f:
            for q in eqv_questions:
                f.write(json.dumps(q) + "\n")

        print(f"  {tag}: {len(org_questions)} pairs")


def main():
    parser = argparse.ArgumentParser(description="Generate hop-distance sweep datasets")
    parser.add_argument("--num-elements", type=int, nargs="+", default=[16, 32, 64],
                        help="Number of elements (fixed per sweep)")
    parser.add_argument("--samples", type=int, default=100,
                        help="Samples per (is_fwd, answer) combination per distance")
    parser.add_argument("--output-dir", type=str, default="data/datasets/hopdist_sweep",
                        help="Output directory")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    for n in args.num_elements:
        print(f"Generating hop-distance sweep for n={n}")
        generate_hopdist_dataset(n, args.samples, output_dir)

    print(f"\nDone. Files written to {output_dir}/")


if __name__ == "__main__":
    main()
