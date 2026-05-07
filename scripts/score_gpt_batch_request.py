"""Score the batch request results."""

import argparse
import json
from pathlib import Path

from invariance_bench.eval_utils import load_dataset, parse_dataset_settings, score_and_write_results, make_output_paths


def load_batch_responses(path):
    """Load model responses from a batch output JSONL file."""
    responses = []
    with open(path, 'r') as f:
        for line in f:
            resp = json.loads(line)
            try:
                model_response = resp["response"]["body"]["choices"][0]["message"]["content"].strip().lower()
            except Exception:
                model_response = None
            responses.append(model_response)
    return responses


def main():
    parser = argparse.ArgumentParser(description="Score GPT batch request results.")
    parser.add_argument("--model", default="gpt-4o-mini", help="Model name (default: gpt-4o-mini)")
    parser.add_argument("--org-batch-response", required=True, help="Path to original batch response JSONL")
    parser.add_argument("--eqv-batch-response", required=True, help="Path to equivalent batch response JSONL")
    parser.add_argument("--org-dataset", default="./data/datasets/original_questions_base2_maxExp11_minExp2.jsonl",
                        help="Path to original questions JSONL")
    parser.add_argument("--eqv-dataset", default="./data/datasets/equivalent_questions_base2_maxExp11_minExp2.jsonl",
                        help="Path to equivalent questions JSONL")
    args = parser.parse_args()

    org_path = Path(args.org_dataset)
    eqv_path = Path(args.eqv_dataset)

    base_num, max_exp, min_exp = parse_dataset_settings(org_path)
    dataset = load_dataset(org_path, eqv_path)
    _, org_output, eqv_output = make_output_paths(
        args.model, base_num, max_exp, min_exp, timestamped=False)

    org_responses = load_batch_responses(args.org_batch_response)
    eqv_responses = load_batch_responses(args.eqv_batch_response)

    org_accuracy = score_and_write_results(org_responses, dataset['org'], org_output)
    print(f"Original accuracy: {org_accuracy:.2%}")

    eqv_accuracy = score_and_write_results(eqv_responses, dataset['eqv'], eqv_output)
    print(f"Equivalent accuracy: {eqv_accuracy:.2%}")

    print(f"\nResults saved to:")
    print(f"  Original: {org_output}")
    print(f"  Equivalent: {eqv_output}")


if __name__ == "__main__":
    main()
