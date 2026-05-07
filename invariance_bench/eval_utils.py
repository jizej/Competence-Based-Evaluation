"""Shared utilities for evaluation scripts."""

import json
from pathlib import Path
import time

from .scoring import extract_yes_no, score_response, score_reconstruction


def parse_dataset_settings(path):
    """Extract base_num, max_exp, min_exp from dataset filename.

    Expects filenames like: original_questions_base2_maxExp11_minExp2.jsonl
    """
    input_path_parts = str(path).split('_')
    base_num = input_path_parts[2].replace('base', '')
    max_exp = input_path_parts[3].replace('maxExp', '')
    min_exp = input_path_parts[4].replace('minExp', '').replace('.jsonl', '')
    return base_num, max_exp, min_exp


def load_dataset(org_path, eqv_path):
    """Load original and equivalent JSONL datasets into a dict.

    Returns dict with 'org' and 'eqv' keys, each containing a list of
    dicts with keys: question, answer, is_fwd, num_elements.
    """
    dataset = {'org': [], 'eqv': []}

    with open(org_path) as f:
        for line in f:
            js = json.loads(line)
            dataset['org'].append({
                'question': js['question'],
                'answer': js['answer'],
                'is_fwd': js['is_fwd'],
                'num_elements': js['num_elements'],
            })

    with open(eqv_path) as f:
        for line in f:
            js = json.loads(line)
            dataset['eqv'].append({
                'question': js['question'],
                'answer': js['answer'],
                'is_fwd': js['is_fwd'],
                'num_elements': js['num_elements'],
            })

    return dataset


def score_and_write_results(results, dataset_split, output_path, cot=False):
    """Score model responses against ground truth and write JSONL output.

    Args:
        results: list of model response strings
        dataset_split: list of dicts (one of dataset['org'] or dataset['eqv'])
        output_path: path to write scored JSONL output
        cot: if True, extract the last yes/no (for chain-of-thought responses)

    Returns:
        accuracy as a float
    """
    correct_count = 0
    with open(output_path, 'w') as f:
        for idx, result in enumerate(results):
            answer = dataset_split[idx]['answer']
            correct, extracted = score_response(result, answer, cot=cot)
            result_obj = {
                'model_response': result,
                'is_fwd': dataset_split[idx]['is_fwd'],
                'answer': answer,
                'num_elements': dataset_split[idx]['num_elements'],
                'correct': correct,
                'extracted_answer': extracted,
            }
            if correct:
                correct_count += 1
            f.write(json.dumps(result_obj) + '\n')
    accuracy = correct_count / len(results)
    return accuracy


def score_and_write_reconstruction_results(results, dataset_split, output_path):
    """Score ordering reconstruction responses and write JSONL output.

    Args:
        results: list of model response strings
        dataset_split: list of dicts with keys: question, true_order, num_elements
        output_path: path to write scored JSONL output

    Returns:
        dict with exact_match_rate, mean_positional_accuracy, mean_kendall_tau
    """
    exact_matches = 0
    pos_accs = []
    taus = []

    with open(output_path, 'w') as f:
        for idx, result in enumerate(results):
            true_order = dataset_split[idx]['true_order']
            scores = score_reconstruction(result, true_order)
            result_obj = {
                'model_response': result,
                'num_elements': dataset_split[idx]['num_elements'],
                'true_order': true_order,
                'extracted_sequence': scores['extracted_sequence'],
                'n_found': scores['n_found'],
                'exact_match': scores['exact_match'],
                'positional_accuracy': scores['positional_accuracy'],
                'kendall_tau': scores['kendall_tau'],
            }
            if scores['exact_match']:
                exact_matches += 1
            pos_accs.append(scores['positional_accuracy'])
            if scores['kendall_tau'] is not None:
                taus.append(scores['kendall_tau'])
            f.write(json.dumps(result_obj) + '\n')

    n = len(results)
    return {
        'exact_match_rate': exact_matches / n if n else 0,
        'mean_positional_accuracy': sum(pos_accs) / n if n else 0,
        'mean_kendall_tau': sum(taus) / len(taus) if taus else None,
    }


def make_output_paths(model_type, base_num, max_exp, min_exp, timestamped=True):
    """Construct org/eqv output file paths under experiments/.

    Returns (output_root, org_output_path, eqv_output_path).
    """
    safe_model = model_type.replace('/', '_')
    output_root = Path(f"./experiments/eval_{safe_model}")
    output_root.mkdir(parents=True, exist_ok=True)

    if timestamped:
        prefix = time.strftime("%Y%m%d-%H%M%S")
        org_name = f"{prefix}_original_base{base_num}_maxExp{max_exp}_minExp{min_exp}.jsonl"
        eqv_name = f"{prefix}_equivalent_base{base_num}_maxExp{max_exp}_minExp{min_exp}.jsonl"
    else:
        org_name = f"{safe_model}_original_base{base_num}_maxExp{max_exp}_minExp{min_exp}.jsonl"
        eqv_name = f"{safe_model}_equivalent_base{base_num}_maxExp{max_exp}_minExp{min_exp}.jsonl"

    return output_root, output_root / org_name, output_root / eqv_name
