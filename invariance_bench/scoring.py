"""Robust yes/no extraction and reconstruction scoring for model responses."""

import re

import numpy as np
from scipy import stats

_YES_NO_RE = re.compile(r'\b(yes|no)\b', re.IGNORECASE)


def extract_yes_no(response: str) -> str | None:
    """Extract the first 'yes' or 'no' token from a model response.

    Returns 'yes', 'no', or None if neither is found.
    """
    match = _YES_NO_RE.search(response.strip())
    if match:
        return match.group(1).lower()
    return None


def extract_last_yes_no(response: str) -> str | None:
    """Extract the last 'yes' or 'no' token from a model response.

    Useful for chain-of-thought responses where the model reasons through
    intermediate steps before giving a final answer.
    """
    matches = list(_YES_NO_RE.finditer(response.strip()))
    if matches:
        return matches[-1].group(1).lower()
    return None


def score_response(response: str, ground_truth: str, cot: bool = False) -> tuple[bool | None, str | None]:
    """Score a model response against ground truth.

    Args:
        response: raw model response string
        ground_truth: expected answer, 'yes' or 'no'
        cot: if True, extract the last yes/no (for chain-of-thought responses)

    Returns:
        (correct, extracted_answer) where correct is True/False/None
        and extracted_answer is 'yes'/'no'/None.
    """
    extractor = extract_last_yes_no if cot else extract_yes_no
    extracted = extractor(response)
    if extracted is None:
        return None, None
    return extracted == ground_truth.lower(), extracted


# ── Reconstruction scoring ──────────────────────────────────────────────


def extract_name_sequence(response: str, expected_names: list[str]) -> list[str]:
    """Extract an ordered sequence of names from a model response.

    Finds all occurrences of expected names in the response and returns
    them in the order they appear. Names not found are omitted.
    Duplicate mentions are ignored (first occurrence wins).
    """
    # Build regex that matches any of the expected names (case-insensitive)
    # Sort by length descending so longer names match first
    sorted_names = sorted(expected_names, key=len, reverse=True)
    pattern = re.compile(
        r'\b(' + '|'.join(re.escape(n) for n in sorted_names) + r')\b',
        re.IGNORECASE,
    )

    seen = set()
    sequence = []
    for match in pattern.finditer(response):
        # Normalize to the canonical casing from expected_names
        matched = match.group(1)
        canonical = None
        for name in expected_names:
            if name.lower() == matched.lower():
                canonical = name
                break
        if canonical and canonical not in seen:
            seen.add(canonical)
            sequence.append(canonical)

    return sequence


def score_reconstruction(response: str, true_order: list[str]) -> dict:
    """Score an ordering reconstruction response.

    Args:
        response: raw model response string
        true_order: list of entity names in the correct order (first to last)

    Returns:
        dict with keys:
            extracted_sequence: list of names as extracted from response
            n_found: how many of the expected names were found
            n_expected: total number of names expected
            exact_match: bool, whether extracted sequence matches true order exactly
            positional_accuracy: fraction of names in the correct position
            kendall_tau: Kendall's tau correlation (-1 to 1), or None if < 2 names found
    """
    extracted = extract_name_sequence(response, true_order)
    n_found = len(extracted)
    n_expected = len(true_order)

    result = {
        'extracted_sequence': extracted,
        'n_found': n_found,
        'n_expected': n_expected,
        'exact_match': extracted == true_order,
        'positional_accuracy': 0.0,
        'kendall_tau': None,
    }

    if n_found == 0:
        return result

    # Positional accuracy: fraction of found names that are in the correct position
    # Only count positions where we have both a prediction and a ground truth
    correct_positions = sum(
        1 for i, name in enumerate(extracted)
        if i < n_expected and name == true_order[i]
    )
    result['positional_accuracy'] = correct_positions / n_expected

    # Kendall's tau: correlation between predicted and true rankings
    if n_found >= 2:
        # Map found names to their true rank
        true_rank_map = {name: i for i, name in enumerate(true_order)}
        predicted_ranks = [true_rank_map[name] for name in extracted]
        true_ranks = list(range(len(predicted_ranks)))
        tau, _ = stats.kendalltau(predicted_ranks, true_ranks)
        result['kendall_tau'] = float(tau)

    return result
