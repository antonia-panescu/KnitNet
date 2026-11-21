"""Canonical pair-set metrics for scored candidate archives."""

import math
from src.utils.dotbracket import dotbracket_pair_set


def paired_position_mcc(
    target_pairs: set[tuple[int, int]], predicted_pairs: set[tuple[int, int]], length: int
) -> float:
    """Return the Matthews correlation coefficient over paired vs. unpaired positions."""
    target_paired = {position for pair in target_pairs for position in pair}
    predicted_paired = {position for pair in predicted_pairs for position in pair}
    tp = len(target_paired & predicted_paired)
    fp = len(predicted_paired - target_paired)
    fn = len(target_paired - predicted_paired)
    tn = length - tp - fp - fn
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float((tp * tn - fp * fn) / denominator) if denominator else 0.0


def metrics(target_structure: str, predicted_structure: str) -> tuple[bool, float, float]:
    """Return (exact_match, pair_jaccard, paired_position_mcc) for a predicted structure."""
    target_pairs = set(dotbracket_pair_set(target_structure, strict=True))
    predicted_pairs = set(dotbracket_pair_set(predicted_structure, strict=True))
    union = target_pairs | predicted_pairs
    jaccard = len(target_pairs & predicted_pairs) / len(union) if union else 1.0
    return (
        target_pairs == predicted_pairs,
        float(jaccard),
        paired_position_mcc(target_pairs, predicted_pairs, len(target_structure)),
    )
