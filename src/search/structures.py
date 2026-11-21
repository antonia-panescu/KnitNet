"""Dependency-light RNA secondary-structure representations.

These helpers intentionally avoid importing the training data module.  Archive
audits and retrieval indexing should remain usable without loading PyTorch,
RibonanzaNet, or SciPy.
"""

from __future__ import annotations

from src.utils.dotbracket import parse_dotbracket


def parse_pairs(
    structure: str, *, strict: bool = True
) -> tuple[list[int], list[tuple[int, int, int]]]:
    """Parse extended dot-bracket notation into a partner map and layered pairs."""

    partner, pairs, _paired = parse_dotbracket(structure, strict=strict)
    pairs.sort()
    return partner, pairs


def canonical_pair_set(structure: str) -> frozenset[tuple[int, int]]:
    """Return the bracket-layer-independent base-pair set."""

    _, pairs = parse_pairs(structure)
    return frozenset((left, right) for left, right, _ in pairs)


def pair_jaccard(left: str, right: str) -> float:
    """Return the Jaccard similarity between two structures' canonical base-pair sets."""

    left_pairs = canonical_pair_set(left)
    right_pairs = canonical_pair_set(right)
    union = left_pairs | right_pairs
    return len(left_pairs & right_pairs) / len(union) if union else 1.0


def normalize_sequence(sequence: str) -> str:
    """Uppercase a sequence and convert T to U, raising on non-ACGU characters."""

    normalized = str(sequence).upper().replace("T", "U")
    invalid = sorted(set(normalized) - set("ACGU"))
    if invalid:
        raise ValueError(f"Non-ACGU sequence characters: {invalid}")
    return normalized
