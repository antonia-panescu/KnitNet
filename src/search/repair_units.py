"""Target-blind proposal and allocation primitives for the repair search."""

from __future__ import annotations

import numpy as np

from .structures import canonical_pair_set

ARNAQUE_NUCLEOTIDES: tuple[str, ...] = ("A", "U", "G", "C")
ARNAQUE_CANONICAL_PAIRS: tuple[str, ...] = (
    "GC",
    "CG",
    "AU",
    "UA",
    "GU",
    "UG",
)


def arnaque_compatible_sequences(
    target_structure: str,
    *,
    count: int,
    seed: int,
) -> tuple[str, ...]:
    """Create the intended aRNAque-style target-compatible initial population.

    The first four roots use homogeneous A/U/G/C backgrounds, as in the
    released aRNAque initializer. Remaining backgrounds are uniform random.
    Every target pair, including crossing pairs, is then overwritten with a
    uniformly sampled canonical or wobble pair. One RNG stream is used for the
    complete population so results are exactly reproducible for a given seed.
    """

    if not target_structure or count <= 0:
        raise ValueError("A nonempty target and positive root count are required")
    pairs = tuple(sorted(canonical_pair_set(target_structure)))
    paired_positions = {position for pair in pairs for position in pair}
    if len(paired_positions) != 2 * len(pairs):
        raise ValueError("Target pairs do not form a matching")
    rng = np.random.default_rng(int(seed))
    roots: list[str] = []
    for index in range(count):
        if index < len(ARNAQUE_NUCLEOTIDES):
            sequence = [ARNAQUE_NUCLEOTIDES[index]] * len(target_structure)
        else:
            sequence = list(rng.choice(ARNAQUE_NUCLEOTIDES, size=len(target_structure)))
        for left, right in pairs:
            pair = ARNAQUE_CANONICAL_PAIRS[int(rng.integers(len(ARNAQUE_CANONICAL_PAIRS)))]
            sequence[left], sequence[right] = pair
        roots.append("".join(sequence))
    return tuple(roots)


def structural_units(target_structure: str) -> tuple[tuple[int, ...], ...]:
    """Return one closed unit per target pair and per target-unpaired site."""

    pairs = tuple(sorted(canonical_pair_set(target_structure)))
    paired = {position for pair in pairs for position in pair}
    return pairs + tuple(
        (position,) for position in range(len(target_structure)) if position not in paired
    )

