#!/usr/bin/env python3
"""ViennaRNA 2.6.4 target-probability scorer for the repair search.

Estimates how likely the target structure is under the ViennaRNA partition function and
uses that estimate to rank candidate sequences. Exactness is still judged by literal MFE
structure equality. The probability-derived value is used only for ranking.
"""

from __future__ import annotations

import math
from typing import Sequence

import RNA

from src.oracles.ribonanza import CompactFold
from src.search.constraint_margins import SearchCandidate
from src.search.structures import canonical_pair_set, normalize_sequence

ALLOWED_TARGET_PAIRS = frozenset(("AU", "UA", "GC", "CG", "GU", "UG"))


def target_probability_merit(
    *, log_probability: float | None, invalid_pairs: int, target_pair_count: int
) -> float:
    """Return a finite, ordering-preserving target-probability merit score.

    Vienna may return a finite ensemble-energy estimate slightly above the energy of one
    evaluated structure, which makes the energy-derived log probability positive. This merit
    clips every finite positive value to zero before ranking. Only non-finite values are
    treated as integrity failures.
    """

    if log_probability is None:
        return -int(invalid_pairs) / max(1, int(target_pair_count))
    value = float(log_probability)
    if not math.isfinite(value):
        raise RuntimeError(f"Invalid Vienna log target probability: {value}")
    return 1.0 + 1.0 / (1.0 - min(0.0, value))


class ViennaProbabilityPat4Evaluator:
    """Evaluator combining literal MFE exactness with target-probability candidate ordering."""

    batch_forwards = 0

    def __init__(self, *, target_structure: str) -> None:
        """Configure ViennaRNA parameters and initialize the fold cache for ``target_structure``."""
        if getattr(RNA, "__version__", None) != "2.6.4":
            raise RuntimeError(
                "The ViennaRNA probability scorer requires ViennaRNA Python 2.6.4, got "
                f"{getattr(RNA, '__version__', None)}"
            )
        RNA.params_load_RNA_Turner2004()
        self.target_structure = target_structure
        self.target_pairs = tuple(sorted(canonical_pair_set(target_structure)))
        self.cache: dict[str, CompactFold] = {}
        self.physical_calls = 0
        self.md = RNA.md()
        self.md.temperature = 37.0
        self.md.dangles = 2

    def _one(self, sequence: str) -> CompactFold:
        """Fold ``sequence`` and compute its target-probability merit against the target."""
        sequence = normalize_sequence(sequence)
        if len(sequence) != len(self.target_structure):
            raise ValueError("Sequence length differs from target")
        compound = RNA.fold_compound(sequence, self.md)
        structure, _mfe_energy = compound.mfe()
        target_energy = float(compound.eval_structure(self.target_structure))
        _pf_structure, ensemble_energy = compound.pf()
        invalid_pairs = sum(
            sequence[left] + sequence[right] not in ALLOWED_TARGET_PAIRS
            for left, right in self.target_pairs
        )
        log_probability = None
        if invalid_pairs == 0:
            log_probability = -((target_energy - float(ensemble_energy)) * 1000.0) / (
                RNA.GASCONST * (self.md.temperature + RNA.K0)
            )
        merit = target_probability_merit(
            log_probability=log_probability,
            invalid_pairs=invalid_pairs,
            target_pair_count=len(self.target_pairs),
        )
        return CompactFold(str(structure), merit, (), ())

    def _score_missing(self, sequences: Sequence[str]) -> None:
        """Fold and cache every sequence in ``sequences`` not already present in the cache."""
        normalized = [normalize_sequence(sequence) for sequence in sequences]
        missing = list(
            dict.fromkeys(sequence for sequence in normalized if sequence not in self.cache)
        )
        for sequence in missing:
            self.cache[sequence] = self._one(sequence)
        self.physical_calls += len(missing)

    def score_roots(self, sequences: Sequence[str]) -> list[CompactFold]:
        """Score root sequences, folding any not already cached."""
        self._score_missing(sequences)
        return [self.cache[normalize_sequence(sequence)] for sequence in sequences]

    def prime(self, candidates: Sequence[SearchCandidate]) -> None:
        """Seed the fold cache with already-scored candidates to avoid redundant folding."""
        for item in candidates:
            self.cache[item.candidate.sequence] = CompactFold(
                item.candidate.predicted_structure,
                item.min_constraint_margin,
                (),
                (),
            )

    def score(self, sequences: Sequence[str]) -> tuple[list[CompactFold], list[int]]:
        """Score sequences using the cache, folding only sequences not already cached.

        Returns:
            The compact fold for each sequence, and a parallel list of 1/0 flags marking
            which sequences required a new physical fold.
        """
        normalized = [normalize_sequence(sequence) for sequence in sequences]
        seen = set(self.cache)
        flags = []
        for sequence in normalized:
            flags.append(int(sequence not in seen))
            seen.add(sequence)
        self._score_missing(normalized)
        return [self.cache[sequence] for sequence in normalized], flags


class ViennaRepairScorer(ViennaProbabilityPat4Evaluator):
    """Adapter for the portable target-evaluation interface."""

    def __init__(self, structure):
        """Initialize the evaluator for ``structure`` with no search descriptor bound yet."""
        super().__init__(target_structure=structure)
        self.descriptor = None
