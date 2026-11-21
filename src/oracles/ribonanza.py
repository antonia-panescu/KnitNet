"""RibonanzaNet-SS folds and constraint margins for joint repair."""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Sequence, Any
from src.search.rewrite_actions import Candidate
import numpy as np
import torch
from src.search.constraint_margins import (
    archive_cell,
    AutomaticDescriptor,
    ConstraintEvaluation,
    ConstraintSpec,
    SearchCandidate,
    evaluate_constraint_margins,
)
from src.search.structures import normalize_sequence
from src.utils.reproducibility import set_deterministic_mode

SEED = 42


@dataclass(frozen=True)
class CompactFold:
    """Compact fold result: predicted structure with per-constraint margin summaries."""

    predicted_structure: str
    min_constraint_margin: float
    active_margins: tuple[float, ...]
    constraint_margins: tuple[float, ...] = ()


class AutomaticMarginFoldEvaluator:
    """Decode RNSS and expose compact all-constraint margins in one forward."""

    def __init__(
        self,
        *,
        device: str,
        fold_batch_size: int,
        target_structure: str,
        constraints: Sequence[ConstraintSpec],
        descriptor: AutomaticDescriptor | None = None,
    ) -> None:
        """Load the RibonanzaNet-SS model onto ``device`` and set up the fold cache."""
        # Preserve the deterministic contract of the archived initial folds.
        set_deterministic_mode(seed=SEED, warn_only=False)
        from src.utils import rna_utils
        from arnie.pk_predictors import _hungarian

        self.fold_batch_size = fold_batch_size
        self.target_structure = target_structure
        self.constraints = tuple(constraints)
        self.descriptor = descriptor
        self.model = rna_utils._get_ribonanza_model(device=device).eval()
        if rna_utils._ribonanza_strict_load is not True:
            raise RuntimeError("RibonanzaNet-SS requires strict checkpoint loading")
        self.hungarian = _hungarian
        self.cache: dict[str, CompactFold] = {}
        self.physical_calls = 0
        self.batch_forwards = 0

    @torch.no_grad()
    def _forward_full(
        self, sequences: Sequence[str]
    ) -> tuple[list[str], list[ConstraintEvaluation]]:
        """Fold unique sequences in batches and return structures and constraint evaluations."""
        normalized = [normalize_sequence(sequence) for sequence in sequences]
        lengths = {len(sequence) for sequence in normalized}
        if lengths != {len(self.target_structure)}:
            raise ValueError("Sequence length differs from target length")
        unique = list(dict.fromkeys(normalized))
        scored: dict[str, tuple[str, ConstraintEvaluation]] = {}
        tokens = {"A": 0, "C": 1, "G": 2, "U": 3}
        model_device = next(self.model.parameters()).device
        for start in range(0, len(unique), self.fold_batch_size):
            chunk = unique[start : start + self.fold_batch_size]
            source = torch.tensor(
                [[tokens[base] for base in sequence] for sequence in chunk],
                dtype=torch.long,
                device=model_device,
            )
            matrices = self.model(source).float().sigmoid().cpu().numpy()
            self.batch_forwards += 1
            length = matrices.shape[1]
            diagonal = np.abs(np.arange(length)[:, None] - np.arange(length)[None, :]) <= 3
            matrices[:, diagonal] = 0.0

            def decode(matrix: np.ndarray) -> str:
                structure, _ = self.hungarian(matrix, theta=0.5, min_len_helix=1)
                return structure

            with ThreadPoolExecutor(max_workers=min(len(chunk), 16)) as pool:
                chunk_structures = list(pool.map(decode, matrices))
            for sequence, structure, matrix in zip(chunk, chunk_structures, matrices, strict=True):
                scored[sequence] = (
                    structure,
                    evaluate_constraint_margins(matrix, self.constraints),
                )
        self.physical_calls += len(unique)
        return (
            [scored[sequence][0] for sequence in normalized],
            [scored[sequence][1] for sequence in normalized],
        )

    def score_roots(self, sequences: Sequence[str]) -> tuple[list[str], list[ConstraintEvaluation]]:
        """Score initial root sequences before a descriptor is bound to the evaluator."""
        if self.descriptor is not None:
            raise RuntimeError("Root preflight must precede descriptor binding")
        return self._forward_full(sequences)

    def bind_descriptor(self, descriptor: AutomaticDescriptor) -> None:
        """Attach the search descriptor used to select active constraint margins."""
        self.descriptor = descriptor

    def prime(self, candidates: Sequence[SearchCandidate]) -> None:
        """Seed the fold cache with already-scored candidates to avoid redundant folding."""
        for item in candidates:
            self.cache[item.candidate.sequence] = CompactFold(
                item.candidate.predicted_structure,
                item.min_constraint_margin,
                item.active_margins,
                item.constraint_margins,
            )

    @torch.no_grad()
    def score(self, sequences: Sequence[str]) -> tuple[list[CompactFold], list[int]]:
        """Score sequences using the cache, folding only sequences not already cached.

        Returns:
            The compact fold for each sequence, and a parallel list of 1/0 flags marking
            which sequences required a new physical fold.
        """
        if self.descriptor is None:
            raise RuntimeError("Search scoring requires a frozen descriptor")
        normalized = [normalize_sequence(sequence) for sequence in sequences]
        missing = list(
            dict.fromkeys(sequence for sequence in normalized if sequence not in self.cache)
        )
        seen = set(self.cache)
        physical_flags = []
        for sequence in normalized:
            physical_flags.append(int(sequence not in seen))
            seen.add(sequence)
        if missing:
            structures, evaluations = self._forward_full(missing)
            for sequence, structure, evaluation in zip(
                missing, structures, evaluations, strict=True
            ):
                active_margins = tuple(
                    evaluation.margins[index] for index in self.descriptor.active_indices
                )
                self.cache[sequence] = CompactFold(
                    structure,
                    min(evaluation.margins),
                    active_margins,
                    evaluation.margins,
                )
        return [self.cache[sequence] for sequence in normalized], physical_flags


def _search_candidate(
    *,
    candidate: Candidate,
    fold: CompactFold,
    guidance: str,
    descriptor: AutomaticDescriptor,
    constraints: Sequence[ConstraintSpec],
    archive_config: dict[str, Any],
) -> SearchCandidate:
    """Build a ``SearchCandidate`` combining a folded candidate with its archive cell."""
    cell, weakest = archive_cell(
        guidance,
        active_margins=fold.active_margins,
        descriptor=descriptor,
        constraints=constraints,
        residual_edges=candidate.residual_edges,
        minimum=float(archive_config["margin_minimum"]),
        maximum=float(archive_config["margin_maximum"]),
        width=float(archive_config["margin_width"]),
        residual_thresholds=archive_config["residual_thresholds"],
    )
    return SearchCandidate(
        candidate,
        fold.min_constraint_margin,
        fold.active_margins,
        weakest,
        cell,
        fold.constraint_margins,
    )


def configure_ribonanzanet_determinism():
    """Configure the verifier before model or CUDA initialization."""
    set_deterministic_mode(seed=42)
