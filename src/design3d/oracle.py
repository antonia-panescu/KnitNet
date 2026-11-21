"""Secondary-structure diagnostics with a tertiary reward for search."""

from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from .rnss_margin import margin_report
from pathlib import Path
import hashlib
from . import reward as structural
from .common import validate_sequence


class RhoFoldRewardOracle:
    """Cached C4-prime reward. The pretrained folder and generator stay frozen."""

    def __init__(self, target, settings, work_dir, predictor_factory=None):
        """Build the C4' reference map and RhoFold+ predictor used by ``reward``."""
        from .folding import RhoFoldPredictor

        self.target = target
        self.reference = structural.c4_map_from_pdb(Path(target["reference_pdb"]))
        self.positions = sorted(self.reference)
        if not self.positions or max(self.positions) > len(target["sequence"]):
            raise ValueError("Reference C4 positions do not match the sequence")
        self.predictor = (predictor_factory or RhoFoldPredictor)(settings)
        self.directory = Path(work_dir)
        self.cache = {}
        self.physical_calls = 0

    def reward(self, sequence):
        """Return the cached 3D reward for a sequence, folding it if not seen before."""
        validate_sequence(sequence, len(self.target["sequence"]))
        if sequence not in self.cache:
            digest = hashlib.sha256(sequence.encode()).hexdigest()[:24]
            result = self.predictor.predict(
                sequence, self.directory / digest, int(digest[:8], 16) % (2**31)
            )
            predicted = structural.c4_map_from_pdb(Path(result["refolded_pdb"]))
            if any(i not in predicted for i in self.positions):
                raise ValueError("Fold omitted an observed reference C4 position")
            values = structural.structural_reward(
                [predicted[i] for i in self.positions], [self.reference[i] for i in self.positions]
            )
            self.cache[sequence] = values["reward"]
            self.physical_calls += 1
        return self.cache[sequence]


@dataclass(frozen=True)
class Evaluation:
    """What ``JointCounterexampleEngine`` requires back from a scorer."""

    predicted_structure: str
    min_constraint_margin: float
    constraint_margins: tuple[float, ...]
    n_satisfied: int
    binding_constraint: tuple


class RewardMeritScorer:
    """RibonanzaNet-SS for the residual, RhoFold+ 3D reward for the merit.

    The engine reads ``min_constraint_margin`` as the third, tie-breaking term of
    its objective and as the leading term of ``Candidate.priority``. Returning
    the 3D reward there makes the population prefer, and therefore explore around,
    candidates that are good in three dimensions, while the residual that drives
    repair stays two-dimensional and unchanged.

    Both oracles run per candidate, so a call costs one RNSS fold plus one
    RhoFold+ fold (~1.2 s). Budget accordingly, since folding dominates everything.
    """

    def __init__(self, base, oracle) -> None:
        """Wrap a base RNSS scorer, replacing its merit term with a 3D reward oracle."""
        self._base = base
        self._oracle = oracle
        self.weights = base.weights
        self.model_device = base.model_device
        self.length = base.length
        self.batch_forwards = 0
        self.physical_calls = 0

    def score(self, sequences):
        """Score sequences with the base scorer, substituting the 3D reward as the merit."""
        evaluations, flags = self._base.score(sequences)
        self.batch_forwards = self._base.batch_forwards
        self.physical_calls = self._base.physical_calls
        merged = []
        for sequence, evaluation in zip(sequences, evaluations, strict=True):
            merged.append(
                Evaluation(
                    predicted_structure=evaluation.predicted_structure,
                    # The engine's merit becomes the 3D reward; the RNSS margins stay
                    # in constraint_margins as a 2D diagnostic.
                    min_constraint_margin=self._oracle.reward(sequence),
                    constraint_margins=evaluation.constraint_margins,
                    n_satisfied=evaluation.n_satisfied,
                    binding_constraint=evaluation.binding_constraint,
                )
            )
        return merged, flags


class RibonanzaSSScorer:
    """The published verifier, exposing the pair-score matrix for the margin.

    ``score`` returns ``(evaluations, fresh_flags)``. A flag is true only for the
    first appearance of a sequence that had to be folded, so ``physical_calls``
    counts distinct folds while the engine's logical calls count proposals.
    """

    def __init__(
        self,
        target_pairs,
        length: int,
        *,
        device: str,
        fold_batch_size: int,
        allow_fallback: bool = False,
    ) -> None:
        """Load RibonanzaNet-SS and confirm it landed on the requested device type."""
        import torch

        from src.oracles.ribonanza import configure_ribonanzanet_determinism
        from src.utils import rna_utils

        if not rna_utils.RIBONANZA_AVAILABLE:
            raise RuntimeError(
                "RibonanzaNet-SS is mandatory for the repair search and its weights are unavailable"
            )
        # Registered entrypoints call this before any CUDA work; the oracle
        # factory keeps the same defensive call for direct consumers.
        configure_ribonanzanet_determinism()
        self._rna_utils = rna_utils
        self.weights = str(rna_utils._resolve_ribonanza_ss_weights())
        # Load now rather than on the first fold, so a misplacement fails before
        # any search work is done. A CUDA request that lands on the CPU is ~40x
        # slower and raises nothing on its own, which is worth failing over.
        model = rna_utils._get_ribonanza_model(device=device)
        self.model_device = str(next(model.parameters()).device)
        if torch.device(device).type != torch.device(self.model_device).type:
            raise RuntimeError(
                f"RibonanzaNet-SS was requested on {device} but loaded on {self.model_device}"
            )
        self.target_pairs = tuple(sorted(target_pairs))
        self.length = int(length)
        self.device = device
        self.fold_batch_size = int(fold_batch_size)
        self.allow_fallback = bool(allow_fallback)
        self.physical_calls = 0
        self.batch_forwards = 0
        self.cache: dict[str, Evaluation] = {}

    def _fold(self, sequences: list[str]) -> None:
        """Fold uncached sequences with RibonanzaNet-SS and cache their margin reports."""
        structures, matrices = self._rna_utils.predict_structures_batch(
            sequences,
            device=self.device,
            fold_batch_size=self.fold_batch_size,
            allow_fallback=self.allow_fallback,
            return_bpp=True,
        )
        if self._rna_utils._ribonanza_strict_load is not True:
            raise RuntimeError("Non-strict RibonanzaNet-SS checkpoint loading is forbidden")
        for sequence, structure, matrix in zip(sequences, structures, matrices, strict=True):
            matrix = np.asarray(matrix, dtype=np.float64)
            if matrix.shape != (self.length, self.length):
                raise RuntimeError(
                    f"Pair-score matrix {matrix.shape} does not match the target length {self.length}"
                )
            if len(structure) != self.length:
                raise RuntimeError("Decoded structure length differs from the target length")
            report = margin_report(matrix, self.target_pairs, self.length)
            self.cache[sequence] = Evaluation(
                predicted_structure=structure,
                min_constraint_margin=report["min_constraint_margin"],
                constraint_margins=report["constraint_margins"],
                n_satisfied=report["n_satisfied"],
                binding_constraint=report["binding_constraint"],
            )

    def score(self, sequences: list[str]):
        """Score sequences, folding any not already cached, and flag which folds were fresh."""
        missing, queued = [], set()
        for sequence in sequences:
            if sequence not in self.cache and sequence not in queued:
                queued.add(sequence)
                missing.append(sequence)
        if missing:
            self._fold(missing)
            self.physical_calls += len(missing)
            self.batch_forwards += math.ceil(len(missing) / max(1, self.fold_batch_size))
        fresh = set(missing)
        values, flags = [], []
        for sequence in sequences:
            values.append(self.cache[sequence])
            flags.append(sequence in fresh)
            fresh.discard(sequence)
        return values, flags
