"""RibonanzaNet-SS constraint margins for the repair search's candidate ranking.

The repair search's lexicographic objective is ``(remembered violations, residual
size, -margin)``. The first two come from comparing decoded pair sets and are
unambiguous. The margin is the third, and it is defined on the **pair-score
matrix**, not on the decoded dot-bracket, which is why
``predict_structures_batch`` has to be asked for the matrix explicitly.

Definition, following the KnitNet manuscript's oracle-guidance appendix. With
``q_ij`` the directed pair score, ``tau = 0.5`` the decoding threshold, and
every logit argument clipped to ``[1e-7, 1 - 1e-7]``:

``b_ij = logit(q_ij)``, ``bbar_ij = logit((q_ij + q_ji) / 2)``, ``b_tau = logit(tau)``

For each target pair ``(i, j)``:

``c_ij = bbar_ij - max{ b_tau, max_{k not in {i,j}} b_ik, max_{k not in {i,j}} b_jk }``

For each target-unpaired position ``i``:

``c_i = b_tau - max_{k != i} b_ik``

and ``m_F = min_c c``. A target pair must beat both the decoding threshold and
the best alternative partner at either endpoint, and an unpaired site must
suppress all incident pairing. Taking the minimum directs attention to the
least satisfied requirement, which an average would hide.

This is a two-dimensional quantity and has nothing to do with
``src.design3d.reward``, which scores three-dimensional agreement. The search
optimizes this quantity, and the benchmark reports the other.
"""

from __future__ import annotations

import numpy as np

TAU = 0.5
CLIP = 1e-7


def _logit(values: np.ndarray | float) -> np.ndarray:
    clipped = np.clip(np.asarray(values, dtype=np.float64), CLIP, 1.0 - CLIP)
    return np.log(clipped / (1.0 - clipped))


#: The pair scores are a float32 sigmoid with the near-diagonal band zeroed, so
#: they lie in [0, 1] exactly; the tolerance covers float conversion only. It is
#: deliberately tight. A loose tolerance would have quietly clipped away the
#: mutation that arnie's ``_hungarian`` makes to the diagonal of the array it
#: decodes (``1 - column_sum``, which goes negative), instead of surfacing it.
RANGE_TOLERANCE = 1e-6


def _checked(pair_scores) -> np.ndarray:
    matrix = np.asarray(pair_scores, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.shape[0]:
        raise ValueError("Pair scores must be a nonempty square matrix")
    if not np.isfinite(matrix).all():
        raise ValueError("Pair scores must be finite")
    if matrix.min() < -RANGE_TOLERANCE or matrix.max() > 1.0 + RANGE_TOLERANCE:
        raise ValueError(
            f"Pair scores must lie within [0, 1] up to {RANGE_TOLERANCE:g}; "
            f"received [{matrix.min():.4g}, {matrix.max():.4g}]"
        )
    return np.clip(matrix, 0.0, 1.0)


def constraint_margins(
    pair_scores, target_pairs, length: int | None = None
) -> tuple[list[float], list[tuple]]:
    """Per-constraint margins and their labels, ordered pairs first.

    ``target_pairs`` is an iterable of zero-based ``(i, j)`` with ``i < j``.
    Returns ``(margins, labels)`` where a label is ``("pair", i, j)`` or
    ``("unpaired", i)``, so a caller can attribute the minimum to a position.
    """
    matrix = _checked(pair_scores)
    size = matrix.shape[0] if length is None else int(length)
    if size != matrix.shape[0]:
        raise ValueError("Declared length does not match the pair-score matrix")
    pairs = [(int(i), int(j)) for i, j in target_pairs]
    if any(not 0 <= i < j < size for i, j in pairs):
        raise ValueError("Target pairs must be ordered, distinct and within the sequence")
    partnered = {index for pair in pairs for index in pair}
    if len(partnered) != 2 * len(pairs):
        raise ValueError("A position may take part in at most one target pair")

    logits = _logit(matrix)
    symmetric = _logit(0.5 * (matrix + matrix.T))
    threshold = float(_logit(TAU))

    margins, labels = [], []
    for i, j in pairs:
        # Best alternative partner at either endpoint, excluding the pair itself.
        rivals = [threshold]
        for anchor in (i, j):
            row = np.delete(logits[anchor], [i, j])
            if row.size:
                rivals.append(float(row.max()))
        margins.append(float(symmetric[i, j]) - max(rivals))
        labels.append(("pair", i, j))
    for index in range(size):
        if index in partnered:
            continue
        row = np.delete(logits[index], index)
        best = float(row.max()) if row.size else threshold
        margins.append(threshold - best)
        labels.append(("unpaired", index))
    if not margins:
        raise ValueError("A target must impose at least one constraint")
    return margins, labels


def min_constraint_margin(pair_scores, target_pairs, length: int | None = None) -> float:
    """The weakest satisfied target constraint. A positive value means all are met."""
    margins, _ = constraint_margins(pair_scores, target_pairs, length)
    return float(min(margins))


def margin_report(pair_scores, target_pairs, length: int | None = None) -> dict:
    """Margins plus the constraint responsible for the minimum, for diagnosis."""
    margins, labels = constraint_margins(pair_scores, target_pairs, length)
    worst = int(np.argmin(margins))
    return {
        "min_constraint_margin": float(margins[worst]),
        "constraint_margins": tuple(float(value) for value in margins),
        "binding_constraint": labels[worst],
        "n_constraints": len(margins),
        "n_satisfied": int(sum(value > 0.0 for value in margins)),
    }
