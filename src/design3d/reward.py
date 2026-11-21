"""C4-prime GDT/RMSD reward used by the completed KnitNet 3D benchmark.

The released threshold bonuses are preserved. Final scTM uses C3-prime
coordinates and is computed separately in metrics.py.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path

import numpy as np

C4_PRIME_NAME = "C4'"


@dataclass(frozen=True)
class RewardWeights:
    """Scaling factors and bonus thresholds of the RIDER reward.

    ``released`` reproduces RIDER's released ``trainer_rl.py`` and is the default used
    by the 3D benchmark. The RIDER paper prints ``tau_gdt=0.5`` and ``tau_rmsd=2.0``,
    while the released trainer and this benchmark use ``0.45`` and ``3.0``. The scaling
    factors agree between the two sources, and only these two thresholds differ, with
    the released values firing the bonus more readily.
    """

    name: str = "released"
    gdt_scale: float = 5.0
    rmsd_scale: float = 0.5
    bonus_gdt_weight: float = 100.0
    bonus_rmsd_weight: float = 20.0
    tau_gdt: float = 0.45
    tau_rmsd: float = 3.0

    def fingerprint(self) -> dict:
        """Return the weights as a plain dict, for recording alongside a reward."""
        return asdict(self)


RELEASED_WEIGHTS = RewardWeights()


def _points(values) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3 or not len(array) or not np.isfinite(array).all():
        raise ValueError("Coordinates must be a nonempty finite N x 3 array")
    return array


def kabsch_rotation(mobile, reference) -> np.ndarray:
    """Proper rotation ``R`` with ``mobile @ R.T`` best matching ``reference``.

    Matches ``MDAnalysis.analysis.align.rotation_matrix`` in convention and in
    its assumption that both inputs are already centred. Reflections are
    excluded, so the result is always a rotation.
    """
    x, y = _points(mobile), _points(reference)
    if x.shape != y.shape:
        raise ValueError("Rotation inputs must have equal shape")
    u, _, vt = np.linalg.svd(x.T @ y)
    correction = np.eye(3)
    correction[-1, -1] = 1.0 if np.linalg.det(vt.T @ u.T) >= 0 else -1.0
    return vt.T @ correction @ u.T


def superposed_rmsd(mobile, reference) -> float:
    """Optimally superposed RMSD, centring both inputs first."""
    x, y = _points(mobile), _points(reference)
    if x.shape != y.shape:
        raise ValueError("RMSD inputs must have equal shape")
    x = x - x.mean(axis=0)
    y = y - y.mean(axis=0)
    rotation = kabsch_rotation(x, y)
    return float(np.sqrt(np.mean(np.sum((x @ rotation.T - y) ** 2, axis=1))))


def tm_score_protein_scale(prediction, reference) -> float:
    """TM-score as released by RIDER: protein ``d0``, no correspondence search.

    Retained verbatim for reward-space fidelity. The benchmark's reported
    TM-score is a different quantity computed by US-align on C3' with the RNA
    length scale, and the two must never be conflated.
    """
    x, y = _points(prediction), _points(reference)
    if x.shape != y.shape:
        raise ValueError("TM-score inputs must have equal shape")
    length = len(y)
    d0 = 1.24 * np.cbrt(length - 15) - 1.8
    distances = np.linalg.norm(x - y, axis=1)
    value = float(np.sum(1.0 / (1.0 + (distances / d0) ** 2)) / length)
    return 0.0 if not math.isfinite(value) else value


def gdt_ts(prediction, reference) -> float:
    """GDT_TS over fixed correspondence: mean fraction within 1/2/4/8 Angstrom."""
    x, y = _points(prediction), _points(reference)
    if x.shape != y.shape:
        raise ValueError("GDT inputs must have equal shape")
    distances = np.linalg.norm(y - x, axis=1)
    fractions = [
        float((distances < cutoff).sum()) / distances.size for cutoff in (1.0, 2.0, 4.0, 8.0)
    ]
    value = float(np.mean(fractions))
    return 0.0 if not math.isfinite(value) else value


def align_reference(prediction, reference) -> tuple[np.ndarray, np.ndarray]:
    """Centre both point sets and rotate the reference onto the prediction.

    This reproduces the released evaluator's ordering exactly, which matters:
    RMSD is recomputed under its own superposition and is therefore unaffected,
    but GDT_TS and TM-score are evaluated on these rotated coordinates.
    """
    x, y = _points(prediction), _points(reference)
    if x.shape != y.shape:
        raise ValueError("Prediction and reference must have equal shape")
    x = x - x.mean(axis=0)
    y = y - y.mean(axis=0)
    return x, y @ kabsch_rotation(y, x).T


def structural_metrics(prediction_c4, reference_c4) -> dict:
    """GDT_TS, RMSD and TM-score on corresponding C4' atoms."""
    predicted, rotated_reference = align_reference(prediction_c4, reference_c4)
    return {
        "gdt_ts": gdt_ts(predicted, rotated_reference),
        "rmsd": superposed_rmsd(predicted, rotated_reference),
        "tm_score_protein_scale": tm_score_protein_scale(predicted, rotated_reference),
        "n_positions": int(len(predicted)),
    }


def reward_from_metrics(
    gdt_ts_value: float, rmsd_value: float, weights: RewardWeights = RELEASED_WEIGHTS
) -> dict:
    """``R_gdt_rmsd`` plus the threshold bonus, from already-computed metrics."""
    for value, label in ((gdt_ts_value, "GDT_TS"), (rmsd_value, "RMSD")):
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{label} must be a finite number")
    if rmsd_value < 0 or not 0 <= gdt_ts_value <= 1:
        raise ValueError("GDT_TS must lie in [0, 1] and RMSD must be nonnegative")
    base = -((rmsd_value * weights.rmsd_scale) ** 2) + (gdt_ts_value * weights.gdt_scale) ** 2
    if gdt_ts_value > weights.tau_gdt:
        bonus = (gdt_ts_value - weights.tau_gdt) * weights.bonus_gdt_weight
        branch = "gdt"
    elif rmsd_value < weights.tau_rmsd:
        bonus = (weights.tau_rmsd - rmsd_value) * weights.bonus_rmsd_weight
        branch = "rmsd"
    else:
        bonus, branch = 0.0, "none"
    return {
        "reward": float(base + bonus),
        "base_reward": float(base),
        "bonus_reward": float(bonus),
        "bonus_branch": branch,
    }


def structural_reward(
    prediction_c4, reference_c4, weights: RewardWeights = RELEASED_WEIGHTS
) -> dict:
    """Full record: metrics, reward decomposition, and the weights used.

    The returned mapping is what an arm should persist per oracle call, so that
    a reward trace can be recomputed later without re-running the oracle.
    """
    metrics = structural_metrics(prediction_c4, reference_c4)
    reward = reward_from_metrics(metrics["gdt_ts"], metrics["rmsd"], weights)
    return {
        **metrics,
        **reward,
        "weights": weights.fingerprint(),
        "atom": C4_PRIME_NAME,
        "correspondence": "fixed index order",
    }


def c4_map_from_pdb(path: Path) -> dict[int, list[float]]:
    """C4' coordinates keyed by residue number.

    A reference structure need not carry a C4' atom for every residue: a
    deposited model may omit disordered atoms, so a 65-residue target can supply
    64 C4' positions. Returning a map lets a caller intersect the positions that
    both structures actually provide, which is what the C3' scorer does with
    ``scoring_c3_positions_1based``. Ordering by file position instead would
    silently pair residue i of one structure with residue i+1 of the other.
    """
    coordinates, models = {}, 0
    for line in Path(path).read_text().splitlines():
        if line.startswith("MODEL "):
            models += 1
            if models > 1:
                raise ValueError(f"Multiple models in reward PDB: {path}")
        if not line.startswith(("ATOM  ", "HETATM")) or line[12:16].strip() != C4_PRIME_NAME:
            continue
        if line[16:17].strip() or line[26:27].strip():
            raise ValueError(f"Alternate location or insertion code in reward PDB: {path}")
        chain, number = line[21:22], int(line[22:26])
        if number in coordinates:
            raise ValueError(f"Duplicate C4' residue in reward PDB: {path}")
        coordinates[number] = ([float(line[start : start + 8]) for start in (30, 38, 46)], chain)
    if len({chain for _, chain in coordinates.values()}) > 1:
        raise ValueError(f"Multiple chains in reward PDB: {path}")
    if not coordinates:
        raise ValueError(f"No C4' atoms in reward PDB: {path}")
    return {number: xyz for number, (xyz, _) in coordinates.items()}
