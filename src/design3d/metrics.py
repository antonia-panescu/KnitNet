"""Benchmark C3-prime scoring with fixed residue correspondence."""

from __future__ import annotations

import math
from pathlib import Path
import re
import subprocess
import time
import numpy as np
from .common import atomic_json

PRIMARY = "sc_tm_rna_fixed_c3"
RMSD = "sc_rmsd_projected_c3"
GDT = "sc_gdt_ts_projected_c3"
DEFAULT_USALIGN = Path("USalign")


def rna_d0(length: int) -> float:
    """Pinned US-align param_set.h::parameter_set4final_C3prime, in Angstrom."""
    if type(length) is not int or length < 1:
        raise ValueError("Normalization length must be a positive integer")
    for end, value in ((11, 0.3), (15, 0.4), (19, 0.5), (23, 0.6), (29, 0.7)):
        if length <= end:
            return value
    return 0.6 * math.sqrt(length - 0.5) - 2.5


def _points(values) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] != 3 or not len(result) or not np.isfinite(result).all():
        raise ValueError("Coordinates must be a nonempty finite N x 3 array")
    return result


def kabsch_superpose(moving, reference):
    """Least-squares superposition over the full correspondence, no reflection.

    Returns the superposed moving points and the centred reference, so RMSD and
    GDT_TS are computed from one superposition rather than two.
    """
    x, y = _points(moving), _points(reference)
    if x.shape != y.shape:
        raise ValueError("Kabsch inputs have unequal lengths")
    x, y = x - x.mean(axis=0), y - y.mean(axis=0)
    u, _, vt = np.linalg.svd(x.T @ y)
    correction = np.eye(3)
    correction[-1, -1] = 1.0 if np.linalg.det(u @ vt) >= 0 else -1.0
    return x @ (u @ correction @ vt), y


def kabsch_rmsd(moving, reference) -> float:
    """Full-correspondence least-squares RMSD that prohibits mirror reflection."""
    x, y = kabsch_superpose(moving, reference)
    return float(np.sqrt(np.mean(np.sum((x - y) ** 2, axis=1))))


def kabsch_gdt_ts(moving, reference) -> float:
    """GDT_TS on the same superposition and correspondence as ``kabsch_rmsd``.

    The single GDT definition in the codebase lives in ``src.design3d.reward`` and
    assumes its inputs are already superposed. This supplies the scorer's C3'
    superposition so TM, RMSD and GDT all describe one superposition problem.
    """
    from .reward import gdt_ts

    x, y = kabsch_superpose(moving, reference)
    return float(gdt_ts(x, y))


def tm_from_transform(moving, reference, rotation, translation, original_length: int) -> float:
    """Evaluate every prescribed pair under a proper rotation, with no trimming."""
    x, y = _points(moving), _points(reference)
    rotation, translation = np.asarray(rotation), np.asarray(translation)
    if x.shape != y.shape or len(x) > original_length:
        raise ValueError("TM correspondence lengths or original denominator are invalid")
    if (
        rotation.shape != (3, 3)
        or translation.shape != (3,)
        or not np.isfinite(rotation).all()
        or not np.isfinite(translation).all()
        or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-7, rtol=0)
        or not math.isclose(float(np.linalg.det(rotation)), 1.0, abs_tol=1e-7)
    ):
        raise ValueError("TM transform must be a finite proper rotation (no reflection)")
    squared = np.sum((x @ rotation.T + translation - y) ** 2, axis=1)
    return float(np.sum(1.0 / (1.0 + squared / rna_d0(original_length) ** 2)) / original_length)


def read_c3(path: Path) -> dict[int, dict]:
    """Read one normalized PDB chain/model. Do not infer or optimize residue maps."""
    residues, chains, model_count = {}, set(), 0
    for line in path.read_text().splitlines():
        if line.startswith("MODEL "):
            model_count += 1
            if model_count > 1:
                raise ValueError("Multiple models in scoring PDB")
        if not line.startswith(("ATOM  ", "HETATM")) or line[12:16].strip() != "C3'":
            continue
        if line[16:17].strip() or line[26:27].strip():
            raise ValueError("Alternate locations or insertion codes in normalized scoring PDB")
        index = int(line[22:26])
        chains.add(line[21:22])
        xyz = [float(line[start : start + 8]) for start in (30, 38, 46)]
        if index < 1 or index in residues or not all(math.isfinite(v) for v in xyz):
            raise ValueError("Duplicate/invalid residue ID or nonfinite C3' coordinate")
        if len(line) >= 60 and line[54:60].strip() and float(line[54:60]) <= 0:
            raise ValueError("Unobserved C3' atom has nonpositive occupancy")
        residues[index] = {"base": line[17:20].strip(), "xyz": xyz}
    if len(chains) > 1:
        raise ValueError("Multiple chains in normalized scoring PDB")
    return residues


def _write_c3(path: Path, points, bases: str) -> None:
    if len(points) != len(bases):
        raise ValueError("C3' output sequence/coordinate lengths differ")
    lines = []
    for i, (base, (x, y, z)) in enumerate(zip(bases, points), 1):
        # Das materialization and RhoFold PDB coordinates already have 3 decimals.
        lines.append(
            f"ATOM  {i:5d}  C3' {base:>3s} A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C"
        )
    path.write_text("\n".join(lines + ["TER", "END"]) + "\n")


def parse_usalign(text: str) -> dict:
    """Parse structure lengths, alignment length/RMSD and TM-score from US-align output.

    Raises:
        ValueError: If a required field is missing or numerically invalid.
    """

    def extract(pattern: str):
        match = re.search(pattern, text)
        if not match:
            raise ValueError(f"Missing US-align output field: {pattern}")
        return match

    lengths = [int(extract(rf"Length of Structure_{i}:\s*(\d+)").group(1)) for i in (1, 2)]
    aligned = extract(r"Aligned length=\s*(\d+),\s*RMSD=\s*([\d.eE+\-]+)")
    score = extract(
        r"TM-score=\s*([\d.eE+\-]+)\s*\(normalized by user-specified L=([\d.eE+\-]+) and d0=([\d.eE+\-]+)\)"
    )
    result = {
        "length_1": lengths[0],
        "length_2": lengths[1],
        "aligned_length": int(aligned.group(1)),
        "aligned_rmsd": float(aligned.group(2)),
        "tm_user": float(score.group(1)),
        "normalization_length": float(score.group(2)),
        "d0_printed": float(score.group(3)),
    }
    if (
        not all(math.isfinite(v) for v in result.values())
        or min(lengths) < 1
        or not 0 <= result["aligned_length"] <= min(lengths)
        or not 0 <= result["tm_user"] <= 1
        or result["aligned_rmsd"] < 0
    ):
        raise ValueError("Invalid US-align numerical output")
    return result


def parse_rotation(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read the rotation matrix and translation vector from a US-align matrix file."""
    rows = []
    for line in path.read_text().splitlines():
        values = line.split()
        if len(values) == 5 and values[0] in {"0", "1", "2"}:
            if int(values[0]) != len(rows):
                raise ValueError("Malformed US-align matrix row order")
            rows.append([float(v) for v in values[1:]])
    if len(rows) != 3:
        raise ValueError("Missing US-align rotation matrix")
    matrix = np.asarray(rows)
    return matrix[:, 1:], matrix[:, 0]


def _invoke(command: list[str], prefix: Path, timeout: float) -> str:
    """Persist exact argv/stdout/stderr even when an invocation fails."""
    started = time.monotonic()
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, check=False
        )
        stdout, stderr, returncode = result.stdout, result.stderr, result.returncode
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode(errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")
        returncode = None
    prefix.with_suffix(".stdout.txt").write_text(stdout)
    prefix.with_suffix(".stderr.txt").write_text(stderr)
    atomic_json(
        prefix.with_suffix(".command.json"),
        {
            "argv": command,
            "returncode": returncode,
            "elapsed_sec": time.monotonic() - started,
            "stdout": str(prefix.with_suffix(".stdout.txt")),
            "stderr": str(prefix.with_suffix(".stderr.txt")),
            "timeout_sec": timeout,
        },
    )
    if returncode != 0:
        raise RuntimeError(
            f"US-align {'timed out' if returncode is None else 'failed with exit ' + str(returncode)}: {prefix}"
        )
    return stdout


def score_coordinates(
    moving,
    reference,
    moving_bases: str,
    reference_bases: str,
    original_length: int,
    artifact_dir: Path,
    usalign: Path = DEFAULT_USALIGN,
    timeout: float = 120.0,
) -> dict:
    """Fixed TM and Kabsch RMSD, plus an independently labeled aligned diagnostic."""
    x, y = _points(moving), _points(reference)
    if x.shape != y.shape or len(x) < 3 or len(x) > original_length:
        raise ValueError("Scoring requires >=3 corresponding C3' atoms within original length")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    mobile, target = artifact_dir / "prediction.c3.pdb", artifact_dir / "reference.c3.pdb"
    _write_c3(mobile, x, moving_bases)
    _write_c3(target, y, reference_bases)
    alignment, matrix = artifact_dir / "fixed.fasta", artifact_dir / "fixed.rotation.txt"
    alignment.write_text(f">prediction\n{moving_bases}\n>reference\n{reference_bases}\n")
    common = [
        str(usalign.resolve()),
        str(mobile.resolve()),
        str(target.resolve()),
        "-mol",
        "RNA",
        "-atom",
        " C3'",
        "-u",
        str(original_length),
    ]
    fixed_command = common + ["-I", str(alignment.resolve()), "-m", str(matrix.resolve())]
    output = _invoke(fixed_command, artifact_dir / "fixed", timeout)
    fixed = parse_usalign(output)
    if (
        fixed["length_1"] != len(x)
        or fixed["length_2"] != len(y)
        or fixed["aligned_length"] != len(x)
        or fixed["normalization_length"] != original_length
        or abs(fixed["d0_printed"] - rna_d0(original_length)) > 0.00501
    ):
        raise ValueError("US-align changed fixed correspondences or RNA normalization")
    rotation, translation = parse_rotation(matrix)
    primary = tm_from_transform(x, y, rotation, translation, original_length)
    if abs(primary - fixed["tm_user"]) > 0.00002:
        raise ValueError("Saved transform does not reproduce fixed US-align TM-score")
    result = {
        PRIMARY: primary,
        RMSD: kabsch_rmsd(x, y),
        GDT: kabsch_gdt_ts(x, y),
        "rna_d0_angstrom": rna_d0(original_length),
        "scoring_c3_positions_count": len(x),
        "scoring_c3_coverage": len(x) / original_length,
        "fixed_tm_printed": fixed["tm_user"],
        "scoring_artifact_dir": str(artifact_dir.resolve()),
        "diagnostic_status": "failed",
        "diagnostic_error": None,
        "sc_tm_rna_aligned_c3": None,
        "usalign_aligned_rmsd": None,
        "usalign_aligned_length": None,
        "usalign_alignment_coverage": None,
        "usalign_alignment_coverage_of_scored_positions": None,
    }
    try:
        diagnostic = parse_usalign(_invoke(common, artifact_dir / "aligned", timeout))
        if (
            diagnostic["length_1"] != len(x)
            or diagnostic["length_2"] != len(y)
            or diagnostic["normalization_length"] != original_length
        ):
            raise ValueError("US-align diagnostic length mismatch")
        result.update(
            diagnostic_status="scored",
            sc_tm_rna_aligned_c3=diagnostic["tm_user"],
            usalign_aligned_rmsd=diagnostic["aligned_rmsd"],
            usalign_aligned_length=diagnostic["aligned_length"],
            usalign_alignment_coverage=diagnostic["aligned_length"] / original_length,
            usalign_alignment_coverage_of_scored_positions=diagnostic["aligned_length"] / len(x),
        )
    except (ValueError, RuntimeError, OSError) as exc:
        # An optional aligned diagnostic cannot replace or invalidate a valid primary.
        result["diagnostic_error"] = f"{type(exc).__name__}: {exc}"
    atomic_json(
        artifact_dir / "alignment.json",
        {
            "metrics": result,
            "fixed_command": fixed_command,
            "aligned_command": common,
            "fixed_parsed": fixed,
            "fixed_rotation": rotation.tolist(),
            "fixed_translation": translation.tolist(),
        },
    )
    # Successful calls need only one compact audit record. Preserve command/raw
    # output and inputs on failure; source PDBs and maps remain the real inputs.
    if result["diagnostic_status"] == "scored":
        for name in (
            "prediction.c3.pdb",
            "reference.c3.pdb",
            "fixed.fasta",
            "fixed.rotation.txt",
            "fixed.stdout.txt",
            "fixed.stderr.txt",
            "fixed.command.json",
            "aligned.stdout.txt",
            "aligned.stderr.txt",
            "aligned.command.json",
        ):
            (artifact_dir / name).unlink(missing_ok=True)
    return result
