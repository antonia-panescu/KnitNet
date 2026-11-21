"""Adapter for the FastDesign divide-and-conquer design pipeline with a wall-clock observer."""

from __future__ import annotations

import csv
from decimal import Decimal
import importlib.util
import math
from pathlib import Path
import random
from types import SimpleNamespace
import sys
import time
from typing import Any, Mapping

import numpy as np
import RNA

from src.benchmarks.vienna.common import (
    CellRecorder,
    SEARCH_SECONDS,
    choice_with_uniform_fallback,
)


class SearchFinished(Exception):
    """Private first-exact or wall-clock control flow."""


def load_source(source_root: Path) -> Any:
    """Load the FastDesign source module from disk."""
    sys.path.insert(0, str(source_root))
    spec = importlib.util.spec_from_file_location(
        "h131_official_fastdesign", source_root / "main.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load official FastDesign source")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def knitnet_initial_list(
    scratch_root: Path, cell: Mapping[str, Any], roots_path: Path | None = None
) -> list[str]:
    """Return the 10 best-scoring KnitNet root sequences to seed FastDesign's initial list."""
    path = roots_path or (
        scratch_root
        / "runtime/cells/knitnet_union37m/native_b96"
        / str(cell["dataset"])
        / f"seed_{cell['seed']}"
        / str(cell["target_id"]).replace(":", "_")
        / "roots.csv"
    )
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 96:
        raise RuntimeError("FastDesign learned arm requires exactly 96 frozen KnitNet roots")
    rows.sort(
        key=lambda row: (
            -int(row["vienna_exact"]),
            -float(row["pair_jaccard"]),
            -float(row["paired_position_mcc"]),
            int(row["sample_idx"]),
        )
    )
    return [row["generated_sequence"] for row in rows[:10]]


def run(
    cell: Mapping[str, Any],
    *,
    scratch_root: Path,
    search_seconds: float = SEARCH_SECONDS,
    knitnet_roots_path: Path | None = None,
) -> dict[str, Any]:
    """Run the FastDesign baseline for one benchmark cell and return its summary record."""
    if cell["method"] != "fastdesign" or cell["arm"] not in ("native_60m", "knitnet_roots_60m"):
        raise RuntimeError("FastDesign adapter received the wrong cell")
    if RNA.__version__ != "2.6.4":
        raise RuntimeError(f"FastDesign requires ViennaRNA 2.6.4, observed {RNA.__version__}")
    output_dir = Path(str(cell["output_dir"]))
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError("Refusing a nonempty FastDesign output cell")
    total_start = time.monotonic()
    RNA.params_load_RNA_Turner2004()
    RNA.cvar.temperature = 37.0
    RNA.cvar.dangles = 2
    source_root = scratch_root / "sources/fastdesign"
    source = load_source(source_root)
    source.args = SimpleNamespace(
        object="pd",
        k=10,
        t=1,
        nomfe=False,
        nosm=False,
        stay=2000,
        init="cg",
        log=False,
        motif_path=str(source_root / "data/easy_motifs.txt"),
        motif_size=3,
        k_prune=90,
        step=5000,
        poststep=2500,
        step_redesign=500,
        worker_count=1,
        batch_size=1,
        rawscore=False,
    )
    source.configure_global()
    seed = int(cell["seed"])
    source.SEED_RANDOM = seed
    np.random.seed(seed)
    random.seed(seed)
    target = str(cell["target_structure"])
    learned = (
        knitnet_initial_list(scratch_root, cell, knitnet_roots_path)
        if cell["arm"] == "knitnet_roots_60m"
        else None
    )
    recorder = CellRecorder(
        output_dir=output_dir,
        identity={
            key: cell[key]
            for key in ("method", "arm", "dataset", "seed", "target_id", "target_name")
        },
        target_structure=target,
        horizon_seconds=search_seconds,
    )
    if learned is not None:
        for sequence in learned:
            predicted, energy = RNA.fold(sequence)
            recorder.observe(
                search_elapsed_seconds=0.0,
                sequence=sequence,
                predicted_structure=predicted,
                energy_kcal_mol=float(energy),
                logical_calls=0,
                physical_folds=0,
                model_forwards=0,
                source="fastdesign_knitnet_initial_list",
            )
    original_pd = source.position_ed_pd_mfe
    original_pd_v0 = source.position_ed_pd_mfe_v0
    original_samfeo_structure = source.samfeo_structure
    search_start: float | None = None
    physical_folds = 0
    bounded_probability_repairs = 0

    def bounded_probability_defect(result: Any, *, v0: bool = False) -> Any:
        nonlocal bounded_probability_repairs
        defects, objective, structures = result
        finite_defects = []
        repaired = False
        for value in defects:
            numeric = float(value)
            if not math.isfinite(numeric) or not 0.0 <= numeric <= 1.0:
                numeric = 1.0
                repaired = True
            finite_defects.append(numeric)
        numeric_objective = float(objective)
        lower, upper = (-1.0, 0.0) if v0 else (0.0, 1.0)
        if not math.isfinite(numeric_objective) or not lower <= numeric_objective <= upper:
            # The target probability is numerically unavailable.  Its
            # conservative bounded value is zero: pd=1 for the primary
            # objective and -p=0 for the released v0 representation.
            objective = Decimal("0") if v0 else Decimal("1")
            repaired = True
        if repaired:
            bounded_probability_repairs += 1
        return finite_defects, objective, structures

    def observe_full(sequence: str) -> None:
        nonlocal physical_folds
        if search_start is None:
            raise RuntimeError("FastDesign objective ran before its search clock")
        elapsed = time.monotonic() - search_start
        if elapsed >= search_seconds:
            raise SearchFinished
        predicted, energy = RNA.fold(sequence)
        physical_folds += 1
        event = recorder.observe(
            search_elapsed_seconds=elapsed,
            sequence=sequence,
            predicted_structure=predicted,
            energy_kcal_mol=float(energy),
            logical_calls=physical_folds,
            physical_folds=physical_folds,
            model_forwards=0,
            source="fastdesign_full_structure_objective",
        )
        if event.exact:
            raise SearchFinished

    def observed_pd(
        sequence: str,
        structure: str,
        constraint: str | None = None,
        scale: bool = True,
    ):
        result = bounded_probability_defect(
            original_pd(sequence, structure, constraint=constraint, scale=scale)
        )
        if len(sequence) == len(target) and structure == target:
            observe_full(sequence)
        elif search_start is not None and time.monotonic() - search_start >= search_seconds:
            raise SearchFinished
        return result

    def observed_pd_v0(sequence: str, structure: str, scale: bool = True):
        result = bounded_probability_defect(
            original_pd_v0(sequence, structure, scale=scale), v0=True
        )
        if len(sequence) == len(target) and structure == target:
            observe_full(sequence)
        elif search_start is not None and time.monotonic() - search_start >= search_seconds:
            raise SearchFinished
        return result

    def initialized_final(target_structure: str, function: Any, steps: int, k: int, **kwargs: Any):
        if learned is not None:
            kwargs["initial_list"] = learned
        return original_samfeo_structure(target_structure, function, steps, k, **kwargs)

    source.position_ed_pd_mfe = observed_pd
    source.f_obj = observed_pd
    source.position_ed_pd_mfe_v0 = observed_pd_v0
    source.samfeo_structure = initialized_final
    setup_seconds = time.monotonic() - total_start
    search_start = time.monotonic()
    degenerate_probability_fallbacks = 0

    def record_probability_fallback() -> None:
        nonlocal degenerate_probability_fallbacks
        degenerate_probability_fallbacks += 1

    original_choice = np.random.choice
    np.random.choice = choice_with_uniform_fallback(
        original_choice,
        on_fallback=record_probability_fallback,
    )
    try:
        try:
            result = source.design_pipeline(str(cell["target_name"]), target, seed=seed)
            for item in result[0]:
                sequence = item.seq
                if time.monotonic() - search_start >= search_seconds:
                    break
                predicted, energy = RNA.fold(sequence)
                physical_folds += 1
                recorder.observe(
                    search_elapsed_seconds=time.monotonic() - search_start,
                    sequence=sequence,
                    predicted_structure=predicted,
                    energy_kcal_mol=float(energy),
                    logical_calls=physical_folds,
                    physical_folds=physical_folds,
                    model_forwards=0,
                    source="fastdesign_returned_frontier",
                )
        except SearchFinished:
            pass
    finally:
        np.random.choice = original_choice
    return recorder.finalize(
        setup_seconds=setup_seconds,
        search_seconds=min(time.monotonic() - search_start, search_seconds),
        total_seconds=time.monotonic() - total_start,
        # The released divide/conquer pipeline can spend the entire horizon
        # optimizing submotifs before it emits its first full-length sequence.
        # That is a valid unsolved endpoint, not an adapter-integrity failure.
        allow_empty=True,
        extra_summary={
            "full_length_candidate_observed": recorder.observation_count > 0,
            "degenerate_probability_fallbacks": degenerate_probability_fallbacks,
            "bounded_probability_repairs": bounded_probability_repairs,
        },
    )
