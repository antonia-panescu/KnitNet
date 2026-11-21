"""SAMFEO official-source adapter with frozen native defaults and wall-clock stop."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import random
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
    """Private control flow for first-exact or wall-clock termination."""


def load_source(source_root: Path) -> Any:
    """Load the SAMFEO source module from disk."""
    sys.path.insert(0, str(source_root))
    spec = importlib.util.spec_from_file_location("h131_official_samfeo", source_root / "main.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load official SAMFEO source")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def configure_vienna(source_root: Path) -> None:
    """Configure ViennaRNA parameters for SAMFEO, loading Turner 2004 energies."""
    if RNA.__version__ != "2.6.4":
        raise RuntimeError(f"SAMFEO requires ViennaRNA 2.6.4, observed {RNA.__version__}")
    parameter = source_root / "rna_turner2004.par"
    if parameter.is_file():
        RNA.params_load(str(parameter))
    else:
        RNA.params_load_RNA_Turner2004()
    RNA.cvar.temperature = 37.0
    RNA.cvar.dangles = 2


def run(
    cell: Mapping[str, Any], *, scratch_root: Path, search_seconds: float = SEARCH_SECONDS
) -> dict[str, Any]:
    """Run the SAMFEO baseline for one benchmark cell and return its summary record."""
    if cell["method"] != "samfeo" or cell["arm"] != "native_60m":
        raise RuntimeError("SAMFEO adapter received the wrong cell")
    output_dir = Path(str(cell["output_dir"]))
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError("Refusing a nonempty SAMFEO output cell")
    total_start = time.monotonic()
    source_root = scratch_root / "sources/samfeo"
    configure_vienna(source_root)
    source = load_source(source_root)
    source.objective_name = "probability_defect"
    source.name_pair = "cg"
    source.seed_np = int(cell["seed"])
    source.STAY = 2000
    np.random.seed(int(cell["seed"]))
    random.seed(int(cell["seed"]))
    recorder = CellRecorder(
        output_dir=output_dir,
        identity={
            key: cell[key]
            for key in ("method", "arm", "dataset", "seed", "target_id", "target_name")
        },
        target_structure=str(cell["target_structure"]),
        horizon_seconds=search_seconds,
    )
    original_init = source.init_k
    original_objective = source.position_ed_pd_mfe
    search_start: float | None = None
    bounded_probability_repairs = 0

    def initialized(target: str, positions: object, k: int):
        nonlocal search_start
        population = original_init(target, positions, k)
        search_start = time.monotonic()
        return population

    def observed_objective(sequence: str, target: str):
        nonlocal bounded_probability_repairs
        if search_start is None:
            raise RuntimeError("SAMFEO objective ran before native initialization completed")
        defects, negative_probability, structures = original_objective(sequence, target)
        repaired = False
        finite_defects = []
        for value in defects:
            numeric = float(value)
            if not math.isfinite(numeric) or not 0.0 <= numeric <= 1.0:
                numeric = 1.0
                repaired = True
            finite_defects.append(numeric)
        numeric_probability = float(negative_probability)
        if not math.isfinite(numeric_probability) or not -1.0 <= numeric_probability <= 0.0:
            # This released objective stores -P(target).  If Vienna's
            # partition-function path returns an impossible value, use the
            # conservative zero-probability boundary instead of a NaN weight.
            negative_probability = 0.0
            repaired = True
        if repaired:
            bounded_probability_repairs += 1
        result = finite_defects, negative_probability, structures
        elapsed = (
            0.0
            if recorder.observation_count == 0
            else min(time.monotonic() - search_start, search_seconds)
        )
        predicted, energy = RNA.fold(sequence)
        event = recorder.observe(
            search_elapsed_seconds=elapsed,
            sequence=sequence,
            predicted_structure=predicted,
            energy_kcal_mol=float(energy),
            logical_calls=recorder.observation_count + 1,
            physical_folds=recorder.observation_count + 1,
            model_forwards=0,
            source="samfeo_probability_defect_evaluation",
        )
        if event.exact or time.monotonic() - search_start >= search_seconds:
            raise SearchFinished
        return result

    source.init_k = initialized
    source.position_ed_pd_mfe = observed_objective
    setup_seconds = time.monotonic() - total_start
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
            # The huge iteration ceiling makes the registered wall clock, first exact,
            # or SAMFEO's own published convergence rule the effective stop.
            source.samfeo(
                str(cell["target_structure"]),
                2_000_000_000,
                k=10,
                t=1,
                check_mfe=True,
                sm=True,
                freq_print=10_000,
            )
        except SearchFinished:
            pass
    finally:
        np.random.choice = original_choice
    if search_start is None:
        raise RuntimeError("SAMFEO did not complete native initialization")
    search_elapsed = min(time.monotonic() - search_start, search_seconds)
    return recorder.finalize(
        setup_seconds=setup_seconds,
        search_seconds=search_elapsed,
        total_seconds=time.monotonic() - total_start,
        extra_summary={
            "degenerate_probability_fallbacks": degenerate_probability_fallbacks,
            "bounded_probability_repairs": bounded_probability_repairs,
        },
    )
