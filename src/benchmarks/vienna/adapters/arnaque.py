"""Adapter for the aRNAque evolutionary design baseline under the Vienna benchmark contract."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path
import sys
import time
from typing import Any, Mapping

import numpy as np
import pandas as pd
import RNA

from src.benchmarks.vienna.common import (
    CellRecorder,
    SEARCH_SECONDS,
    choice_with_uniform_fallback,
)

P_N = [0.7, 0.1, 0.1, 0.1]
P_C = [0.4, 0.5, 0.1, 0.0, 0.0, 0.0]


def load_source(source_root: Path) -> tuple[Any, Any]:
    """Load the aRNAque source module and its ``Landscape`` fitness class from disk."""
    source_dir = source_root / "src"
    sys.path.insert(0, str(source_dir))
    spec = importlib.util.spec_from_file_location(
        "h131_official_arnaque", source_dir / "aRNAque.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load official aRNAque source")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    from utilities.Landscape import Landscape

    return module, Landscape


def knitnet_roots(
    scratch_root: Path, cell: Mapping[str, Any], roots_path: Path | None = None
) -> list[str]:
    """Load the 96 frozen KnitNet-generated root sequences for the learned-initialization arm."""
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
    rows.sort(key=lambda row: int(row["sample_idx"]))
    if len(rows) != 96 or [int(row["sample_idx"]) for row in rows] != list(range(96)):
        raise RuntimeError("aRNAque learned arm requires frozen KnitNet sample_idx 0..95")
    if any(row["target_id"] != str(cell["target_id"]) for row in rows):
        raise RuntimeError("aRNAque KnitNet roots have the wrong target identity")
    return [row["generated_sequence"] for row in rows]


def score(sequences: list[str], target: str) -> tuple[list[str], list[float], list[float]]:
    """Fold each sequence with ViennaRNA and score it against the target structure."""
    structures, mfes, evaluations = [], [], []
    for sequence in sequences:
        compound = RNA.fold_compound(sequence)
        structure, energy = compound.mfe()
        structures.append(structure)
        mfes.append(float(energy))
        evaluations.append(float(compound.eval_structure(target)))
    return structures, mfes, evaluations


def run(
    cell: Mapping[str, Any],
    *,
    scratch_root: Path,
    search_seconds: float = SEARCH_SECONDS,
    knitnet_roots_path: Path | None = None,
) -> dict[str, Any]:
    """Run the aRNAque baseline for one benchmark cell and return its summary record."""
    if cell["method"] != "arnaque" or cell["arm"] not in ("native_60m", "knitnet_roots_60m"):
        raise RuntimeError("aRNAque adapter received the wrong cell")
    if RNA.__version__ != "2.6.4":
        raise RuntimeError(f"aRNAque requires ViennaRNA 2.6.4, observed {RNA.__version__}")
    output_dir = Path(str(cell["output_dir"]))
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError("Refusing a nonempty aRNAque output cell")
    total_start = time.monotonic()
    RNA.params_load_RNA_Turner2004()
    RNA.cvar.temperature = 37.0
    RNA.cvar.dangles = 2
    source, Landscape = load_source(scratch_root / "sources/arnaque")
    seed = int(cell["seed"])
    source.random.seed(seed)
    np.random.seed(seed)
    target = str(cell["target_structure"])
    landscape = Landscape(target)
    positions = source.get_bp_position(target)
    positions["hairpins"] = []
    native_sequences = source.init(100, landscape, constraints=None, npseed=seed)
    sequences = (
        native_sequences
        if cell["arm"] == "native_60m"
        else knitnet_roots(scratch_root, cell, knitnet_roots_path) + native_sequences[96:]
    )
    if len(sequences) != 100:
        raise RuntimeError("aRNAque initialization must contain 100 sequences")
    structures, mfes, evaluations = score(sequences, target)
    fitness = source.hamming(structures, landscape)
    population = pd.DataFrame(
        np.asarray([sequences, structures, mfes, fitness, evaluations], dtype=object).T,
        columns=["RNA_sequence", "RNA_structure", "Mfes", "Fitness", "Evals"],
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
    for sequence, structure, energy in zip(sequences, structures, mfes):
        recorder.observe(
            search_elapsed_seconds=0.0,
            sequence=sequence,
            predicted_structure=structure,
            energy_kcal_mol=energy,
            logical_calls=0,
            physical_folds=0,
            model_forwards=0,
            source=(
                "arnaque_native_initialization"
                if cell["arm"] == "native_60m"
                else "arnaque_knitnet_initialization"
            ),
        )
    setup_seconds = time.monotonic() - total_start
    search_start = time.monotonic()
    generation = 0
    physical_folds = 0
    degenerate_probability_fallbacks = 0
    original_choice = source.npchoice

    def record_probability_fallback() -> None:
        nonlocal degenerate_probability_fallbacks
        degenerate_probability_fallbacks += 1

    source.npchoice = choice_with_uniform_fallback(
        original_choice,
        on_fallback=record_probability_fallback,
    )
    try:
        while not recorder.solved and time.monotonic() - search_start < search_seconds:
            elite = source.elite(population, 10, weight="Fitness")
            selected = source.select(population, 100, "NED")
            distribution = source.gen_point_mutation_dist(100, positions, None)
            mutated = source.mutate(
                selected, positions, P_N, P_C, distribution, None, False
            ) + list(elite[:, 0])
            next_structures, next_mfes, next_evaluations = score(mutated, target)
            completed = time.monotonic() - search_start
            if completed > search_seconds:
                break
            physical_folds += len(mutated)
            next_fitness = source.hamming(next_structures, landscape)
            population = pd.DataFrame(
                np.asarray(
                    [mutated, next_structures, next_mfes, next_fitness, next_evaluations],
                    dtype=object,
                ).T,
                columns=["RNA_sequence", "RNA_structure", "Mfes", "Fitness", "Evals"],
            )
            generation += 1
            for sequence, structure, energy in zip(mutated, next_structures, next_mfes):
                event = recorder.observe(
                    search_elapsed_seconds=completed,
                    sequence=sequence,
                    predicted_structure=structure,
                    energy_kcal_mol=energy,
                    logical_calls=physical_folds,
                    physical_folds=physical_folds,
                    model_forwards=0,
                    source=f"arnaque_generation_{generation}",
                )
                if event.exact:
                    break
    finally:
        source.npchoice = original_choice
    return recorder.finalize(
        setup_seconds=setup_seconds,
        search_seconds=min(time.monotonic() - search_start, search_seconds),
        total_seconds=time.monotonic() - total_start,
        extra_summary={
            "degenerate_probability_fallbacks": degenerate_probability_fallbacks,
        },
    )
