"""GREED-RNA official-source adapter with a non-steering Vienna observer."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import time
from typing import Any, Mapping

import RNA

from src.benchmarks.vienna.common import CellRecorder, SEARCH_SECONDS


class FirstExact(Exception):
    """Private control-flow exception implementing the registered stop."""


class PostInitializationTime:
    """Present GREED-RNA with a wall clock that excludes its first evaluation."""

    def __init__(self) -> None:
        self.anchor: float | None = None
        self.search_start: float | None = None

    def time(self) -> float:
        """Return a clock value that freezes during setup and advances once search starts."""
        now = time.monotonic()
        if self.anchor is None:
            self.anchor = now
        if self.search_start is None:
            return self.anchor
        return self.anchor + (now - self.search_start)


def load_source(path: Path) -> Any:
    """Load the GREED-RNA source module from ``path``."""
    spec = importlib.util.spec_from_file_location("h131_official_greed_rna", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load official GREED-RNA source: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run(
    cell: Mapping[str, Any], *, scratch_root: Path, search_seconds: float = SEARCH_SECONDS
) -> dict[str, Any]:
    """Run the GREED-RNA baseline for one benchmark cell and return its summary record."""
    if cell["method"] != "greed_rna" or cell["arm"] != "native_60m":
        raise RuntimeError("GREED-RNA adapter received the wrong cell")
    if RNA.__version__ != "2.6.4":
        raise RuntimeError(f"GREED-RNA requires ViennaRNA 2.6.4, observed {RNA.__version__}")
    output_dir = Path(str(cell["output_dir"]))
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError("Refusing a nonempty GREED-RNA output cell")
    total_start = time.monotonic()
    source_path = scratch_root / "sources/greed-rna/Source-code/GREED-RNA.py"
    source = load_source(source_path)
    source_clock = PostInitializationTime()
    source.time = source_clock
    parameter_path = source_path.parent / "rna_turner2004.par"
    RNA.params_load(str(parameter_path))
    RNA.cvar.temperature = 37.0
    RNA.cvar.dangles = 2
    setup_seconds = time.monotonic() - total_start
    recorder = CellRecorder(
        output_dir=output_dir,
        identity={
            key: cell[key]
            for key in ("method", "arm", "dataset", "seed", "target_id", "target_name")
        },
        target_structure=str(cell["target_structure"]),
        horizon_seconds=search_seconds,
    )
    original_evaluate = source.evaluate
    search_start: float | None = None
    first = True

    def observed_evaluate(sequence: str, target: str, min_gc: float, max_gc: float):
        nonlocal first, search_start
        result = original_evaluate(sequence, target, min_gc, max_gc)
        predicted = str(result[0])
        if first:
            elapsed = 0.0
            first = False
            search_start = time.monotonic()
            source_clock.search_start = search_start
        else:
            assert search_start is not None
            elapsed = min(time.monotonic() - search_start, search_seconds)
        event = recorder.observe(
            search_elapsed_seconds=elapsed,
            sequence=sequence,
            predicted_structure=predicted,
            logical_calls=recorder.observation_count + 1,
            physical_folds=recorder.observation_count + 1,
            model_forwards=0,
            source="greed_rna_native_evaluation",
        )
        if event.exact:
            raise FirstExact
        return result

    source.evaluate = observed_evaluate
    import random

    random.seed(int(cell["seed"]))
    try:
        source.greed(
            str(cell["target_structure"]),
            0.4,
            0.6,
            1,
            0.01,
            50,
            1.2,
            int(search_seconds),
        )
    except FirstExact:
        pass
    if search_start is None:
        raise RuntimeError("GREED-RNA made no candidate evaluation")
    search_elapsed = min(time.monotonic() - search_start, search_seconds)
    return recorder.finalize(
        setup_seconds=setup_seconds,
        search_seconds=search_elapsed,
        total_seconds=time.monotonic() - total_start,
    )
