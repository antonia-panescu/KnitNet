"""Fail-closed terminal records for methods lacking a released runnable arm."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from src.benchmarks.vienna.common import SEARCH_SECONDS, mark_unsupported

REASONS = {
    "drag_evo": (
        "The pinned official DRAG repository contains the runnable DRAG agent but no "
        "DRAG-EVO source or entry point. Only an orphaned Python bytecode cache names "
        "env_evo; reconstructing the published hybrid would violate the no-clean-room "
        "method policy."
    ),
}


def run(
    cell: Mapping[str, Any], *, scratch_root: Path, search_seconds: float = SEARCH_SECONDS
) -> dict[str, Any]:
    """Record a fail-closed "unsupported" outcome for a method with no released runnable arm."""
    del scratch_root
    method = str(cell["method"])
    if method not in REASONS or cell["arm"] != "native_60m":
        raise RuntimeError("Unsupported adapter received an unexpected cell")
    if float(search_seconds) != SEARCH_SECONDS:
        # Qualification invokes short horizons, but an unsupported scientific
        # cell always carries the frozen full-denominator 3,600-second censor.
        pass
    identity = {
        key: cell[key] for key in ("method", "arm", "dataset", "seed", "target_id", "target_name")
    }
    output_dir = Path(str(cell["output_dir"]))
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError("Refusing a nonempty unsupported output cell")
    mark_unsupported(output_dir, identity=identity, reason=REASONS[method], target_specific=False)
    return {
        **identity,
        "status": "unsupported",
        "solved": 0,
        "capped_tts_seconds": SEARCH_SECONDS,
        "reason": REASONS[method],
    }
