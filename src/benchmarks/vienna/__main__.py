"""Run one native baseline cell with the registered ViennaRNA protocol."""

import argparse
import importlib
import json
from pathlib import Path

from src.evaluation.cli import project_path, read_panel

METHODS = {
    name: name
    for name in (
        "arnaque",
        "desirna",
        "drag",
        "fastdesign",
        "learna",
        "nemo",
        "rnaifold",
        "samfeo",
        "samplingdesign",
        "sentrna",
        "greed_rna",
    )
}
METHODS.update(meta_learna="learna", meta_learna_adapt="learna", drag_evo="unsupported")
DATASETS = {
    "eterna100": "eterna100_v2",
    "rfam_learn": "rfam_learn_test",
    "rfam_taneda": "rfam_taneda",
}


def main():
    """Resolve one benchmark target and dispatch it to the requested method's adapter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--benchmark", choices=DATASETS, required=True)
    parser.add_argument("--target-index", type=int, required=True)
    parser.add_argument("--assets", type=Path, default=Path("external/vienna_baselines"))
    parser.add_argument("--output", type=Path, default=Path("outputs/vienna_baselines"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    _, rows = read_panel(args.benchmark)
    if not 0 <= args.target_index < len(rows):
        raise ValueError("Target index is outside the registered panel")
    row = rows[args.target_index]
    cell = {
        "method": args.method,
        "arm": "native_60m",
        "dataset": DATASETS[args.benchmark],
        "seed": 42,
        "target_id": f"target_{args.target_index}",
        "target_name": row["name"],
        "target_structure": row["structure"],
        "target_length": len(row["structure"]),
        "output_dir": str(
            project_path(args.output) / args.method / args.benchmark / f"{args.target_index:04d}"
        ),
    }
    if args.dry_run:
        print(json.dumps(cell, indent=2))
        return
    module = importlib.import_module(f"src.benchmarks.vienna.adapters.{METHODS[args.method]}")
    result = module.run(cell, scratch_root=project_path(args.assets), search_seconds=3600.0)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
