"""Commands for dataset validation, target evaluation, and full-panel summaries."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def project_path(value):
    """Resolve ``value`` to an absolute path, relative to the project root if not already absolute."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def read_panel(name):
    """Load one registered evaluation panel and verify its checksum and target rows."""
    from src.search.structures import canonical_pair_set

    manifest = json.loads((ROOT / "data/evaluation/manifest.json").read_text())
    panel = manifest[name]
    path = project_path(panel["path"])
    if not path.is_file():
        raise FileNotFoundError(f"{name}: exact registered panel is not bundled yet ({path.name}).")
    if hashlib.sha256(path.read_bytes()).hexdigest() != panel["sha256"]:
        raise ValueError(f"{name}: dataset checksum changed.")
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != panel["target_count"] or len({r["name"] for r in rows}) != len(rows):
        raise ValueError(f"{name}: target count or unique identifiers differ from the manifest.")
    for row in rows:
        if len(row["sequence"]) != len(row["structure"]):
            raise ValueError(f"{name}/{row['name']}: sequence and structure lengths differ.")
        canonical_pair_set(row["structure"])
    return panel, rows


def evaluate(args):
    """Run the roots or cell stage for one evaluation target and print the result as JSON."""
    panel, rows = read_panel(args.benchmark)
    if not 0 <= args.target_index < len(rows):
        raise ValueError("Target index is outside the registered panel.")
    if args.benchmark == "ablation500":
        raise RuntimeError(
            "Use python -m src.evaluation.ablation for the registered 500-target ablation "
            "protocol. See docs/REPRODUCING.md."
        )
    cfg = json.loads(project_path(args.config).read_text())
    checkpoint = json.loads(project_path(cfg.pop("checkpoint_manifest")).read_text())
    cfg["checkpoint"] = str(project_path(args.checkpoint or cfg["checkpoint"]))
    cfg["checkpoint_sha256"] = checkpoint["sha256"]
    cfg["oracle"] = {"engine": panel["oracle"]}
    cfg["experiment_id"] = args.benchmark
    cfg["global_target_index"] = args.target_index
    cfg["horizons_seconds"] = [panel["budget_seconds"]]
    cfg["seed"] = args.seed if args.seed is not None else cfg["seed"]
    if cfg["seed"] not in (42, 731, 2718) or cfg["generation"]["root_count"] != 96:
        raise ValueError("Use a paper seed (42, 731, 2718) and 96 initial candidates.")
    cfg["search"]["seed"] = cfg["seed"]
    cfg["search"]["registered_seed_protocol"] = "h130_three_seed_v1"
    if panel["oracle"] == "ribonanza":
        asset_dir = project_path(args.oracle_dir)
        os.environ["STRUCT2SEQ_DIR"] = str(asset_dir)
        os.environ["RIBONANZA_SS_WEIGHTS"] = str(asset_dir / "RibonanzaNet-SS.pt")
        os.environ["RIBONANZA_CONFIG"] = str(asset_dir / "test10_configs/pairwise.yaml")
        for name in ("RIBONANZA_SS_WEIGHTS", "RIBONANZA_CONFIG"):
            if not Path(os.environ[name]).is_file():
                raise FileNotFoundError(
                    f"Missing verifier asset: {os.environ[name]}. See docs/ASSETS.md."
                )
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    # Configure assets before importing modules that discover the verifier.
    from src.evaluation.runner import make_roots, run_cell

    variant = next((v for v in cfg["variants"] if v["id"] == args.variant), None)
    if variant is None:
        raise ValueError(f"Unknown variant: {args.variant}")
    base = project_path(args.output) / args.benchmark / ("smoke" if args.smoke else "production")
    row = rows[args.target_index]
    source = variant.get("root_source", "learned")
    root_dir = base / "roots" / source / f"{args.target_index:04d}"
    if args.stage == "roots":
        result = make_roots(cfg, row, root_dir, source, args.device)
    else:
        result = run_cell(
            cfg,
            row,
            variant,
            root_dir,
            base / "cells" / variant["id"] / f"{args.target_index:04d}",
            args.device,
            qualification=args.smoke,
            qualification_seconds=30 if args.smoke else None,
        )
    print(json.dumps(result, indent=2))


def summarize(args):
    """Aggregate a variant's cell results across the panel and print the summary as JSON."""
    from src.search.evaluation_state import aggregate_cells, read_events

    panel, rows = read_panel(args.benchmark)
    base = project_path(args.output) / args.benchmark / "production/cells" / args.variant
    cells = {}
    for i, row in enumerate(rows):
        directory = base / f"{i:04d}"
        summary = directory / "summary.json"
        events = read_events(directory / "verified.jsonl")
        if not events:
            if summary.exists():
                raise ValueError(f"Summary without verified events for {row['name']}.")
            continue
        result = json.loads(summary.read_text()) if summary.exists() else {"status": "unfinished"}
        if summary.exists() and (
            result["target_id"] != row["name"]
            or result["variant"] != args.variant
            or result["qualification"]
            or result["seed"] != args.seed
        ):
            raise ValueError(f"Result registration mismatch for {row['name']}.")
        cells[row["name"]] = {**result, "events": events}
    print(
        json.dumps(
            aggregate_cells(cells, [r["name"] for r in rows], [panel["budget_seconds"]]), indent=2
        )
    )


def main():
    """Parse CLI arguments and dispatch to the verify-data, evaluate, or summarize command."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    manifest = json.loads((ROOT / "data/evaluation/manifest.json").read_text())
    verify = commands.add_parser("verify-data", help="Validate exact panel bytes and membership.")
    verify.add_argument("--benchmark", choices=list(manifest), required=True)
    for name in ("evaluate", "summarize"):
        command = commands.add_parser(name)
        command.add_argument("--benchmark", choices=list(manifest), required=True)
        command.add_argument("--variant", default="full")
        command.add_argument("--output", default="outputs/evaluation")
        command.add_argument("--seed", type=int, choices=(42, 731, 2718),
                             default=None if name == "evaluate" else 42,
                             help="Paper evaluation seed; use a separate --output per seed.")
        if name == "evaluate":
            command.add_argument("--config", default="configs/evaluation.json")
            command.add_argument("--checkpoint")
            command.add_argument("--oracle-dir", default="external/Struct2SeQ")
            command.add_argument("--stage", choices=["roots", "cell"], required=True)
            command.add_argument("--target-index", type=int, required=True)
            command.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
            command.add_argument(
                "--smoke", action="store_true", help="Use a separate 30-second validation output."
            )
    args = parser.parse_args()
    if args.command == "verify-data":
        panel, rows = read_panel(args.benchmark)
        print(
            json.dumps(
                {"benchmark": args.benchmark, "target_count": len(rows), "sha256": panel["sha256"]}
            )
        )
    elif args.command == "evaluate":
        evaluate(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
