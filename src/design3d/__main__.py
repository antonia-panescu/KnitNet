"""Run KnitNet generation and search on RNA PDB targets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

from .common import atomic_json, read_jsonl, write_jsonl, write_csv
from .config import ROOT, load_config, configure_runtime, doctor


def prepared(output):
    """Load prepared target records, raising if any target failed preparation."""
    records = read_jsonl(output / "targets.jsonl")
    failures = [r["target_id"] for r in records if r["status"] != "prepared"]
    if failures:
        raise ValueError("Target preparation failed: " + ", ".join(failures))
    return records


def generate(config, output, resume):
    """Run KnitNet generation for every prepared target and write native candidates.

    Raises:
        RuntimeError: If generation failed for one or more targets.
    """
    from .generate import normalize_config, run

    settings = normalize_config(config, ROOT)
    count = run(settings, prepared(output), output / "generation", resume=resume)
    records = [
        row
        for t in prepared(output)
        for row in json.loads((output / "generation" / (t["target_id"] + ".json")).read_text())[
            "records"
        ]
    ]
    write_jsonl(output / "native_candidates.jsonl", records)
    if count:
        raise RuntimeError(f"Generation failed for {count} targets. Inspect generation records")


def search(config, output, resume):
    """Run the repair search for every prepared target and write its candidates."""
    from .search import search_target

    results = []
    for target in prepared(output):
        records = json.loads((output / "generation" / (target["target_id"] + ".json")).read_text())[
            "records"
        ]
        results.extend(
            search_target(target, records, config, output / "search" / target["target_id"], resume)
        )
    write_jsonl(output / "search_candidates.jsonl", results)


def fold(config, output, arm, resume):
    """Fold one arm's candidates with RhoFold+ and write the results.

    Raises:
        FileExistsError: If the destination already exists and ``resume`` is false.
    """
    from .evaluate import fold_candidates

    records = read_jsonl(output / f"{arm}_candidates.jsonl")
    destination = output / f"{arm}_folds.jsonl"
    if destination.exists() and not resume:
        raise FileExistsError("Folds already exist. Use --resume")
    result = fold_candidates(records, config["rhofold"], output / "folds", resume)
    write_jsonl(destination, result)


def evaluate(config, output, arm):
    """Score one arm's folded candidates and print the aggregated summary.

    Raises:
        RuntimeError: If any candidate slot is missing a score.
    """
    from .evaluate import score_candidates

    result = score_candidates(
        prepared(output),
        read_jsonl(output / f"{arm}_folds.jsonl"),
        output / "scores" / arm,
        config["scoring"]["usalign"],
        config["n_samples"],
    )
    if any(r["status"] != "complete" for r in result):
        raise RuntimeError("Scoring has missing candidate slots")
    print(json.dumps(result, indent=2))


def worker(config, stage, output, arm, resume):
    """Run one workflow stage as a subprocess, using the configured RhoFold+ Python."""
    command = [
        *config["rhofold"]["python"],
        "-m",
        "src.design3d",
        stage,
        "--config",
        str(output / "resolved_config.json"),
        "--output",
        str(output),
        "--arm",
        arm,
    ]
    if resume:
        command.append("--resume")
    subprocess.run(command, cwd=ROOT, check=True)


def main(argv=None):
    """Parse command-line arguments and run the requested design3d workflow stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("doctor", "prepare", "generate", "search", "fold", "evaluate", "run")
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--targets", type=Path, help="CSV with target_id,pdb_path,chain_id and optional model"
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/design3d"))
    parser.add_argument("--arm", choices=("native", "search"), default="native")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-samples", type=int, help="test-only candidate count from 1 to 8")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.smoke_samples is not None:
        from .generate import enable_smoke_test

        try:
            enable_smoke_test(config, args.smoke_samples)
        except ValueError as exc:
            parser.error(str(exc))
    configure_runtime(config)
    output = args.output.resolve()
    if args.stage == "doctor":
        print(json.dumps(doctor(config, config["search"]["enabled"]), indent=2))
        return 0
    output.mkdir(parents=True, exist_ok=True)
    resolved = output / "resolved_config.json"
    if resolved.exists():
        if json.loads(resolved.read_text()) != config:
            raise ValueError("Output configuration differs. Choose a new output directory")
    else:
        atomic_json(resolved, config)
    if args.stage in ("prepare", "run"):
        if args.targets is None:
            parser.error("--targets is required for prepare/run")
        from .prepare import prepare_targets

        doctor(config, config["search"]["enabled"])
        prepare_targets(
            {**config, "manifest": str(args.targets.resolve()), "output_dir": str(output)},
            resume=args.resume,
        )
        prepared(output)
    if args.stage in ("generate", "run"):
        generate(config, output, args.resume)
    if args.stage in ("search", "run") and config["search"]["enabled"]:
        search(config, output, args.resume)
    if args.stage == "run":
        all_rows = []
        arms = ("native", "search") if config["search"]["enabled"] else ("native",)
        for arm in arms:
            worker(config, "fold", output, arm, args.resume)
            # Score in the controller's environment, without loading any neural model.
            evaluate(config, output, arm)
            all_rows.extend(
                json.loads((output / "scores" / arm / "summary.json").read_text())["methods"]
            )
        write_csv(output / "results.csv", all_rows, list(all_rows[0]))
    elif args.stage == "fold":
        fold(config, output, args.arm, args.resume)
    elif args.stage == "evaluate":
        evaluate(config, output, args.arm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
