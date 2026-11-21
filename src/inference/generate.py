"""Generate RNA sequences for target secondary structures with the released generator.

The command loads the checkpoint registered in ``configs/checkpoint.json`` and samples
with the generation settings of ``configs/evaluation.json``. Use ``--benchmark`` to
select the paper's target/strategy RNG stream for OpenKnot57 or PseudoBase++339.
Without it, standalone generation uses target-name/batch-position seeds.

Example:
    python -m src.inference.generate --structure "((((....))))" --output outputs/generated.csv
"""

import argparse
import csv
import json
import os
import sys

from src.evaluation.cli import project_path, read_panel


def read_targets(args: argparse.Namespace) -> list[dict[str, str]]:
    """Return the requested targets as rows with ``name`` and ``structure``."""
    if args.structure:
        return [{"name": args.name, "structure": args.structure}]
    with project_path(args.targets).open(newline="") as handle:
        rows = [
            {"name": row["name"], "structure": row["structure"]} for row in csv.DictReader(handle)
        ]
    if not rows:
        raise ValueError("The targets CSV contains no rows.")
    return rows


def main() -> None:
    """Generate sequences for each target and write them to a CSV file."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--structure", help="Target dot-bracket structure.")
    source.add_argument("--targets", help="CSV file with name and structure columns.")
    parser.add_argument(
        "--benchmark", choices=["openknot57", "pseudobase339"],
        help="Use the paper's RNG stream and original full-panel target indices.",
    )
    parser.add_argument("--name", default="target", help="Target name used with --structure.")
    parser.add_argument("--samples", type=int, default=96, help="Sequences per target.")
    parser.add_argument("--output", required=True, help="Output CSV path.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--config", default="configs/evaluation.json")
    args = parser.parse_args()
    if args.samples < 1:
        raise ValueError("--samples must be at least 1.")
    output = project_path(args.output)
    if output.exists():
        raise FileExistsError(output)
    # Match the evaluation command's CUDA determinism setting before loading the model.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    from src.evaluation.runner import generator, graph_item, root_sampling_seed, sample_block
    from src.utils.reproducibility import set_deterministic_mode

    cfg = json.loads(project_path(args.config).read_text())
    cfg["experiment_id"] = args.benchmark or "custom"
    targets = read_targets(args)
    registered = {}
    if args.benchmark:
        _, panel = read_panel(args.benchmark)
        registered = {row["name"]: (i, row["structure"]) for i, row in enumerate(panel)}
        for row in targets:
            if row["name"] not in registered or registered[row["name"]][1] != row["structure"]:
                raise ValueError(f"Target does not match the registered panel: {row['name']}")
    set_deterministic_mode(seed=cfg["seed"], warn_only=False)
    checkpoint = json.loads(project_path(cfg["checkpoint_manifest"]).read_text())
    model, spec = generator(str(project_path(cfg["checkpoint"])), checkpoint["sha256"], args.device)
    block = cfg["generation"]["batch_size"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["name", "sample_index", "sequence", "structure"])
        for row in targets:
            item = graph_item(row, spec)
            sequences = []
            if args.benchmark:
                cfg["global_target_index"] = registered[row["name"]][0]
                seed = root_sampling_seed(cfg)
                if seed is None:
                    raise ValueError("The configuration lacks the requested paper sampling protocol")
                sequences, _ = sample_block(
                    model, item, cfg, row["name"], 0,
                    n_samples=((args.samples + block - 1) // block) * block,
                    sampling_seed=seed,
                )
            else:
                for cursor in range(0, args.samples, block):
                    generated, _ = sample_block(model, item, cfg, row["name"], cursor)
                    sequences.extend(generated)
            for index, sequence in enumerate(sequences[: args.samples]):
                writer.writerow([row["name"], index, sequence, row["structure"]])
            print(f"{row['name']}: {args.samples} sequences", file=sys.stderr)


if __name__ == "__main__":
    main()
