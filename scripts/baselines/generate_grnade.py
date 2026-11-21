#!/usr/bin/env python3
"""Generate gRNAde-2D baseline candidate sequences for target structures.

Samples a fixed number of candidates per target using the released gRNAde
checkpoint, sharding targets across parallel ranks with restart-safe,
per-target chunk files that are later merged into one output CSV.
"""

from __future__ import annotations

import argparse

import hashlib
import json
import os
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

NT = "AGCU"  # released gRNAde ``NUM_TO_LETTER`` order
OPEN_TO_CLOSE = {"(": ")", "[": "]", "{": "}", "<": ">"}
OPEN_TO_CLOSE.update({character.lower(): character for character in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"})
CLOSE_TO_OPEN = {close: open_ for open_, close in OPEN_TO_CLOSE.items()}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for gRNAde-2D sequence generation."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--k-total", type=int, default=96)
    parser.add_argument("--merge-only", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_atomic(path: Path, payload: str) -> None:
    """Write text to a file atomically via a temporary file and rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    os.replace(temporary, path)


def pair_list(structure: str) -> list[tuple[int, int]]:
    """Return the base-pair index tuples encoded in a dot-bracket structure."""
    stacks = {character: [] for character in OPEN_TO_CLOSE}
    pairs = []
    for index, character in enumerate(structure):
        if character == ".":
            continue
        if character in OPEN_TO_CLOSE:
            stacks[character].append(index)
        elif character in CLOSE_TO_OPEN:
            opener = CLOSE_TO_OPEN[character]
            if not stacks[opener]:
                raise ValueError(f"unmatched closing bracket {character!r} at {index}")
            pairs.append((stacks[opener].pop(), index))
        else:
            raise ValueError(f"unsupported dot-bracket character {character!r}")
    unmatched = {character: values for character, values in stacks.items() if values}
    if unmatched:
        raise ValueError(f"unmatched opening brackets: {unmatched}")
    return sorted(pairs)


def adjacency(structure: str, keep_pseudoknots: bool = True) -> np.ndarray:
    """Build a symmetric base-pair adjacency matrix for a dot-bracket structure."""
    del keep_pseudoknots
    matrix = np.zeros((len(structure), len(structure)), dtype=np.int8)
    for left, right in pair_list(structure):
        matrix[left, right] = matrix[right, left] = 1
    return matrix


def read_targets(path: Path) -> list[dict[str, object]]:
    """Load and validate target structures and native sequences from a CSV file."""
    frame = pd.read_csv(path)
    required = {"name", "sequence", "structure"}
    if not required.issubset(frame.columns):
        raise ValueError(f"targets CSV must contain {sorted(required)}")
    targets = []
    for index, row in frame.iterrows():
        structure = str(row.structure)
        sequence = str(row.sequence).upper().replace("T", "U")
        if len(sequence) != len(structure) or set(sequence) - set("ACGU"):
            raise ValueError(f"invalid reference sequence at row {index}")
        pair_list(structure)
        targets.append(
            {
                "index": int(index),
                "target_id": str(row["name"]),
                "native_sequence": sequence,
                "target_structure": structure,
            }
        )
    return targets


def target_seed(base_seed: int, target_index: int) -> int:
    """Derive a deterministic per-target seed from a base seed and target index."""
    return int((base_seed + target_index * 1_000_003) % (2**31 - 1))


def seed_all(seed: int) -> None:
    """Seed the Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def chunk_path(output_dir: Path, index: int) -> Path:
    """Return the per-target chunk CSV path for a given target index."""
    return output_dir / "chunks" / f"target_{index:05d}.csv"


def valid_chunk(path: Path, target: dict[str, object], k_total: int) -> bool:
    """Check whether a chunk CSV holds a complete, valid set of sequences for a target."""
    if not path.is_file():
        return False
    try:
        frame = pd.read_csv(path)
        return (
            len(frame) == k_total
            and frame.sample_idx.tolist() == list(range(k_total))
            and set(frame.target_id.astype(str)) == {target["target_id"]}
            and all(frame.generated_sequence.str.len() == len(target["target_structure"]))
            and not any(set(sequence) - set(NT) for sequence in frame.generated_sequence)
        )
    except Exception:
        return False


def load_model_and_featurizer(args: argparse.Namespace):
    """Load the gRNAde-2D checkpoint onto the GPU and return the featurizer class."""
    repo = str(args.repo.resolve())
    if repo not in sys.path:
        sys.path.insert(0, repo)
    import src.data.featurizer as featurizer_module
    from src.data.featurizer import RNAGraphFeaturizer
    from src.models import gRNAde

    # Representation-only compatibility adapter: the released model consumes
    # a pair adjacency matrix, while its parser stops at four bracket layers.
    # This preserves every target pair from canonical extended notation.
    featurizer_module.dotbracket_to_adjacency = adjacency
    model = gRNAde(
        node_in_dim=(15, 4),
        node_h_dim=(128, 16),
        edge_in_dim=(132, 3),
        edge_h_dim=(64, 4),
        num_layers=4,
        drop_rate=0.5,
        out_dim=4,
    )
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    device = torch.device("cuda")
    return model.to(device).eval(), RNAGraphFeaturizer, device


def generate(args: argparse.Namespace, targets: list[dict[str, object]]) -> None:
    """Generate candidate sequences for each assigned target and write chunk files."""
    fill_value = 1e-5  # released ``src.constants.FILL_VALUE``
    model, featurizer_class, device = load_model_and_featurizer(args)
    for target in targets:
        index = int(target["index"])
        if index % args.world_size != args.rank:
            continue
        path = chunk_path(args.output_dir, index)
        if valid_chunk(path, target, args.k_total):
            continue
        structure = str(target["target_structure"])
        n = len(structure)
        featurizer = featurizer_class(
            split="test_2d",
            radius=0.0,
            top_k=min(32, max(1, n - 1)),
            num_rbf=32,
            num_posenc=32,
            max_num_conformers=1,
            noise_scale=0.1,
            drop_prob_3d=0.75,
        )
        raw = {
            "sequence": str(target["native_sequence"]),
            "coords_list": [torch.ones(n, 3, 3) * fill_value],
            "sec_struct_list": [structure],
        }
        features = featurizer(raw).to(device)
        outer_seed = target_seed(args.seed, index)
        seed_all(outer_seed)
        temperature = float(np.random.uniform(0.1, 1.0))
        sampling_seed = int(random.randint(0, 9999))
        seed_all(sampling_seed)
        with torch.inference_mode():
            samples = model.sample(features, args.k_total, temperature=temperature)
        sequences = ["".join(NT[int(token)] for token in row) for row in samples.cpu().tolist()]
        rows = [
            {
                "target_index": index,
                "target_id": target["target_id"],
                "sample_idx": sample_index,
                "target_structure": structure,
                "native_sequence": target["native_sequence"],
                "generated_sequence": sequence,
                "temperature": temperature,
                "outer_seed": outer_seed,
                "sampling_seed": sampling_seed,
            }
            for sample_index, sequence in enumerate(sequences)
        ]
        write_atomic(path, pd.DataFrame(rows).to_csv(index=False, lineterminator="\n"))
        if not valid_chunk(path, target, args.k_total):
            raise RuntimeError(f"failed chunk integrity check: {path}")
        print(f"rank {args.rank}: target {index} complete", flush=True)


def merge(args: argparse.Namespace, targets: list[dict[str, object]]) -> None:
    """Merge per-target chunk files into one output CSV and write a manifest."""
    frames = []
    for target in targets:
        path = chunk_path(args.output_dir, int(target["index"]))
        if not valid_chunk(path, target, args.k_total):
            raise RuntimeError(f"missing or invalid chunk: {path}")
        frames.append(pd.read_csv(path))
    merged = pd.concat(frames, ignore_index=True)
    output = args.output_dir / "generated_sequences.csv"
    write_atomic(output, merged.to_csv(index=False, lineterminator="\n"))
    manifest = {
        "schema_version": 1,
        "method": "grnade_2d",
        "seed": args.seed,
        "n_targets": len(targets),
        "samples_per_target": args.k_total,
        "n_rows": len(merged),
        "targets_csv": str(args.targets_csv.resolve()),
        "targets_sha256": sha256(args.targets_csv),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256(args.checkpoint),
        "source_commit": "2453b18778a1981ac25f314790e5395f1e9ab218",
        "temperature_policy": "one Uniform(0.1,1.0) draw per target, matching design.py",
        "extended_dotbracket_adapter": "canonical pair set to released adjacency representation",
        "generated_sequences_sha256": sha256(output),
    }
    write_atomic(
        args.output_dir / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )


def main() -> None:
    """Parse arguments and run generation or merging of gRNAde-2D candidate sequences."""
    args = parse_args()
    if args.k_total <= 0 or args.world_size <= 0 or not 0 <= args.rank < args.world_size:
        raise ValueError("invalid sample or shard arguments")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    targets = read_targets(args.targets_csv)
    if args.merge_only:
        merge(args, targets)
    else:
        generate(args, targets)


if __name__ == "__main__":
    main()
