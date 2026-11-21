#!/usr/bin/env python3
"""Generate RNAinformer baseline candidate sequences for target structures.

Samples a fixed number of candidates per eligible target using the released
syn_pdb checkpoint, sharding targets across parallel ranks with restart-safe,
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
import torch.nn.functional as F
import yaml

INDEX_TO_NT = {1: "A", 2: "C", 3: "G", 4: "U"}
OPEN_TO_CLOSE = {"(": ")", "[": "]", "{": "}", "<": ">"}
OPEN_TO_CLOSE.update({character.lower(): character for character in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"})
CLOSE_TO_OPEN = {close: open_ for open_, close in OPEN_TO_CLOSE.items()}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for RNAinformer sequence generation."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--k-total", type=int, default=96)
    parser.add_argument("--sample-batch-size", type=int, default=8)
    parser.add_argument("--merge-only", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_text(path: Path, text: str) -> None:
    """Write text to a file atomically via a temporary file and rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    os.replace(temporary, path)


def pairs(structure: str) -> list[tuple[int, int]]:
    """Return the base-pair index tuples encoded in a dot-bracket structure."""
    stacks = {character: [] for character in OPEN_TO_CLOSE}
    result = []
    for index, character in enumerate(structure):
        if character == ".":
            continue
        if character in OPEN_TO_CLOSE:
            stacks[character].append(index)
        elif character in CLOSE_TO_OPEN:
            opener = CLOSE_TO_OPEN[character]
            if not stacks[opener]:
                raise ValueError(f"unmatched closing bracket {character!r} at {index}")
            result.append((stacks[opener].pop(), index))
        else:
            raise ValueError(f"unsupported character {character!r}")
    if any(stacks.values()):
        raise ValueError("unmatched opening bracket")
    return sorted(result)


def read_targets(path: Path) -> list[dict[str, object]]:
    """Load target structures from a CSV file, flagging targets over the model's length limit."""
    frame = pd.read_csv(path)
    targets = []
    for index, row in frame.iterrows():
        structure = str(row.structure)
        pairs(structure)
        targets.append(
            {
                "index": int(index),
                "target_id": str(row["name"]),
                "target_structure": structure,
                "native_sequence": str(row.sequence),
                "eligible": len(structure) <= 200,
                "unsupported_reason": (
                    None if len(structure) <= 200 else "released_checkpoint_max_len_200"
                ),
            }
        )
    return targets


def seed_all(seed: int) -> None:
    """Seed the Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def target_seed(base_seed: int, index: int) -> int:
    """Derive a deterministic per-target seed from a base seed and target index."""
    return int((base_seed + index * 1_000_003) % (2**31 - 1))


def install_sdpa_flash_compatibility() -> None:
    """Replace the unavailable FlashAttention-2 kernel with PyTorch SDPA.

    The released checkpoint's flash block has its own pre-norm parameters, so
    changing the configured architecture would be unfaithful. This keeps that
    block and all its parameters, replacing only the mathematically
    equivalent inference attention kernel. Batches generated here repeat one
    exact target and therefore contain no padding.
    """
    from RNAinformer.modules.axial_attention import AxialFlashAttention

    def forward(self, pair_act, pair_mask):
        del pair_mask
        if self.orientation == "per_column":
            pair_act = torch.swapaxes(pair_act, -2, -3)
        batch, rows, columns, _ = pair_act.shape
        query, key, value = self.Wqkv(pair_act).split(self.model_dim, dim=3)
        query = query.reshape(batch * rows, columns, self.num_head, self.head_dim).permute(
            0, 2, 1, 3
        )
        key = key.reshape(batch * rows, columns, self.num_head, self.head_dim).permute(0, 2, 1, 3)
        value = value.reshape(batch * rows, columns, self.num_head, self.head_dim).permute(
            0, 2, 1, 3
        )
        output = F.scaled_dot_product_attention(
            query, key, value, dropout_p=0.0, is_causal=False, scale=self.softmax_scale
        )
        output = output.permute(0, 2, 1, 3).reshape(batch, rows, columns, self.model_dim)
        output = self.out_proj(output)
        if self.orientation == "per_column":
            output = torch.swapaxes(output, -2, -3)
        return output

    AxialFlashAttention.forward = forward


def load_model(args: argparse.Namespace):
    """Load the RNAinformer checkpoint, apply the SDPA attention patch, and move it to the GPU."""
    repo = str(args.repo.resolve())
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from RNAinformer.model.RNADesignFormer import RNADesignFormer
    from RNAinformer.utils.configuration import Config

    install_sdpa_flash_compatibility()
    config_dict = yaml.load(args.config.read_text(), Loader=yaml.Loader)
    cfg = Config(config_dict=config_dict)
    if int(cfg.RNADesignFormer.max_len) != 200 or not bool(cfg.RNADesignFormer.flash):
        raise ValueError("unexpected released RNAinformer architecture")
    model = RNADesignFormer(cfg.RNADesignFormer)
    raw = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = {
        key.removeprefix("model."): value for key, value in raw.items() if key.startswith("model.")
    }
    model.load_state_dict(state, strict=True)
    device = torch.device("cuda")
    # Mirrors the released inference.py flash path.
    return model.to(device).eval().to(torch.float16), device


def source_matrix(
    structure: str, batch_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a batched base-pair matrix and length tensor for a target structure."""
    n = len(structure)
    matrix = torch.zeros((batch_size, n, n), dtype=torch.long, device=device)
    for left, right in pairs(structure):
        matrix[:, left, right] = 1
        matrix[:, right, left] = 1
    lengths = torch.full((batch_size,), n, dtype=torch.long, device=device)
    return matrix, lengths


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
            and not any(set(sequence) - set("ACGU") for sequence in frame.generated_sequence)
        )
    except Exception:
        return False


def decode_rows(tokens: torch.Tensor) -> list[str | None]:
    """Decode a batch of token rows into nucleotide sequences, or None where invalid."""
    rows = []
    for token_row in tokens.cpu().tolist():
        rows.append(
            "".join(INDEX_TO_NT[token] for token in token_row)
            if all(token in INDEX_TO_NT for token in token_row)
            else None
        )
    return rows


def generate(args: argparse.Namespace, targets: list[dict[str, object]]) -> None:
    """Generate candidate sequences for each eligible assigned target and write chunk files."""
    model, device = load_model(args)
    for target in targets:
        index = int(target["index"])
        if index % args.world_size != args.rank or not target["eligible"]:
            continue
        path = chunk_path(args.output_dir, index)
        if valid_chunk(path, target, args.k_total):
            continue
        seed = target_seed(args.seed, index)
        seed_all(seed)
        accepted: list[tuple[str, str, int]] = []
        attempts = 0
        # Released inference.py emits one greedy candidate before stochastic draws.
        src, length = source_matrix(str(target["target_structure"]), 1, device)
        with torch.inference_mode():
            greedy = model.generate(src, length, greedy=True)
        attempts += 1
        sequence = decode_rows(greedy)[0]
        if sequence is not None:
            accepted.append((sequence, "greedy", attempts - 1))
        while len(accepted) < args.k_total:
            batch_size = min(args.sample_batch_size, args.k_total - len(accepted) + 2)
            src, length = source_matrix(str(target["target_structure"]), batch_size, device)
            with torch.inference_mode():
                sampled = model.generate(src, length, greedy=False)
            for sequence in decode_rows(sampled):
                attempt = attempts
                attempts += 1
                if sequence is not None and len(accepted) < args.k_total:
                    accepted.append((sequence, "stochastic", attempt))
            if attempts > args.k_total * 20:
                raise RuntimeError(
                    f"excessive invalid native draws for target {target['target_id']}"
                )
        frame = pd.DataFrame(
            [
                {
                    "target_index": index,
                    "target_id": target["target_id"],
                    "sample_idx": sample_index,
                    "target_structure": target["target_structure"],
                    "native_sequence": target["native_sequence"],
                    "generated_sequence": sequence,
                    "sampler": sampler,
                    "attempt_idx": attempt,
                    "target_seed": seed,
                }
                for sample_index, (sequence, sampler, attempt) in enumerate(accepted)
            ]
        )
        atomic_text(path, frame.to_csv(index=False, lineterminator="\n"))
        if not valid_chunk(path, target, args.k_total):
            raise RuntimeError(f"failed chunk integrity check: {path}")
        print(f"rank {args.rank}: target {index} complete ({attempts} native draws)", flush=True)


def merge(args: argparse.Namespace, targets: list[dict[str, object]]) -> None:
    """Merge per-target chunk files into one output CSV and write status and manifest files."""
    eligible = [target for target in targets if target["eligible"]]
    frames = []
    for target in eligible:
        path = chunk_path(args.output_dir, int(target["index"]))
        if not valid_chunk(path, target, args.k_total):
            raise RuntimeError(f"missing or invalid chunk: {path}")
        frames.append(pd.read_csv(path))
    merged = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    output = args.output_dir / "generated_sequences.csv"
    atomic_text(output, merged.to_csv(index=False, lineterminator="\n"))
    status = pd.DataFrame(
        [
            {
                "target_index": target["index"],
                "target_id": target["target_id"],
                "eligible": target["eligible"],
                "unsupported_reason": target["unsupported_reason"],
            }
            for target in targets
        ]
    )
    atomic_text(
        args.output_dir / "target_status.csv", status.to_csv(index=False, lineterminator="\n")
    )
    manifest = {
        "schema_version": 1,
        "method": "rnainformer_syn_pdb_version_0",
        "source_commit": "f69eb95beaf05726b18e6a9be9ae171b70efecce",
        "seed": args.seed,
        "samples_per_eligible_target": args.k_total,
        "n_targets": len(targets),
        "n_eligible": len(eligible),
        "n_unsupported": len(targets) - len(eligible),
        "n_rows": len(merged),
        "checkpoint_sha256": sha256(args.checkpoint),
        "config_sha256": sha256(args.config),
        "targets_sha256": sha256(args.targets_csv),
        "flash_kernel_adapter": "released flash block and weights with PyTorch SDPA inference kernel",
        "generated_sequences_sha256": sha256(output),
    }
    atomic_text(
        args.output_dir / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )


def main() -> None:
    """Parse arguments and run generation or merging of RNAinformer candidate sequences."""
    args = parse_args()
    if args.k_total <= 0 or args.sample_batch_size <= 0:
        raise ValueError("sample budgets must be positive")
    if args.world_size <= 0 or not 0 <= args.rank < args.world_size:
        raise ValueError("invalid shard arguments")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    targets = read_targets(args.targets_csv)
    if args.merge_only:
        merge(args, targets)
    else:
        generate(args, targets)


if __name__ == "__main__":
    main()
