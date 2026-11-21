#!/usr/bin/env python3
"""Generate RIFT-VAE baseline sequences for a target panel using the original CVAE model."""

from __future__ import annotations

import argparse
import gzip
import importlib.util

import os
from pathlib import Path
import pickle
import random
import subprocess
import sys
import time
from typing import Any

import h5py
import numpy as np
import torch

from src.benchmarks.vienna.common import (
    atomic_json,
    load_targets,
    rift_official_preprocess_outputs,
    sha256,
    write_csv,
)


def arguments() -> argparse.Namespace:
    """Parse command-line arguments for RIFT-VAE sequence generation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--sample-budget", type=int, default=96)
    return parser.parse_args()


def load_module(name: str, path: Path):
    """Load a Python module from a file path and register it in ``sys.modules``."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import official RIFT-VAE module {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class ModelWrapper:
    """Supply the ``.module`` attribute used by the authors' DDP evaluation code."""

    def __init__(self, module: torch.nn.Module) -> None:
        self.module = module

    def eval(self) -> None:
        """Put the wrapped module in evaluation mode."""
        self.module.eval()


def prepare_hdf5(args: argparse.Namespace, targets: list[Any]) -> tuple[Path, Path, list[int]]:
    """Preprocess a target panel into the HDF5 inputs required by the RIFT-VAE dataset loader.

    Runs the sibling and tree preprocessing scripts for each target, packs the per-target
    outputs into two HDF5 files, and returns their paths along with the indices of targets
    that preprocessing accepted.
    """
    stage = args.work_dir / "your_path"
    dataset_dir = stage / "Dataset/large_scale/EteRNA100v2"
    npz_dir = stage / "Pre-processed/npz/EteRNA100v2_sib"
    tree_dir = stage / "Pre-processed/pkl/EteRNA100v2_generate"
    tmp_npz = stage / "Pre-processed/tmp_pkl"
    for directory in (dataset_dir, npz_dir, tree_dir, tmp_npz):
        directory.mkdir(parents=True, exist_ok=True)
    write_csv(
        dataset_dir / "eterna100_puzzles.csv",
        [{"Secondary Structure V2": target.structure} for target in targets],
    )

    previous = Path.cwd()
    os.chdir(args.work_dir)
    try:
        sib = load_module(
            "h131_rift_preprocess_sib",
            args.source_root / "Pre-processing_codes/large_scale/Pre-processing_EteRNA100_sib.py",
        )
        tree_builder = load_module(
            "h131_rift_preprocess_tree",
            args.source_root
            / "Pre-processing_codes/large_scale/Pre-processing_EteRNA100_generate.py",
        )
        npz_path = npz_dir / "dataset_all.h5"
        tree_path = tree_dir / "tree_all_generate.h5"
        admitted: list[int] = []
        with h5py.File(npz_path, "w") as npz_h5, h5py.File(tree_path, "w") as tree_h5:
            for index, target in enumerate(targets):
                row = {"index": str(index), "Secondary_Structure_V2": target.structure}
                npz_ok = bool(sib.process_one_item(row, 178))
                tree_ok = bool(tree_builder.process_one_item(row))
                candidate_npz, candidate_tree = rift_official_preprocess_outputs(stage, index)
                if (
                    not npz_ok
                    or not tree_ok
                    or not candidate_npz.is_file()
                    or not candidate_tree.is_file()
                ):
                    for candidate in (candidate_npz, candidate_tree):
                        if candidate.exists():
                            candidate.unlink()
                    continue
                group = npz_h5.create_group(str(index))
                with np.load(candidate_npz) as data:
                    for name in data.files:
                        group.create_dataset(name, data=data[name], compression="gzip")
                with gzip.open(candidate_tree, "rb") as handle:
                    tree = pickle.load(handle)
                tree_bytes = pickle.dumps(tree, protocol=pickle.HIGHEST_PROTOCOL)
                tree_h5.create_dataset(
                    str(index), data=np.frombuffer(tree_bytes, dtype="uint8"), compression="gzip"
                )
                candidate_npz.unlink()
                candidate_tree.unlink()
                admitted.append(index)
    finally:
        os.chdir(previous)
    return npz_path, tree_path, admitted


def main() -> int:
    """Run RIFT-VAE generation end-to-end and write generated sequences and run metadata."""
    args = arguments()
    if args.sample_budget != 96:
        raise RuntimeError("RIFT-VAE generation requires a budget of 96 samples")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Refusing a nonempty RIFT-VAE output directory")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    targets = load_targets(args.panel)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("RIFT-VAE generation requires a CUDA allocation")
    npz_path, tree_path, admitted = prepare_hdf5(args, targets)

    source_cvae = args.source_root / "CVAE"
    sys.path.insert(0, str(source_cvae))
    previous = Path.cwd()
    os.chdir(args.work_dir)
    try:
        official = load_module(
            "h131_rift_official_cvae", source_cvae / "EteRNA100_CVAE_siblings.py"
        )
        device = torch.device("cuda:0")
        model = official.Transformer(
            351,
            559,
            dim=512,
            latent_dim=128,
            n_layer=6,
            head_num=8,
            max_nodes=178,
            padding_index=0,
        ).to(device)
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(official.remove_module_prefix(checkpoint["model_state"]), strict=True)
        wrapped = ModelWrapper(model)
        dataset = official.HDF5TreeDataset(
            str(npz_path), tree_hdf5_path=str(tree_path), load_tree=True
        )
        numeric_to_token = {value: key for key, value in official.tokenize_dictionary_seq.items()}
        rows: list[dict[str, Any]] = []
        failures: dict[str, str] = {}
        for dataset_index, original_index in enumerate(admitted):
            target = targets[original_index]
            started = time.monotonic()
            data = official.custom_collate_fn([dataset[dataset_index]])
            enc_input = data["enc_input"].to(device)
            node_pos = data["node_pos"].to(device)
            parent_idx = data["parent_idx"].to(device)
            left_siblings = data["left_siblings"].to(device)
            dec_input = data["dec_input"].to(device)
            support_list = data["support_list"].to(device)
            enc = enc_input[0]
            zeros = (enc == 0).nonzero(as_tuple=False)
            steps = zeros[0].item() if zeros.numel() else len(enc)
            generated = official.create_seq_multi_z_multi_penotree(
                0,
                wrapped,
                enc_input,
                dec_input,
                node_pos,
                parent_idx,
                left_siblings,
                support_list,
                steps,
                beam_size=96,
                temperature=1.0,
                latent_dim=128,
                t_z=1.0,
            )
            valid: list[str] = []
            tree = data["tree"][0]
            for candidate, _score in generated:
                sequence_tokens = candidate[0]
                eos_positions = (sequence_tokens == 557).nonzero(as_tuple=True)[0]
                if eos_positions.numel() == 0:
                    continue
                token_ids = sequence_tokens[1 : eos_positions[0].item()].detach().cpu().tolist()
                decoded = [numeric_to_token[number] for number in token_ids]
                leaves = official.collect_leaf_nodes_bfs(tree)
                leaf_tokens = [character for leaf in leaves for character in str(leaf.data)]
                replacements = [character for token in decoded for character in token]
                if len(leaf_tokens) != len(replacements):
                    continue
                official.replace_leaves_bfs(tree, replacements)
                sequence = official.tree_to_string(tree)
                if len(sequence) == target.length and not set(sequence) - set("ACGU"):
                    valid.append(sequence)
            elapsed = time.monotonic() - started
            if len(valid) != 96:
                failures[target.target_id] = (
                    f"official direct CVAE emitted {len(valid)} valid sequences from 96 attempts"
                )
                continue
            for sample_index, sequence in enumerate(valid):
                rows.append(
                    {
                        "dataset": args.dataset,
                        "seed": args.seed,
                        "target_id": target.target_id,
                        "sample_idx": sample_index,
                        "generated_sequence": sequence,
                        "generation_elapsed_seconds": elapsed,
                    }
                )
        for index, target in enumerate(targets):
            if index not in admitted:
                failures[target.target_id] = (
                    "target rejected by the authors' fixed grammar/max_nodes=178 preprocessing"
                )
        if rows:
            write_csv(args.output_dir / "generated_sequences.csv", rows)
        atomic_json(
            args.output_dir / "generation_status.json",
            {
                "method": "rift_vae",
                "dataset": args.dataset,
                "seed": args.seed,
                "sample_budget": 96,
                "target_count": len(targets),
                "complete_target_count": len(targets) - len(failures),
                "failures": failures,
                "checkpoint": str(args.checkpoint.resolve()),
                "checkpoint_sha256": sha256(args.checkpoint),
                "source_revision": subprocess.run(
                    ["git", "-C", str(args.source_root), "rev-parse", "HEAD"],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout.strip(),
            },
        )
    finally:
        os.chdir(previous)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
