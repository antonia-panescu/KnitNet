"""Batched sampling from the frozen structure-conditioned generator."""

import hashlib
import json
import random

import numpy as np
import torch

from src.utils.rna_utils import decode_sequence


def seed_sampling_rngs(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs (and CUDA, if available) from one seed."""
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


@torch.no_grad()
def generate_samples_batch(
    model,
    batch,
    target_idx: int,
    n_samples: int = 96,
    temperature: float = 0.8,
    top_k: int = 2,
    num_steps: int = 32,
    max_batch_size: int = 32,
    rollout_mode: str = "atomic_wc_wobble",
    commit_order: str = "confidence",
    final_step_policy: str = "argmax_no_pg",
) -> list[str]:
    """Repeat one target graph and decode samples in bounded batches."""
    if n_samples <= 0 or max_batch_size <= 0:
        raise ValueError("Sample count and batch size must be positive.")
    device = next(model.parameters()).device
    target_mask = batch["batch"] == target_idx
    node_features = batch["node_features"][target_mask]
    node_count = node_features.size(0)
    if node_count == 0:
        raise ValueError("Target index is absent from the graph batch.")
    edges = batch["edge_index"]
    edge_mask = target_mask[edges[0]] & target_mask[edges[1]]
    offset = target_mask.nonzero(as_tuple=True)[0][0].item()
    target_edges = edges[:, edge_mask] - offset
    attributes = batch.get("edge_attr")
    target_attributes = attributes[edge_mask] if attributes is not None else None
    mask = batch["seq_mask"][target_idx]
    length = int(mask.sum().item())
    sequences = []
    for start in range(0, n_samples, max_batch_size):
        count = min(max_batch_size, n_samples - start)
        repeated_edges = torch.cat([target_edges + i * node_count for i in range(count)], dim=1)
        repeated_attributes = (
            torch.cat([target_attributes] * count, dim=0) if target_attributes is not None else None
        )
        generated = model.net.generate(
            x=node_features.repeat(count, 1),
            edge_index=repeated_edges,
            seq_len=length,
            batch=torch.arange(count, device=device).repeat_interleave(node_count),
            edge_attr=repeated_attributes,
            mask=mask[:length].unsqueeze(0).repeat(count, 1),
            temperature=temperature,
            num_steps=num_steps,
            structures=[batch["structures"][target_idx]] * count,
            rollout_mode=rollout_mode,
            commit_order=commit_order,
            final_step_policy=final_step_policy,
            top_k=top_k,
        )
        sequences.extend(decode_sequence(generated[i, :length]) for i in range(count))
    return sequences


def derive_sampling_seed(
    base_seed: int,
    dataset_name: str,
    global_target_index: int,
    strategy_name: str,
) -> int:
    """Derive a stable per-target/per-strategy RNG seed.

    Python's built-in ``hash`` is process-randomized, so it cannot be used for
    persistent experiment provenance.  The returned 63-bit value is accepted
    by ``torch.manual_seed`` and is independent of target iteration order,
    sharding, checkpoint, and the total requested sample budget.

    Keeping the checkpoint out of the key deliberately pairs stochastic draws
    between pretrained and RL checkpoints.  With the same generation batch
    size, the first N samples of a larger run are therefore a valid nested
    prefix for controlled comparisons.
    """
    key = json.dumps(
        {
            "base_seed": int(base_seed),
            "dataset_name": str(dataset_name),
            "global_target_index": int(global_target_index),
            "strategy_name": str(strategy_name),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") & ((1 << 63) - 1)
