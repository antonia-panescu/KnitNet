"""RNA graph feature caching utilities.

This module provides functions to precompute and cache expensive graph features
(edge indices, Laplacian PE, basepair info) to disk, eliminating CPU overhead
during training.

Cached features per sample:
    - edge_index: [2, E] adjacency matrix
    - pairs: List[(i, j, layer)] basepair info
    - lap_pe: [L, k] Laplacian positional encoding
    - paired_indicator: [L] boolean tensor
    - length: int

Usage:
    # Build cache for one structure
    cache_item = build_sample_cache(structure, lap_pe_k=8)

    # Build cache for entire dataset
    cache_data = [build_sample_cache(s, lap_pe_k=8) for s, _ in data_list]

    # Save to disk
    save_cache(cache_data, "data/bpRNA-1m-90_1024cap/cache/train.pt")

    # Load from disk
    cache = load_cache("data/bpRNA-1m-90_1024cap/cache/train.pt")
"""

import os
from typing import Dict, List, Optional, Tuple

import torch
from tqdm import tqdm

from src.utils.rna_utils import compute_laplacian_pe, compute_rwse, structure_to_adjacency_v2


def build_sample_cache(
    structure: str,
    lap_pe_k: int = 8,
    rwse_k: int = 0,
) -> Dict:
    """Precompute expensive features for one RNA structure.

    Args:
        structure: Dot-bracket structure string.
        lap_pe_k: Number of Laplacian eigenvectors to compute.
        rwse_k: Number of random-walk return-probability features to compute.

    Returns:
        Dictionary with cached features:
            - edge_index: [2, E] long tensor
            - pairs: List[(i, j, layer)]
            - lap_pe: [L, k] float tensor (or None if lap_pe_k=0)
            - rwse: [L, rwse_k] float tensor (or None if rwse_k=0)
            - length: int
    """
    length = len(structure)

    # 1. Parse structure → adjacency
    edge_index, pairs = structure_to_adjacency_v2(structure)

    # 2. Compute Laplacian PE (expensive!)
    if lap_pe_k > 0:
        lap_pe = compute_laplacian_pe(edge_index, length, k=lap_pe_k)
    else:
        lap_pe = None

    # The union feature set uses RWSE in addition to LapPE. Computing
    # the dense transition powers in every DataLoader visit starves the GPU;
    # cache them alongside the graph just as we already do for LapPE.
    rwse = compute_rwse(edge_index, length, k=rwse_k) if rwse_k > 0 else None

    return {
        "edge_index": edge_index,
        "pairs": pairs,
        "lap_pe": lap_pe,
        "rwse": rwse,
        "length": length,
    }


def save_cache(
    cache_data: List[Dict],
    path: str,
) -> None:
    """Save cache data to disk as a PyTorch .pt file.

    Args:
        cache_data: List of cache dictionaries (one per sample).
        path: Output file path (e.g., "data/cache/train.pt").
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(path), exist_ok=True)

    # Save using torch.save
    torch.save(cache_data, path)

    print(f"Saved cache to {path}")
    print(f"  Samples: {len(cache_data)}")

    # Estimate file size
    if os.path.exists(path):
        size_mb = os.path.getsize(path) / (1024 * 1024)
        print(f"  Size: {size_mb:.2f} MB")


def load_cache(path: str) -> Optional[List[Dict]]:
    """Load cache data from disk.

    Args:
        path: Cache file path (e.g., "data/cache/train.pt").

    Returns:
        List of cache dictionaries, or None if file doesn't exist.
    """
    if not os.path.exists(path):
        return None

    try:
        # These are locally generated feature dictionaries (including NumPy
        # arrays), not model weights. Be explicit so future PyTorch releases do
        # not switch this loader to weights-only mode and silently disable the
        # configured cache.
        cache_data = torch.load(path, map_location="cpu", weights_only=False)
        print(f"Loaded cache from {path}")
        print(f"  Samples: {len(cache_data)}")
        return cache_data
    except Exception as e:
        print(f"Warning: Failed to load cache from {path}: {e}")
        return None


def cache_path_for_split(
    data_dir: str,
    data_subdir: str,
    split: str,
) -> str:
    """Generate cache file path for a data split.

    Args:
        data_dir: Root data directory (e.g., "data/").
        data_subdir: Subdirectory (e.g., "bpRNA-1m-90_1024cap").
        split: Split name ("train", "val", or "test").

    Returns:
        Full path to cache file (e.g., "data/bpRNA-1m-90_1024cap/cache/train.pt").
    """
    return os.path.join(data_dir, data_subdir, "cache", f"{split}.pt")


def build_and_save_cache(
    data_list: List[Tuple[str, str]],
    output_path: str,
    lap_pe_k: int = 8,
    rwse_k: int = 0,
    show_progress: bool = True,
) -> None:
    """Build cache for a dataset and save to disk.

    Args:
        data_list: List of (structure, sequence) tuples.
        output_path: Output file path.
        lap_pe_k: Number of Laplacian eigenvectors.
        rwse_k: Number of random-walk return-probability features to compute.
        show_progress: Whether to show progress bar.
    """
    print(f"Building cache for {len(data_list)} samples...")

    cache_data = []
    iterator = tqdm(data_list, desc="Processing") if show_progress else data_list

    for structure, _ in iterator:
        cache_item = build_sample_cache(structure, lap_pe_k=lap_pe_k, rwse_k=rwse_k)
        cache_data.append(cache_item)

    save_cache(cache_data, output_path)
