"""Read side of the precomputed structure-derived graph cache.

``scripts/data_preparation/precompute_graph_cache.py`` writes flat memory-mapped
blocks holding everything the featurizer derives from the dot-bracket string. This
module maps them and reassembles one item with vectorised NumPy instead of the
Python loops in ``rna_utils``: 0.05 ms per item against 39 ms on the fly, which is
the difference between needing ~300 CPU cores to feed four H200s and needing a
handful.

Only the nucleotide one-hot is left to build at read time, because it is the one
block that depends on the sequence and the diffusion mask rather than the
structure.
"""

from __future__ import annotations

import json
import os
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.utils.rna_utils import (
    ENERGETIC_SIZE_FEATURE_DIM,
    GEOMETRIC_SCALAR_FEATURE_DIM,
    TOPO_EDGE_FEATURE_DIM,
)

__all__ = ["load_graph_cache", "expand_edge_attr", "expand_node_static"]


def load_graph_cache(cache_dir: str, split: str, rows: int) -> Optional[Dict]:
    """Map one split's blocks, or return None if the split was not built.

    A missing split is a warning rather than an error so a partially built cache
    still trains -- the dataset falls back to computing that split on the fly.
    """
    split_dir = os.path.join(cache_dir, split)
    meta_path = os.path.join(split_dir, "meta.json")
    if not os.path.exists(meta_path):
        warnings.warn(
            f"graph cache has no '{split}' split at {split_dir}; "
            "falling back to on-the-fly featurisation for this split.",
            stacklevel=2,
        )
        return None

    with open(meta_path) as handle:
        meta = json.load(handle)

    if meta["rows"] < rows:
        raise ValueError(
            f"graph cache '{split}' covers {meta['rows']:,} rows but the split holds "
            f"{rows:,}; rebuild it against the same CSV rather than training on a "
            "cache whose row order no longer matches the data."
        )
    for key, expected in (
        ("geom_dim", GEOMETRIC_SCALAR_FEATURE_DIM),
        ("energ_dim", ENERGETIC_SIZE_FEATURE_DIM),
        ("topo_dim", TOPO_EDGE_FEATURE_DIM),
    ):
        if meta.get(key) != expected:
            raise ValueError(
                f"graph cache '{split}' was built with {key}={meta.get(key)} but this "
                f"code expects {expected}; the feature definition changed, so rebuild."
            )

    nodes, edges = meta["total_nodes"], meta["total_edges"]

    def _map(name: str, dtype, shape):
        return np.memmap(os.path.join(split_dir, name), dtype=dtype, mode="r", shape=shape)

    return {
        "meta": meta,
        "node_offsets": np.load(os.path.join(split_dir, "node_offsets.npy")),
        "edge_offsets": np.load(os.path.join(split_dir, "edge_offsets.npy")),
        "lap_pe": _map("lap_pe.f16", np.float16, (nodes, meta["lap_pe_k"])),
        "rwse": _map("rwse.f16", np.float16, (nodes, meta["rwse_k"])),
        "geom": _map("geom.f16", np.float16, (nodes, GEOMETRIC_SCALAR_FEATURE_DIM)),
        "energ": _map("energ.f16", np.float16, (nodes, ENERGETIC_SIZE_FEATURE_DIM)),
        "paired": _map("paired.u8", np.uint8, (nodes,)),
        "edge_index": _map("edge_index.i16", np.int16, (edges, 2)),
        "bp_layer": _map("bp_layer.u8", np.uint8, (edges,)),
        "topo": _map("topo.f16", np.float16, (edges, TOPO_EDGE_FEATURE_DIM)),
    }


def expand_node_static(
    cache: Dict,
    a: int,
    b: int,
    *,
    lap_pe_k: int,
    concat_lap_pe: bool,
    rwse_k: int,
    add_rwse: bool,
    add_geometric_scalars: bool,
    add_energetic_sizes: bool,
    include_scalar_pos: bool,
) -> np.ndarray:
    """Node features [L, D] with the nucleotide one-hot left as zeros.

    Column order mirrors ``create_node_features_v2`` exactly: nucleotide one-hot,
    paired indicator, positional scalar, LapPE, RWSE, geometric scalars,
    energetic sizes.
    """
    length = b - a
    blocks: List[np.ndarray] = []
    core = np.zeros((length, 7 if include_scalar_pos else 6), dtype=np.float32)
    core[:, 5] = cache["paired"][a:b]
    if include_scalar_pos and length > 1:
        core[:, 6] = np.arange(length, dtype=np.float32) / (length - 1)
    blocks.append(core)
    if concat_lap_pe and lap_pe_k > 0:
        blocks.append(np.asarray(cache["lap_pe"][a:b, :lap_pe_k], dtype=np.float32))
    if add_rwse and rwse_k > 0:
        blocks.append(np.asarray(cache["rwse"][a:b, :rwse_k], dtype=np.float32))
    if add_geometric_scalars:
        blocks.append(np.asarray(cache["geom"][a:b], dtype=np.float32))
    if add_energetic_sizes:
        blocks.append(np.asarray(cache["energ"][a:b], dtype=np.float32))
    return np.concatenate(blocks, axis=1) if len(blocks) > 1 else blocks[0]


def expand_edge_attr(
    edge_index: np.ndarray,
    bp_layer: np.ndarray,
    topo: Optional[np.ndarray],
    distance_boundaries: List[int],
) -> np.ndarray:
    """Rebuild the [E, 13 (+5)] edge features from the compact cached blocks.

    The type and distance-bucket one-hots are pure functions of the endpoints, so
    they are regenerated here rather than stored -- twelve of the eighteen columns
    are one-hot, and storing them would have cost roughly 350 GB of RAM to hold
    values that a ``searchsorted`` reproduces exactly.

    ``bp_layer`` carries both facts about an edge's type: zero means the edge is
    not a base pair, non-zero is the bracket layer it came from. That mirrors
    ``create_edge_features_v2``, which tests base-pair membership *before*
    sequence adjacency.
    """
    num_edges = edge_index.shape[0]
    num_buckets = len(distance_boundaries) + 1
    width = 2 + num_buckets + 1 + (TOPO_EDGE_FEATURE_DIM if topo is not None else 0)
    features = np.zeros((num_edges, width), dtype=np.float32)
    if num_edges == 0:
        return features

    layer = bp_layer.astype(np.float32)
    is_pair = layer > 0
    features[:, 0] = ~is_pair
    features[:, 1] = is_pair

    dist = np.abs(edge_index[:, 0].astype(np.int32) - edge_index[:, 1].astype(np.int32))
    # `_sequence_distance_bucket` returns the first index whose boundary is >= dist,
    # and len(boundaries) when dist exceeds all of them -- exactly a left-search.
    bucket = np.searchsorted(np.asarray(distance_boundaries), dist, side="left")
    features[np.arange(num_edges), 2 + bucket] = 1.0
    features[:, 2 + num_buckets] = layer
    if topo is not None:
        features[:, 3 + num_buckets :] = topo
    return features


def expand_pair_metadata(
    edge_index: np.ndarray, bp_layer: np.ndarray, length: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Dense (partner index, leader mask) from the cached edges.

    Base pairs appear as both directions in ``edge_index``. The leader is the
    lower-indexed endpoint, matching the ``for left, right, _ in pairs`` loop that
    the uncached path runs.
    """
    partner = np.full(length, -1, dtype=np.int64)
    leader = np.zeros(length, dtype=bool)
    if edge_index.shape[0] == 0:
        return partner, leader
    is_pair = bp_layer > 0
    if not is_pair.any():
        return partner, leader
    src = edge_index[is_pair, 0].astype(np.int64)
    dst = edge_index[is_pair, 1].astype(np.int64)
    partner[src] = dst
    partner[dst] = src
    leader[np.minimum(src, dst)] = True
    return partner, leader
