"""Dataset, graph featurization and Lightning DataModule for RNA inverse design.

Base node features (7 dims):
  0-4: Masked nucleotide one-hot [A, C, G, U, MASK]
  5:   Paired indicator
  6:   Positional scalar

Base edge features (13 dims with the default distance boundaries):
  0-1:  Edge type [backbone, basepair]
  2-11: Distance bucket one-hot (10 bins)
  12:   Basepair layer scalar

Optional blocks add Laplacian PE, RWSE, geometric scalars and energetic loop sizes to
the node features, and topological features to the edge features. The released
generator uses Laplacian PE (k=8), RWSE (k=16), geometric scalars and topological
edge features, which gives 36 node and 18 edge dimensions (``configs/checkpoint.json``).

Pseudoknot-aware: parses (), [], {}, <> brackets.
Hybrid encoder masking: training=partial mask, val/test=all MASK.
"""

import hashlib
import json
import os
import pickle
import subprocess
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch, Data

from src.data.cluster_sampling import ClusterThenMemberSampler
from src.data.rna_cache import load_cache
from src.utils.rna_utils import (
    DEFAULT_DISTANCE_BOUNDARIES,
    ENERGETIC_SIZE_FEATURE_DIM,
    GEOMETRIC_SCALAR_FEATURE_DIM,
    NUC_TO_IDX,
    TOPO_EDGE_FEATURE_DIM,
    compute_element_type_onehot,
    compute_laplacian_pe,
    compute_random_walk_pe,
    compute_rwse,
    compute_stem_position_feature,
    create_edge_features_v2,
    create_node_features_v2,
    encode_sequence,
    structure_to_adjacency_v2,
)


def _rna_utils_current_sha(rna_utils_path: str = "src/utils/rna_utils.py") -> str:
    """Return a SHA for rna_utils.py (git SHA or content hash fallback)."""
    try:
        result = subprocess.run(
            ["git", "log", "-1", "--format=%H", "--", rna_utils_path],
            capture_output=True,
            text=True,
            timeout=10,
        )
        sha = result.stdout.strip()
        if sha:
            return sha
    except Exception:
        pass
    # Fallback: content hash
    try:
        with open(rna_utils_path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:16]
    except OSError:
        return ""


def _load_motif_cache(dataset_dir: str, split: str) -> Optional[Dict[str, List[Tuple]]]:
    """Load pre-computed motif cache if present and SHA-validated.

    Returns dict[name -> list[tuple]] or None (falls back to live extraction).
    Tuple layout: (unit_type, positions_tuple, bracket_layer, crossing_group).
    """
    pkl_path = os.path.join(dataset_dir, f"{split}_motifs.pkl")
    meta_path = os.path.join(dataset_dir, f"{split}_motifs.meta.json")

    if not os.path.exists(pkl_path) or not os.path.exists(meta_path):
        return None

    with open(meta_path) as f:
        meta = json.load(f)

    current_sha = _rna_utils_current_sha()
    cached_sha = meta.get("rna_utils_sha", "")

    if current_sha and cached_sha and current_sha != cached_sha:
        warnings.warn(
            f"WARNING: Motif cache SHA mismatch for split '{split}'. "
            f"Expected {cached_sha[:12]}, got {current_sha[:12]}. "
            f"Falling back to live extraction. "
            f"Regenerate the motif cache for the current src/utils/rna_utils.py.",
            UserWarning,
            stacklevel=3,
        )
        return None

    with open(pkl_path, "rb") as f:
        cache: Dict[str, List[Tuple]] = pickle.load(f)

    print(f"[motif cache] Loaded {split} motif cache: " f"{len(cache):,} entries from {pkl_path}")
    return cache


# Valid nucleotides for encoding
_VALID_NUCS = set(NUC_TO_IDX.keys())


def _sanitize_sequence(seq: str) -> str:
    """Replace non-standard nucleotides (N, M, R, etc.) with 'A'."""
    return "".join(c if c.upper() in _VALID_NUCS else "A" for c in seq)


def fixed_stratified_validation_indices(
    val_df,
    subset_size: int,
    seed: int,
    length_bins: int = 8,
    pair_density_bins: int = 4,
) -> List[int]:
    """Select a fixed proportional validation panel without changing row order.

    Strata cross sequence-length quantiles, target paired-fraction quantiles, and
    pseudoknot presence. Largest-remainder allocation makes the requested panel
    size exact, while the seeded within-stratum draw makes it reproducible.
    Returned indices are sorted so validation order is stable across launches.
    """
    import pandas as pd

    n_rows = len(val_df)
    if subset_size <= 0:
        raise ValueError("val_subset_size must be positive")
    if subset_size >= n_rows:
        return list(range(n_rows))

    structures = val_df["structure"].astype(str)
    lengths = val_df["sequence"].astype(str).str.len().astype(float)
    paired_fraction = structures.str.count(r"[()\[\]{}<>]") / lengths.clip(lower=1.0)
    has_pseudoknot = structures.str.contains(r"[\[\]{}<>]", regex=True).astype(int)

    def _quantile_codes(values, requested_bins: int):
        if requested_bins <= 1 or values.nunique() <= 1:
            return pd.Series(0, index=values.index, dtype=int)
        return (
            pd.qcut(
                values,
                q=min(requested_bins, int(values.nunique())),
                labels=False,
                duplicates="drop",
            )
            .fillna(0)
            .astype(int)
        )

    strata = pd.DataFrame(
        {
            "length": _quantile_codes(lengths, length_bins),
            "paired_fraction": _quantile_codes(paired_fraction, pair_density_bins),
            "pseudoknot": has_pseudoknot,
        }
    )
    grouped = [
        (tuple(key) if isinstance(key, tuple) else (key,), np.asarray(list(rows), dtype=int))
        for key, rows in strata.groupby(list(strata.columns), sort=True).groups.items()
    ]

    exact_quotas = [len(rows) * subset_size / n_rows for _, rows in grouped]
    allocations = [int(np.floor(quota)) for quota in exact_quotas]
    remaining = subset_size - sum(allocations)
    remainder_order = sorted(
        range(len(grouped)),
        key=lambda i: (-(exact_quotas[i] - allocations[i]), grouped[i][0]),
    )
    for i in remainder_order[:remaining]:
        allocations[i] += 1

    rng = np.random.default_rng(seed)
    selected: List[int] = []
    for (_, rows), count in zip(grouped, allocations):
        if count:
            selected.extend(rng.choice(rows, size=count, replace=False).tolist())
    selected.sort()
    if len(selected) != subset_size or len(set(selected)) != subset_size:
        raise RuntimeError("Fixed stratified validation selection was not exact and unique")
    return selected


# CoW-safe packed data_list (for large corpora)


class PackedStrCols:
    """Columnar string store that survives DataLoader fork-workers without exploding RAM.

    A plain ``list`` of N (structure, sequence, name) tuples holds ~5N Python objects.
    Under ``num_workers>0`` each forked worker's refcount writes break copy-on-write and
    balloon the list to its full size *per worker* (27.5M rows → ~500 GB across 6 workers).

    Here each column is packed into ONE contiguous ``np.uint8`` byte-buffer + an ``int64``
    offset array. Workers then share a handful of big arrays copy-on-write (one refcount
    touch per array, not per element), so total RAM stays ~flat regardless of ``num_workers``.
    Indexing returns the same 2-/3-tuple of ``str`` the old list did, so callers are unchanged.
    """

    def __init__(self, columns: List[List[str]]):
        """Pack each equal-length list of strings in ``columns`` into a byte buffer."""

        self._bufs: List[np.ndarray] = []
        self._offs: List[np.ndarray] = []
        self._n = len(columns[0]) if columns else 0
        for col in columns:
            enc = [s.encode("utf-8") for s in col]
            lens = np.fromiter((len(x) for x in enc), dtype=np.int64, count=len(enc))
            off = np.zeros(len(enc) + 1, dtype=np.int64)
            np.cumsum(lens, out=off[1:])
            self._bufs.append(np.frombuffer(b"".join(enc), dtype=np.uint8))
            self._offs.append(off)

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, i: int | slice):
        if isinstance(i, slice):
            return [self[index] for index in range(*i.indices(self._n))]
        return tuple(
            buf[off[i] : off[i + 1]].tobytes().decode("utf-8")
            for buf, off in zip(self._bufs, self._offs)
        )


# Dataset class


class RNAInverseDesignDataset(Dataset):
    """Dataset for RNA inverse design with upgraded featurization.

    Args:
        data_list: List of (structure, sequence, name) tuples.
                   The name field is optional (fallback: integer index as string).
        max_length: Maximum sequence length (for filtering).
        training: If True, apply hybrid encoder masking. If False, all MASK.
        enc_mask_full_prob: Probability that a training sample is fully masked.
        enc_mask_range: (lo, hi) for Uniform mask probability on partial samples.
        lap_pe_k: Number of Laplacian eigenvectors.
        concat_lap_pe: Whether to concatenate LapPE to node features.
        pe_feature_type: Which k-column structural encoding to append:
            "laplacian" (default) or "rwse".
        include_scalar_pos: Whether to include scalar 5'->3' position.
        distance_boundaries: Bucket boundaries for edge distance features.
        cache_path: Optional path to the PyG graph cache (edge_index / lap_pe).
        motif_cache: Optional dict[name -> list[tuple]] from precomputed motifs.
                     Tuple layout: (unit_type, positions_tuple, bracket_layer,
                     crossing_group).  When present, __getitem__ attaches
                     ``structural_units`` to each sample, avoiding live
                     extract_structural_units() calls in the denoiser.
    """

    def __init__(
        self,
        data_list: List[Tuple],
        max_length: Optional[int] = None,
        training: bool = True,
        enc_mask_full_prob: float = 0.1,
        enc_mask_range: Tuple[float, float] = (0.3, 0.7),
        lap_pe_k: int = 8,
        concat_lap_pe: bool = True,
        pe_feature_type: str = "laplacian",
        include_scalar_pos: bool = True,
        include_element_type: bool = False,
        include_stem_position: bool = False,
        distance_boundaries: Optional[List[int]] = None,
        cache_path: Optional[str] = None,
        motif_cache: Optional[Dict[str, List[Tuple]]] = None,
        add_rwse: bool = False,
        rwse_k: int = 16,
        add_topo_edges: bool = False,
        add_geometric_scalars: bool = False,
        add_energetic_sizes: bool = False,
        feat_cache: Optional[Dict] = None,
    ):
        # data_list elements are (structure, sequence) or (structure, sequence, name)
        self.data_list = data_list
        self.max_length = max_length
        self.training = training
        self.enc_mask_full_prob = enc_mask_full_prob
        self.enc_mask_range = tuple(enc_mask_range)
        self.lap_pe_k = lap_pe_k
        self.concat_lap_pe = concat_lap_pe
        self.pe_feature_type = pe_feature_type
        self.include_scalar_pos = include_scalar_pos
        self.include_element_type = include_element_type
        self.include_stem_position = include_stem_position
        self.distance_boundaries = (
            distance_boundaries if distance_boundaries is not None else DEFAULT_DISTANCE_BOUNDARIES
        )
        # union / energ featurization flags (structure-only)
        self.add_rwse = add_rwse
        self.rwse_k = rwse_k
        self.add_topo_edges = add_topo_edges
        self.add_geometric_scalars = add_geometric_scalars
        self.add_energetic_sizes = add_energetic_sizes

        # Motif cache: dict[name -> list[tuple]] or None
        self._motif_cache: Optional[Dict[str, List[Tuple]]] = motif_cache

        # Filter by length (works for both 2-tuples and 3-tuples)
        if max_length is not None:
            self.data_list = [item for item in self.data_list if len(item[1]) <= max_length]

        # Try to load PyG graph cache (edge_index / lap_pe)
        self.cache = None
        if cache_path is not None:
            self.cache = load_cache(cache_path)
            if self.cache is not None:
                # Verify cache size matches data_list
                if len(self.cache) != len(self.data_list):
                    warnings.warn(
                        f"Cache size mismatch: cache={len(self.cache)}, "
                        f"data={len(self.data_list)}. Cache will be ignored.",
                        stacklevel=2,
                    )
                    self.cache = None

        # Memory-mapped feature cache (precomputed RWSE / LapPE), index-aligned to data_list.
        # When present, __getitem__ slices these instead of computing them on the fly.
        self._feat_rwse = self._feat_lap = self._feat_off = None
        if feat_cache is not None:
            self._feat_off = feat_cache["offsets"]
            self._feat_rwse = feat_cache.get("rwse")
            self._feat_lap = feat_cache.get("lappe")
            if len(self._feat_off) - 1 < len(self.data_list):
                raise ValueError(
                    f"feat_cache covers {len(self._feat_off) - 1} structures < data_list "
                    f"{len(self.data_list)}. Rebuild the feature cache for this dataset."
                )

        mode = "TRAIN (hybrid mask)" if training else "VAL/TEST (all MASK)"
        core_node_dim = 7 if include_scalar_pos else 6
        extra_dim = (6 if include_element_type else 0) + (1 if include_stem_position else 0)
        node_dim = core_node_dim + (lap_pe_k if concat_lap_pe else 0) + extra_dim
        if add_rwse:
            node_dim += rwse_k
        if add_geometric_scalars:
            node_dim += GEOMETRIC_SCALAR_FEATURE_DIM
        if add_energetic_sizes:
            node_dim += ENERGETIC_SIZE_FEATURE_DIM
        edge_dim = 2 + len(self.distance_boundaries) + 1 + 1
        if add_topo_edges:
            edge_dim += TOPO_EDGE_FEATURE_DIM
        cache_status = "cached" if self.cache is not None else "on-the-fly"
        motif_status = (
            f"motif_cache={len(self._motif_cache):,}"
            if self._motif_cache is not None
            else "motif_cache=None"
        )
        print(
            f"[v2] Loaded {len(self.data_list)} samples | {mode} | {cache_status} | "
            f"{motif_status} | pe={pe_feature_type}, scalar_pos={include_scalar_pos} | "
            f"node_dim={node_dim}, edge_dim={edge_dim}"
        )

    def __len__(self) -> int:
        return len(self.data_list)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.data_list[idx]
        if len(item) == 3:
            structure, sequence, name = item
        else:
            structure, sequence = item[0], item[1]
            name = str(idx)
        sequence = _sanitize_sequence(sequence)

        # Try to use cache for expensive computations
        if self.cache is not None:
            cached = self.cache[idx]
            # Cache builders may store NumPy arrays to avoid torch's
            # file-descriptor tensor sharing when preprocessing in parallel.
            # as_tensor is zero-copy for those CPU arrays.
            edge_index = torch.as_tensor(cached["edge_index"])
            pairs = cached["pairs"]
            length = cached["length"]
            cached_rwse_value = cached.get("rwse")
            cached_rwse = (
                torch.as_tensor(cached_rwse_value) if cached_rwse_value is not None else None
            )
            if self.concat_lap_pe and self.lap_pe_k > 0:
                if self.pe_feature_type == "laplacian":
                    cached_lap_pe_value = cached.get("lap_pe")
                    cached_lap_pe = (
                        torch.as_tensor(cached_lap_pe_value)
                        if cached_lap_pe_value is not None
                        else None
                    )
                    if cached_lap_pe is not None and cached_lap_pe.size(1) >= self.lap_pe_k:
                        lap_pe = cached_lap_pe[:, : self.lap_pe_k]
                    else:
                        lap_pe = compute_laplacian_pe(edge_index, length, k=self.lap_pe_k)
                elif self.pe_feature_type == "rwse":
                    lap_pe = compute_random_walk_pe(edge_index, length, k=self.lap_pe_k)
                else:
                    raise ValueError(
                        f"Unknown pe_feature_type={self.pe_feature_type!r}; "
                        "expected 'laplacian' or 'rwse'."
                    )
            else:
                lap_pe = None
        else:
            # Fallback: compute on-the-fly (existing code)
            length = len(structure)
            cached_rwse = None

            # 1. Parse structure (pseudoknot-aware)
            edge_index, pairs = structure_to_adjacency_v2(structure)

            # 2. Appended PE/SE feature block — from the memory-mapped feature cache if available, else compute.
            if not (self.concat_lap_pe and self.lap_pe_k > 0):
                lap_pe = None
            elif self.pe_feature_type == "laplacian":
                if self._feat_lap is not None:
                    a, b = int(self._feat_off[idx]), int(self._feat_off[idx + 1])
                    lap_pe = torch.from_numpy(np.asarray(self._feat_lap[a:b], dtype=np.float32))
                else:
                    lap_pe = compute_laplacian_pe(edge_index, length, k=self.lap_pe_k)
            elif self.pe_feature_type == "rwse":
                lap_pe = compute_random_walk_pe(edge_index, length, k=self.lap_pe_k)
            else:
                raise ValueError(
                    f"Unknown pe_feature_type={self.pe_feature_type!r}; "
                    "expected 'laplacian' or 'rwse'."
                )

        # 3. Encoder masking
        #    Training: all-False (no masking here; the MDLM model will apply
        #    the decoder mask to node features in its forward() so that
        #    encoder and decoder see the exact same mask).
        #    Val/test: all-True (fully masked, as before).
        if self.training:
            enc_mask = torch.zeros(length, dtype=torch.bool)
        else:
            enc_mask = torch.ones(length, dtype=torch.bool)

        # 3b. RWSE from the memory-mapped feature cache if available, else compute it.
        if not self.add_rwse:
            rwse = None
        elif cached_rwse is not None and cached_rwse.size(1) >= self.rwse_k:
            rwse = cached_rwse[:, : self.rwse_k]
        elif self._feat_rwse is not None:
            a, b = int(self._feat_off[idx]), int(self._feat_off[idx + 1])
            rwse = torch.from_numpy(np.asarray(self._feat_rwse[a:b], dtype=np.float32))
        else:
            rwse = compute_rwse(edge_index, length, k=self.rwse_k)

        # 4. Node features — compute optional structural features on-the-fly
        element_type_onehot = (
            compute_element_type_onehot(structure) if self.include_element_type else None
        )
        stem_position = (
            compute_stem_position_feature(pairs, length) if self.include_stem_position else None
        )
        node_features, y = create_node_features_v2(
            structure=structure,
            sequence=sequence,
            mask=enc_mask,
            lap_pe=lap_pe,
            concat_lap_pe=self.concat_lap_pe,
            rwse=rwse,
            add_geometric_scalars=self.add_geometric_scalars,
            add_energetic_sizes=self.add_energetic_sizes,
            include_scalar_pos=self.include_scalar_pos,
            element_type_onehot=element_type_onehot,
            stem_position=stem_position,
        )

        # 5. Edge features
        edge_attr = create_edge_features_v2(
            edge_index=edge_index,
            pairs=pairs,
            distance_boundaries=self.distance_boundaries,
            add_topo=self.add_topo_edges,
            structure=structure,
        )

        # 6. Motif cache lookup — avoids live extract_structural_units() in denoiser.
        # Returns list[tuple] or None; denoiser falls back to live extraction if None.
        structural_units: Optional[List[Tuple]] = None
        if self._motif_cache is not None:
            structural_units = self._motif_cache.get(name, None)

        # Dense pair metadata is cheap to construct here because the structure
        # has already been parsed.  Keeping it on the CPU until Lightning moves
        # the collated batch avoids reparsing Python strings and synchronizing
        # once per example inside the GPU training step.
        pair_partner_index = torch.full((length,), -1, dtype=torch.long)
        pair_leader_mask = torch.zeros(length, dtype=torch.bool)
        for left, right, _layer in pairs:
            pair_partner_index[left] = right
            pair_partner_index[right] = left
            pair_leader_mask[left] = True

        return {
            "name": name,
            "node_features": node_features,
            "edge_index": edge_index,
            "edge_attr": edge_attr,
            "sequence": encode_sequence(sequence),
            "structure": structure,
            "structural_units": structural_units,
            "pair_partner_index": pair_partner_index,
            "pair_leader_mask": pair_leader_mask,
            "seq_length": length,
            "enc_mask": enc_mask,
            "y": y,
        }


# Collate function


def collate_rna_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate function for batching RNA graphs."""
    graphs = []
    sequences = []
    structures = []
    names = []
    structural_units_batch = []

    for sample in batch:
        data = Data(
            x=sample["node_features"],
            edge_index=sample["edge_index"],
            edge_attr=sample["edge_attr"],
            enc_mask=sample["enc_mask"],
            y=sample["y"],
        )
        graphs.append(data)
        sequences.append(sample["sequence"])
        structures.append(sample["structure"])
        names.append(str(sample.get("name", len(names))))
        # structural_units is list[tuple] or None
        structural_units_batch.append(sample.get("structural_units", None))

    # Batch graphs using PyG (auto-batches x, edge_index, edge_attr, enc_mask, y)
    batched_graphs = Batch.from_data_list(graphs)

    # Pad sequences
    max_len = max(len(seq) for seq in sequences)
    batch_size = len(sequences)

    seq = torch.full((batch_size, max_len), -100, dtype=torch.long)
    seq_mask = torch.zeros(batch_size, max_len, dtype=torch.bool)
    pair_partner_index = torch.full((batch_size, max_len), -1, dtype=torch.long)
    pair_leader_mask = torch.zeros(batch_size, max_len, dtype=torch.bool)

    for i, seq_tokens in enumerate(sequences):
        L = len(seq_tokens)
        seq[i, :L] = seq_tokens
        seq_mask[i, :L] = True
        pair_partner_index[i, :L] = batch[i]["pair_partner_index"]
        pair_leader_mask[i, :L] = batch[i]["pair_leader_mask"]

    return {
        "node_features": batched_graphs.x,
        "edge_index": batched_graphs.edge_index,
        "edge_attr": batched_graphs.edge_attr,
        "batch": batched_graphs.batch,
        "enc_mask": batched_graphs.enc_mask,
        "y": batched_graphs.y,
        "seq": seq,
        "seq_mask": seq_mask,
        "pair_partner_index": pair_partner_index,
        "pair_leader_mask": pair_leader_mask,
        "structures": structures,
        "names": names,
        # list[list[tuple] | None], one entry per sample; None = cache miss
        "structural_units_batch": structural_units_batch,
    }


# DataModule


class RNADataModule(LightningDataModule):
    """DataModule for RNA inverse design with upgraded featurization.

    Featurization arms combine optional feature flags (all default off), selected
    through the experiment configuration. Two named combinations are used elsewhere
    in the codebase:
      union = add_rwse + add_topo_edges + add_geometric_scalars   -> node 36 / edge 18
      energ = union + add_energetic_sizes                         -> node 52 / edge 18

    Args:
        data_dir: Root data directory (e.g., "data/").
        data_subdir: Subdirectory containing train/val/test CSVs.
        batch_size: Batch size.
        num_workers: DataLoader workers.
        pin_memory: Pin memory for GPU transfer.
        train_val_test_split: Not used (splits are pre-defined CSVs).
        max_length: Maximum RNA sequence length.
        include_edge_features: Unused. Edge features are always included.
        max_samples: Limit dataset size for debugging.
        folding_method: Folding engine (unused at data load time).
        enc_mask_full_prob: Fraction of training samples fully masked.
        enc_mask_range: Uniform range for partial mask probability.
        lap_pe_k: Number of Laplacian eigenvectors.
        concat_lap_pe: Concatenate LapPE to node features.
        pe_feature_type: Which PE/SE feature block to append ("laplacian" or "rwse").
        include_scalar_pos: Whether to include scalar 5'->3' position feature.
        distance_buckets: Bucket boundaries for edge distance features.
        train_sampling_strategy: ``row_uniform`` (shuffle every row once per
            epoch) or ``cluster_then_member`` (uniform cluster, then uniform
            member, with replacement and the same default epoch length).
        train_cluster_membership: For cluster sampling, either a row-aligned
            ``.npy`` file or a CSV/TSV mapping with ``name`` and ``cluster_id``
            columns. Relative paths resolve inside ``data_subdir``. If omitted,
            ``train.csv`` must itself contain ``cluster_id``.
        train_epoch_samples: Optional examples per cluster-sampled epoch.
            Defaults to the number of training rows.
        sampler_seed: Base seed for deterministic cluster/member draws.
    """

    def __init__(
        self,
        data_dir: str = "data/",
        data_subdir: str = "bpRNA-1m_1024cap",
        batch_size: int = 32,
        eval_batch_size: Optional[int] = None,
        num_workers: int = 0,
        eval_num_workers: Optional[int] = None,
        persistent_workers: bool = True,
        pin_memory: bool = False,
        train_val_test_split: Tuple[float, float, float] = (0.8, 0.1, 0.1),
        max_length: Optional[int] = None,
        include_edge_features: bool = True,
        max_samples: Optional[int] = None,
        folding_method: str = "eternafold",
        enc_mask_full_prob: float = 0.2,
        enc_mask_range: List[float] = None,
        lap_pe_k: int = 8,
        concat_lap_pe: bool = True,
        pe_feature_type: str = "laplacian",
        include_scalar_pos: bool = True,
        include_element_type: bool = False,
        include_stem_position: bool = False,
        distance_buckets: List[int] = None,
        use_cache: bool = True,
        add_rwse: bool = False,
        rwse_k: int = 16,
        add_topo_edges: bool = False,
        add_geometric_scalars: bool = False,
        add_energetic_sizes: bool = False,
        feat_cache_subdir: Optional[str] = None,
        train_sampling_strategy: str = "row_uniform",
        train_cluster_membership: Optional[str] = None,
        train_epoch_samples: Optional[int] = None,
        sampler_seed: int = 42,
        val_subset_size: Optional[int] = None,
        val_subset_seed: int = 1234,
        val_stratify_length_bins: int = 8,
        val_stratify_pair_density_bins: int = 4,
    ) -> None:
        super().__init__()

        # Handle mutable defaults
        if enc_mask_range is None:
            enc_mask_range = [0.4, 0.7]
        if distance_buckets is None:
            distance_buckets = DEFAULT_DISTANCE_BOUNDARIES

        self.save_hyperparameters(logger=False)

        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None
        self._train_cluster_ids: Optional[np.ndarray] = None
        self.train_sampler: Optional[ClusterThenMemberSampler] = None
        self._val_subset_indices: Optional[List[int]] = None

        self.collate_fn = collate_rna_batch

    def prepare_data(self) -> None:
        """Warn if the configured data directory does not exist."""
        if not os.path.exists(self.hparams.data_dir):
            warnings.warn(f"DATA DIRECTORY NOT FOUND: {self.hparams.data_dir}", UserWarning)

    def setup(self, stage: Optional[str] = None) -> None:
        """Load and cache the train/val/test splits, if not already loaded."""
        if self.data_train is not None:
            return

        train_data, val_data, test_data = self._load_rna_data()

        # Import cache_path_for_split here to avoid circular imports
        from src.data.rna_cache import cache_path_for_split

        # Determine cache paths for each split if caching is enabled
        if self.hparams.use_cache:
            train_cache_path = cache_path_for_split(
                self.hparams.data_dir, self.hparams.data_subdir, "train"
            )
            val_cache_path = cache_path_for_split(
                self.hparams.data_dir, self.hparams.data_subdir, "val"
            )
            test_cache_path = cache_path_for_split(
                self.hparams.data_dir, self.hparams.data_subdir, "test"
            )
        else:
            train_cache_path = None
            val_cache_path = None
            test_cache_path = None

        # Load motif caches (precomputed structural units) if present.
        dataset_dir = os.path.join(self.hparams.data_dir, self.hparams.data_subdir)
        train_motif_cache = _load_motif_cache(dataset_dir, "train")
        val_motif_cache = _load_motif_cache(dataset_dir, "val")
        test_motif_cache = _load_motif_cache(dataset_dir, "test")

        # Memory-mapped precomputed feature cache (RWSE / LapPE) — index-aligned, shared via mmap.
        feat_train = feat_val = feat_test = None
        if self.hparams.feat_cache_subdir:
            import json

            fdir = os.path.join(dataset_dir, self.hparams.feat_cache_subdir)

            def _load_feat(split):
                sd = os.path.join(fdir, split)
                meta_path = os.path.join(sd, "meta.json")
                if not os.path.exists(meta_path):
                    warnings.warn(
                        f"feat_cache '{self.hparams.feat_cache_subdir}' has no '{split}' split "
                        f"at {sd}; falling back to on-the-fly RWSE/LapPE for this split.",
                        stacklevel=2,
                    )
                    return None
                meta = json.load(open(meta_path))
                T = meta["total_nodes"]
                return {
                    "offsets": np.load(os.path.join(sd, "offsets.npy")),
                    "rwse": np.memmap(
                        os.path.join(sd, "rwse.f16"),
                        dtype=np.float16,
                        mode="r",
                        shape=(T, meta["rwse_k"]),
                    ),
                    "lappe": np.memmap(
                        os.path.join(sd, "lappe.f16"),
                        dtype=np.float16,
                        mode="r",
                        shape=(T, meta["lap_pe_k"]),
                    ),
                }

            feat_train, feat_val, feat_test = (
                _load_feat("train"),
                _load_feat("val"),
                _load_feat("test"),
            )

        common_kwargs = dict(
            max_length=self.hparams.max_length,
            enc_mask_full_prob=self.hparams.enc_mask_full_prob,
            enc_mask_range=tuple(self.hparams.enc_mask_range),
            lap_pe_k=self.hparams.lap_pe_k,
            concat_lap_pe=self.hparams.concat_lap_pe,
            pe_feature_type=self.hparams.pe_feature_type,
            include_scalar_pos=self.hparams.include_scalar_pos,
            include_element_type=self.hparams.include_element_type,
            include_stem_position=self.hparams.include_stem_position,
            distance_boundaries=self.hparams.distance_buckets,
            add_rwse=self.hparams.add_rwse,
            rwse_k=self.hparams.rwse_k,
            add_topo_edges=self.hparams.add_topo_edges,
            add_geometric_scalars=self.hparams.add_geometric_scalars,
            add_energetic_sizes=self.hparams.add_energetic_sizes,
        )

        self.data_train = RNAInverseDesignDataset(
            data_list=train_data,
            training=True,
            cache_path=train_cache_path,
            motif_cache=train_motif_cache,
            feat_cache=feat_train,
            **common_kwargs,
        )
        full_val_dataset = RNAInverseDesignDataset(
            data_list=val_data,
            training=False,
            cache_path=val_cache_path,
            motif_cache=val_motif_cache,
            feat_cache=feat_val,
            **common_kwargs,
        )
        if self._val_subset_indices is None:
            self.data_val = full_val_dataset
        else:
            from torch.utils.data import Subset

            self.data_val = Subset(full_val_dataset, self._val_subset_indices)
            panel_names = [
                val_data[i][-1] if len(val_data[i]) >= 3 else str(i)
                for i in self._val_subset_indices
            ]
            panel_sha = hashlib.sha256("\n".join(panel_names).encode("utf-8")).hexdigest()
            print(
                f"[validation panel] fixed stratified n={len(self._val_subset_indices):,} "
                f"seed={self.hparams.val_subset_seed} names_sha256={panel_sha}"
            )
        self.data_test = RNAInverseDesignDataset(
            data_list=test_data,
            training=False,
            cache_path=test_cache_path,
            motif_cache=test_motif_cache,
            feat_cache=feat_test,
            **common_kwargs,
        )

    def _load_training_cluster_ids(self, train_df: "Any", processed_dir: str) -> np.ndarray:
        """Load cluster labels and align them exactly to ``train.csv`` rows."""

        membership = self.hparams.train_cluster_membership
        if membership is None:
            if "cluster_id" not in train_df.columns:
                raise ValueError(
                    "train_sampling_strategy='cluster_then_member' requires either "
                    "data.train_cluster_membership or a cluster_id column in train.csv"
                )
            labels = train_df["cluster_id"].to_numpy()
        else:
            membership_path = Path(str(membership))
            if not membership_path.is_absolute():
                membership_path = Path(processed_dir) / membership_path
            if not membership_path.exists():
                raise FileNotFoundError(f"Training cluster membership not found: {membership_path}")

            if membership_path.suffix.lower() == ".npy":
                labels = np.load(membership_path, allow_pickle=False)
                if len(labels) != len(train_df):
                    raise ValueError(
                        f"Row-aligned cluster file has {len(labels):,} labels but "
                        f"train.csv has {len(train_df):,} rows: {membership_path}"
                    )
            else:
                import pandas as pd

                sep = "\t" if membership_path.suffix.lower() in {".tsv", ".tab"} else ","
                mapping = pd.read_csv(membership_path, sep=sep)
                cluster_col = next(
                    (c for c in ("cluster_id", "rep_id") if c in mapping.columns), None
                )
                name_col = next((c for c in ("name", "member_id") if c in mapping.columns), None)
                if cluster_col is None or name_col is None:
                    raise ValueError(
                        f"{membership_path} must contain name/member_id and "
                        "cluster_id/rep_id columns"
                    )
                if "name" not in train_df.columns:
                    raise ValueError(
                        "Name-keyed cluster membership requires a name column in train.csv"
                    )

                mapping_names = mapping[name_col].astype(str)
                duplicate_names = mapping_names.duplicated(keep=False)
                if duplicate_names.any():
                    examples = mapping_names.loc[duplicate_names].head(5).tolist()
                    raise ValueError(
                        f"Cluster membership has duplicate member names, e.g. {examples}"
                    )
                keyed = mapping.assign(__name=mapping_names).set_index("__name")[cluster_col]
                train_names = train_df["name"].astype(str)
                aligned = keyed.reindex(train_names)
                if aligned.isna().any():
                    missing = train_names.loc[aligned.isna().to_numpy()].head(5).tolist()
                    raise ValueError(
                        f"Cluster membership is missing {int(aligned.isna().sum()):,} "
                        f"training names, e.g. {missing}"
                    )
                labels = aligned.to_numpy()

        labels = np.asarray(labels)
        if labels.ndim != 1 or len(labels) != len(train_df):
            raise ValueError(
                f"Training cluster labels must be row-aligned and one-dimensional; "
                f"got shape={labels.shape}, train_rows={len(train_df):,}"
            )
        return labels

    def _load_rna_data(self):
        """Load preprocessed RNA data splits from data_subdir."""
        import pandas as pd

        data_subdir = self.hparams.data_subdir
        processed_dir = os.path.join(self.hparams.data_dir, data_subdir)

        if not os.path.exists(os.path.join(processed_dir, "train.csv")):
            raise FileNotFoundError(
                f"Preprocessed data not found in {processed_dir}/\n"
                f"Expected train.csv, val.csv, test.csv"
            )

        print(f"[v2] Loading RNA data from {processed_dir}...")

        train_df = pd.read_csv(os.path.join(processed_dir, "train.csv"))
        val_df = pd.read_csv(os.path.join(processed_dir, "val.csv"))
        test_df = pd.read_csv(os.path.join(processed_dir, "test.csv"))

        strategy = str(self.hparams.train_sampling_strategy).lower()
        if strategy not in {"row_uniform", "cluster_then_member"}:
            raise ValueError(
                "train_sampling_strategy must be 'row_uniform' or "
                f"'cluster_then_member', got {self.hparams.train_sampling_strategy!r}"
            )
        train_cluster_ids = (
            self._load_training_cluster_ids(train_df, processed_dir)
            if strategy == "cluster_then_member"
            else None
        )
        if self.hparams.val_subset_size is not None:
            self._val_subset_indices = fixed_stratified_validation_indices(
                val_df,
                subset_size=int(self.hparams.val_subset_size),
                seed=int(self.hparams.val_subset_seed),
                length_bins=int(self.hparams.val_stratify_length_bins),
                pair_density_bins=int(self.hparams.val_stratify_pair_density_bins),
            )

        # Pack into CoW-safe columnar arrays (PackedStrCols) instead of a Python list of
        # tuples — essential at 27.5M rows so DataLoader workers don't each copy the list
        # (see PackedStrCols docstring). max_samples applied as a row limit before packing.
        def _build_data_list(df: "pd.DataFrame", limit: Optional[int] = None) -> PackedStrCols:
            if limit is not None:
                df = df.iloc[:limit]
            structs = df["structure"].astype(str).tolist()
            seqs = df["sequence"].astype(str).tolist()
            if "name" in df.columns:
                return PackedStrCols([structs, seqs, df["name"].astype(str).tolist()])
            return PackedStrCols([structs, seqs])

        if self.hparams.max_samples is not None:
            n = self.hparams.max_samples
            train_limit = int(n * 0.8)
            train_data = _build_data_list(train_df, train_limit)
            val_data = _build_data_list(val_df, int(n * 0.1))
            test_data = _build_data_list(test_df, int(n * 0.1))
            if train_cluster_ids is not None:
                train_cluster_ids = train_cluster_ids[:train_limit]
            print(f"Limited dataset to {self.hparams.max_samples} samples")
        else:
            train_data = _build_data_list(train_df)
            val_data = _build_data_list(val_df)
            test_data = _build_data_list(test_df)

        self._train_cluster_ids = train_cluster_ids
        print(f"Loaded {len(train_data)} train / {len(val_data)} val / {len(test_data)} test")
        return train_data, val_data, test_data

    def _worker_kwargs(self, num_workers: int, persistent_workers: bool) -> dict:
        """Return DataLoader worker kwargs, forcing fork workers when parallel.

        Fork workers share the copy-on-write ``PackedStrCols`` data list and the
        memory-mapped feature cache instead of each copying them, which keeps
        startup fast and memory usage flat as the number of workers grows.
        """
        if num_workers > 0:
            return {
                "prefetch_factor": 2,
                "persistent_workers": persistent_workers,
                "multiprocessing_context": "fork",
            }
        return {}

    def train_dataloader(self) -> DataLoader:
        """Build the training DataLoader, applying the configured sampling strategy."""
        strategy = str(self.hparams.train_sampling_strategy).lower()
        sampler = None
        shuffle = True
        if strategy == "cluster_then_member":
            if self._train_cluster_ids is None:
                raise RuntimeError("Cluster labels were not loaded before train_dataloader()")
            if len(self._train_cluster_ids) != len(self.data_train):
                raise ValueError(
                    "Cluster labels no longer align with the training dataset. "
                    f"labels={len(self._train_cluster_ids):,}, data={len(self.data_train):,}. "
                    "Use a prefiltered dataset (data.max_length=null) for cluster sampling."
                )
            sampler = ClusterThenMemberSampler(
                self._train_cluster_ids,
                num_samples=self.hparams.train_epoch_samples or len(self.data_train),
                seed=self.hparams.sampler_seed,
            )
            self.train_sampler = sampler
            shuffle = False
            print(
                f"[sampling] cluster_then_member: {sampler.num_clusters:,} clusters, "
                f"{len(sampler):,} draws/epoch, seed={self.hparams.sampler_seed}"
            )
        else:
            self.train_sampler = None

        return DataLoader(
            dataset=self.data_train,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=shuffle,
            sampler=sampler,
            collate_fn=self.collate_fn,
            **self._worker_kwargs(
                int(self.hparams.num_workers), bool(self.hparams.persistent_workers)
            ),
        )

    def val_dataloader(self) -> DataLoader:
        """Build the validation DataLoader."""
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.hparams.eval_batch_size or self.hparams.batch_size,
            num_workers=(
                self.hparams.eval_num_workers
                if self.hparams.eval_num_workers is not None
                else self.hparams.num_workers
            ),
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            collate_fn=self.collate_fn,
            **self._worker_kwargs(
                int(
                    self.hparams.eval_num_workers
                    if self.hparams.eval_num_workers is not None
                    else self.hparams.num_workers
                ),
                False,
            ),
        )

    def test_dataloader(self) -> DataLoader:
        """Build the test DataLoader."""
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.hparams.eval_batch_size or self.hparams.batch_size,
            num_workers=(
                self.hparams.eval_num_workers
                if self.hparams.eval_num_workers is not None
                else self.hparams.num_workers
            ),
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            collate_fn=self.collate_fn,
            **self._worker_kwargs(
                int(
                    self.hparams.eval_num_workers
                    if self.hparams.eval_num_workers is not None
                    else self.hparams.num_workers
                ),
                False,
            ),
        )


if __name__ == "__main__":
    print("Testing RNA DataModule v2...")

    dm = RNADataModule(data_dir="data/", batch_size=4, num_workers=0)
    dm.prepare_data()
    dm.setup()

    # Train batch
    train_loader = dm.train_dataloader()
    batch = next(iter(train_loader))
    print(f"\nBatch keys: {sorted(batch.keys())}")
    print(f"Node features shape: {batch['node_features'].shape}")
    print(f"Edge attr shape: {batch['edge_attr'].shape}")
    print(f"enc_mask shape: {batch['enc_mask'].shape}")
    print(f"y shape: {batch['y'].shape}")
    print(f"seq shape: {batch['seq'].shape}")

    node_dim = batch["node_features"].shape[-1]
    edge_dim = batch["edge_attr"].shape[-1]
    print(f"\nnode_in_dim = {node_dim} (expected 15)")
    print(f"edge_in_dim = {edge_dim} (expected 13)")

    assert node_dim == 15, f"Expected node_dim=15, got {node_dim}"
    assert edge_dim == 13, f"Expected edge_dim=13, got {edge_dim}"

    # Check training has some unmasked tokens
    mask = batch["enc_mask"]
    print(f"\nTraining enc_mask: {mask.sum().item()}/{mask.numel()} masked")
    assert mask.sum().item() < mask.numel(), "Training should have some unmasked tokens"

    # Val batch
    val_loader = dm.val_dataloader()
    val_batch = next(iter(val_loader))
    val_mask = val_batch["enc_mask"]
    print(f"Val enc_mask: {val_mask.sum().item()}/{val_mask.numel()} masked")
    assert val_mask.all(), "Val should be fully masked"

    print("\n[v2] All DataModule tests passed!")
