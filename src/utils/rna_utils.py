"""RNA-specific utility functions and metrics.

This module provides utilities for:
- RNA sequence/structure conversion
- Secondary structure prediction and validation
- Evaluation metrics (F1 score, RNA distance, etc.)
- Data preprocessing helpers
"""

import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Set, Tuple

import numpy as np
import torch

from src.utils.dotbracket import parse_dotbracket

import os
import tempfile
from pathlib import Path

VIENNARNA_AVAILABLE = False
RNA = None
ETERNAFOLD_AVAILABLE = False
ETERNAFOLD_BINARY = None
ETERNAFOLD_PARAMS = None

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_STRUCT2SEQ_DIR_ENV = os.environ.get("STRUCT2SEQ_DIR", "").strip()
_STRUCT2SEQ_DIR_CANDIDATES = [
    Path(_STRUCT2SEQ_DIR_ENV) if _STRUCT2SEQ_DIR_ENV else None,
    _PROJECT_ROOT / "external" / "Struct2SeQ",
    _PROJECT_ROOT / "Struct2SeQ",
]
_STRUCT2SEQ_DIR = next(
    (p.resolve() for p in _STRUCT2SEQ_DIR_CANDIDATES if p and p.exists()),
    # Do not resolve an unused fallback: an explicit working asset directory
    # must not block on a stale shared-filesystem automount during import.
    _PROJECT_ROOT / "external" / "Struct2SeQ",
)

_GRNADE_ROOT_ENV = os.environ.get("GRNADE_ROOT", "").strip()
_GRNADE_ROOT_CANDIDATES = [
    Path(_GRNADE_ROOT_ENV) if _GRNADE_ROOT_ENV else None,
    _PROJECT_ROOT / "external" / "geometric-rna-design",
    _PROJECT_ROOT / "geometric-rna-design",
]
_GRNADE_ROOT = next(
    (p.resolve() for p in _GRNADE_ROOT_CANDIDATES if p and p.exists()),
    _PROJECT_ROOT / "external" / "geometric-rna-design",
)

_RIBONANZA_SS_WEIGHTS_CANDIDATES = [
    _STRUCT2SEQ_DIR / "RibonanzaNet-SS.pt",
    _STRUCT2SEQ_DIR / "RibonanzaNet.pt",
    _GRNADE_ROOT / "checkpoints" / "ribonanzanet_sec_struct" / "ribonanzanet_ss.pt",
    _GRNADE_ROOT / "tools" / "ribonanzanet_sec_struct" / "ribonanzanet_ss.pt",
]


def _resolve_ribonanza_ss_weights() -> Optional[Path]:
    """Return first existing path for RibonanzaNet-SS weights, or None."""
    env_path = os.environ.get("RIBONANZA_SS_WEIGHTS", "").strip()
    if env_path and Path(env_path).exists():
        return Path(env_path).resolve()
    for p in _RIBONANZA_SS_WEIGHTS_CANDIDATES:
        if p.exists():
            return p.resolve()
    return None


def _resolve_ribonanza_config() -> Optional[Path]:
    """Return path to RibonanzaNet pairwise config, honoring RIBONANZA_CONFIG env var."""
    env_path = os.environ.get("RIBONANZA_CONFIG", "").strip()
    if env_path and Path(env_path).exists():
        return Path(env_path).resolve()
    fallback = _STRUCT2SEQ_DIR / "test10_configs" / "pairwise.yaml"
    return fallback if fallback.exists() else None


_RIBONANZA_SS_WEIGHTS_RESOLVED = _resolve_ribonanza_ss_weights()
_RIBONANZA_CONFIG = _resolve_ribonanza_config()
RIBONANZA_AVAILABLE = _RIBONANZA_CONFIG is not None and _RIBONANZA_SS_WEIGHTS_RESOLVED is not None
RIBONANZA_INPUT_PROTOCOL_VERSION = 2
_ribonanza_model = None  # lazy-loaded singleton
_ribonanza_device = None  # device the model was loaded onto
_ribonanza_strict_load = None  # records whether the resolved checkpoint matched exactly

# Ensure ARNIEFILE points to the knitnet-local arnie config.
# arnie_file.txt lives at the project root (two lines: linearpartition + TMP).
_ARNIE_FILE = Path(__file__).parent.parent.parent / "arnie_file.txt"  # knitnet/arnie_file.txt
if "ARNIEFILE" not in os.environ:
    if _ARNIE_FILE.exists():
        os.environ["ARNIEFILE"] = str(_ARNIE_FILE)
    else:
        # Fallback: write a minimal dummy to /tmp (should not happen if file is committed)
        import tempfile as _tmp

        _af = _tmp.NamedTemporaryFile(mode="w", suffix="_arnie.txt", delete=False)
        _af.write("linearpartition: .\nTMP: /tmp\n")
        _af.close()
        os.environ["ARNIEFILE"] = _af.name
        warnings.warn(
            f"arnie_file.txt not found at {_ARNIE_FILE}. Created temporary fallback.",
            UserWarning,
        )

_hungarian = None  # lazy-import of arnie._hungarian; populated on first use


def _get_ribonanza_model(device: str = "cuda"):
    """Lazy-load and cache the RibonanzaNet-SS model (avoids importing Env.py).

    On first call, loads the model onto ``device``.
    Subsequent calls reuse the cached model on the same device.
    """
    global _ribonanza_model, _ribonanza_device, _ribonanza_strict_load
    if _ribonanza_model is not None:
        # The model is cached per process, so a later request for a different
        # device cannot be honoured. Callers place their tensors on the model's
        # actual device, so results stay correct, but say so rather than let the
        # placement differ silently from what was asked.
        loaded = next(_ribonanza_model.parameters()).device
        wanted = torch.device(device)
        if wanted.type != loaded.type or (
            wanted.index is not None and wanted.index != loaded.index
        ):
            warnings.warn(
                f"RibonanzaNet-SS is already loaded on {loaded}; the request for "
                f"{device} is ignored because the model is cached per process.",
                UserWarning,
                stacklevel=2,
            )
        return _ribonanza_model

    import sys

    # torch is imported at module scope; a local import here would shadow it and
    # make the cached-model branch above reference it before assignment.
    import torch.nn as nn
    import yaml

    struct2seq_str = str(_STRUCT2SEQ_DIR)
    if struct2seq_str not in sys.path:
        sys.path.insert(0, struct2seq_str)

    from Network_test10 import RibonanzaNet as _RibonanzaNet

    with open(_RIBONANZA_CONFIG) as f:
        cfg_dict = yaml.safe_load(f)

    class _Config:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    cfg = _Config(**cfg_dict)
    cfg.dropout = 0.3  # matches finetuned_RibonanzaNet in Env.py

    # Define inline (avoids importing Env.py which has import-time side effects)
    class _FinetunedRibonanzaNet(_RibonanzaNet):
        def __init__(self, config):
            super().__init__(config)
            self.dropout_layer = nn.Dropout(0.0)
            self.ct_predictor = nn.Linear(64, 1)

        def forward(self, src):
            _, pairwise = self.get_embeddings(src, torch.ones_like(src).long().to(src.device))
            pairwise = pairwise + pairwise.permute(0, 2, 1, 3)  # symmetrize
            return self.ct_predictor(self.dropout_layer(pairwise)).squeeze(-1)

    model = _FinetunedRibonanzaNet(cfg)
    weights_path = _RIBONANZA_SS_WEIGHTS_RESOLVED
    state = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    _ribonanza_strict_load = True
    model = model.to(torch.device(device))
    _ribonanza_device = str(next(model.parameters()).device)
    model.eval()

    _ribonanza_model = model
    return _ribonanza_model


# Nucleotide encoding/decoding

# RNA nucleotide vocabulary.
NUCLEOTIDE_VOCAB = ["A", "C", "G", "U"]
NUC_TO_IDX = {nuc: idx for idx, nuc in enumerate(NUCLEOTIDE_VOCAB)}
IDX_TO_NUC = {idx: nuc for idx, nuc in enumerate(NUCLEOTIDE_VOCAB)}

# Padding is handled separately using -100 (ignore_index in CrossEntropyLoss)
# This follows the approach used in gRNAde and ProteinMPNN


def encode_sequence(sequence: str) -> torch.Tensor:
    """Encode RNA sequence string to integer tensor.

    Encodes standard RNA nucleotides (A, C, G, U) to integers 0-3.

    Args:
        sequence: RNA sequence string (e.g., "AUGC")

    Returns:
        Encoded sequence tensor [seq_len] with values in range [0, 3]

    Raises:
        KeyError: If sequence contains non-standard nucleotides
    """
    return torch.tensor([NUC_TO_IDX[nuc.upper()] for nuc in sequence], dtype=torch.long)


def decode_sequence(encoded: torch.Tensor) -> str:
    """Decode integer tensor to RNA sequence string.

    Args:
        encoded: Encoded sequence tensor [seq_len]

    Returns:
        RNA sequence string
    """
    return "".join([IDX_TO_NUC[idx.item()] for idx in encoded if idx.item() in IDX_TO_NUC])


# Secondary structure parsing


def dot_bracket_to_pairs(structure: str) -> List[Tuple[int, int]]:
    """Convert dot-bracket notation to list of base pairs.

    Uses the canonical Struct2Seq/Arnie-compatible extended notation, including
    ``()[]{}<>`` and lowercase-open/uppercase-close letter pairs.

    Args:
        structure: Dot-bracket structure string

    Returns:
        List of (i, j) base pair tuples where i < j
    """
    _, pairs, _ = parse_dotbracket(structure)
    return [(left, right) for left, right, _layer in pairs]


# Structural Unit Extraction (for structure-aware masking)


@dataclass
class StructuralUnit:
    """A contiguous structural element in an RNA secondary structure."""

    unit_type: Literal[
        "stem",
        "hairpin_loop",
        "internal_loop",
        "bulge",
        "multi_loop",
        "dangling",
        "pseudoknot_loop",
    ]
    positions: List[int] = field(default_factory=list)
    bracket_layer: int = 1
    crossing_group: Optional[int] = None


def _find_crossing_groups(
    stems: List["StructuralUnit"],
) -> None:
    """Detect crossing stems and assign crossing_group IDs in-place.

    Two stems cross if any pair (a1,a2) from stem A and (b1,b2) from stem B
    satisfy a1 < b1 < a2 < b2 (interleaved position ranges). Uses union-find
    to build connected components so that transitive crossings are grouped.
    """
    n = len(stems)
    if n <= 1:
        return

    # Union-find
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    # Pre-compute (min_5prime, max_3prime) range for each stem
    ranges = []
    for s in stems:
        ranges.append((min(s.positions), max(s.positions)))

    # Check all pairs for crossing
    for i in range(n):
        for j in range(i + 1, n):
            # Stems from same bracket layer cannot cross (nested by definition)
            if stems[i].bracket_layer == stems[j].bracket_layer:
                continue
            min_i, max_i = ranges[i]
            min_j, max_j = ranges[j]
            # Crossing: ranges overlap but neither contains the other
            if min_i < min_j < max_i < max_j or min_j < min_i < max_j < max_i:
                union(i, j)

    # Assign crossing_group IDs (only for stems that actually cross)
    root_to_group: Dict[int, int] = {}
    group_counter = 0
    for i in range(n):
        root = find(i)
        if root not in root_to_group:
            root_to_group[root] = group_counter
            group_counter += 1

    # Only assign crossing_group if the component has >1 stem
    component_sizes: Dict[int, int] = defaultdict(int)
    for i in range(n):
        component_sizes[find(i)] += 1

    for i in range(n):
        root = find(i)
        if component_sizes[root] > 1:
            stems[i].crossing_group = root_to_group[root]
        # else: stays None (no crossing partner)


def extract_structural_units(dot_bracket: str) -> List[StructuralUnit]:
    """Extract structural units from a dot-bracket string.

    Decomposes the structure into stems, hairpin loops, internal loops,
    bulges, multi-loops, pseudoknot loops, and dangling ends. Each nucleotide
    belongs to exactly one unit.

    Handles standard and pseudoknot notation: ``()``, ``[]``, ``{}``, ``<>``.
    Stems are tagged with their bracket layer, and crossing stems are linked
    via ``crossing_group`` IDs.

    Algorithm:
        1. Build a pair table with bracket layer info via :func:``parse_dbn_multi``.
        2. Identify stems as runs of consecutive nested base pairs within the
           same bracket layer.
        3. Detect crossing stem pairs and assign crossing group IDs.
        4. Classify unpaired regions by their structural context:
           - Hairpin loop: enclosed by a single base pair, no branching.
           - Internal loop / bulge: between two consecutive stems.
           - Multi-loop: at a junction of 3+ stems.
           - Pseudoknot loop: between positions from different bracket layers.
           - Dangling: 5' or 3' unpaired ends.

    Args:
        dot_bracket: Dot-bracket structure string.

    Returns:
        List of :class:``StructuralUnit``, covering every position exactly
        once.
    """
    n = len(dot_bracket)
    if n == 0:
        return []

    # 1. Build pair table with layer info
    pair_map, pairs_with_layer, _ = parse_dbn_multi(dot_bracket)
    pair_table = pair_map  # pair_table[i] = j or -1

    # Build layer lookup: position -> bracket layer (for paired positions)
    pos_layer: Dict[int, int] = {}
    for i, j, layer in pairs_with_layer:
        pos_layer[i] = layer
        pos_layer[j] = layer

    # Sort pairs for stem extraction: (min_pos, max_pos, layer)
    sorted_pairs = sorted((min(i, j), max(i, j), layer) for i, j, layer in pairs_with_layer)

    assigned = [False] * n
    units: List[StructuralUnit] = []

    # 2. Extract stems (consecutive nested base pairs within same layer)
    visited_pairs: set = set()
    for i, j, layer in sorted_pairs:
        if (i, j) in visited_pairs:
            continue
        # Walk consecutive nested pairs: (i,j), (i+1,j-1), ...
        # Only extend if next pair exists, is in the same layer, and is nested
        stem_positions: List[int] = []
        ci, cj = i, j
        while (
            ci < cj
            and pair_table[ci] == cj
            and (ci, cj) not in visited_pairs
            and pos_layer.get(ci, -1) == layer
        ):
            stem_positions.append(ci)
            stem_positions.append(cj)
            visited_pairs.add((ci, cj))
            ci += 1
            cj -= 1
        if stem_positions:
            unit = StructuralUnit(
                unit_type="stem",
                positions=stem_positions,
                bracket_layer=layer,
            )
            units.append(unit)
            for p in stem_positions:
                assigned[p] = True

    # 3. Detect crossing stems and assign crossing group IDs
    stem_units = [u for u in units if u.unit_type == "stem"]
    _find_crossing_groups(stem_units)

    # Build set of positions belonging to any crossing group (for loop classification)
    crossing_positions: set = set()
    for u in stem_units:
        if u.crossing_group is not None:
            crossing_positions.update(u.positions)

    # 4. Classify unpaired regions
    def _classify_unpaired_run(start: int, end: int) -> str:
        """Classify a contiguous run of unpaired positions [start, end)."""
        # Check if at sequence boundary (dangling)
        if start == 0 or end == n:
            if start == 0 and (end >= n or pair_table[end] == -1):
                return "dangling"
            if end == n and (start <= 0 or pair_table[start - 1] == -1):
                return "dangling"

        # Find the nearest paired positions flanking this run
        left_pair = -1
        for p in range(start - 1, -1, -1):
            if pair_table[p] != -1 and pair_table[p] > start:
                left_pair = p
                break

        right_pair = -1
        for p in range(end, n):
            if pair_table[p] != -1 and pair_table[p] < start:
                right_pair = p
                break

        if left_pair == -1 and right_pair == -1:
            return "dangling"

        # Pseudoknot loop check: if flanking paired positions are from
        # different bracket layers, this is a pseudoknot loop
        if left_pair != -1 and right_pair != -1:
            left_layer = pos_layer.get(left_pair, 0)
            right_layer = pos_layer.get(right_pair, 0)
            if left_layer != right_layer:
                return "pseudoknot_loop"

        # Standard classification for nested structures
        if left_pair != -1 and right_pair != -1:
            enclosing_j = pair_table[left_pair]
            # Count stems between left_pair and enclosing_j
            # Only count branches whose partner is within the enclosing range
            branches = 0
            has_escaping_branch = False
            p = left_pair + 1
            while p < enclosing_j:
                if pair_table[p] != -1 and pair_table[p] > p:
                    if pair_table[p] <= enclosing_j:
                        branches += 1
                    else:
                        # Branch partner escapes enclosing range — PK junction
                        has_escaping_branch = True
                    p = pair_table[p] + 1
                else:
                    p += 1

            # If any branch escapes the enclosing range, this is a PK junction
            if has_escaping_branch:
                return "pseudoknot_loop"

            if branches == 0:
                return "hairpin_loop"
            elif branches == 1:
                # Check if one side has zero unpaired positions → bulge
                inner_start = inner_end = -1
                for p in range(left_pair + 1, enclosing_j):
                    if pair_table[p] != -1 and pair_table[p] > p:
                        inner_start = p
                        inner_end = pair_table[p]
                        break
                if inner_start != -1:
                    left_gap = inner_start - left_pair - 1
                    right_gap = enclosing_j - inner_end - 1
                    if left_gap == 0 or right_gap == 0:
                        return "bulge"
                return "internal_loop"
            else:
                return "multi_loop"

        return "dangling"

    # Collect unpaired runs
    i = 0
    while i < n:
        if not assigned[i]:
            run_start = i
            while i < n and not assigned[i]:
                i += 1
            run_end = i
            positions = list(range(run_start, run_end))
            utype = _classify_unpaired_run(run_start, run_end)
            units.append(StructuralUnit(unit_type=utype, positions=positions))
            for p in positions:
                assigned[p] = True
        else:
            i += 1

    return units


# Secondary structure prediction (placeholder for ViennaRNA integration)


def predict_structure(sequence: str, method: str = "ribonanza", device: str = "cuda") -> str:
    """Predict RNA secondary structure from sequence.

    Only 'ribonanza' is supported as the accepted folding engine.
    - 'ribonanza': Neural BPP predictor (RibonanzaNet-SS)
      - Predicts base-pair probability matrix, extracts structure via Hungarian algorithm
      - Requires RibonanzaNet-SS.pt weights at the configured STRUCT2SEQ_DIR path
      - GPU-accelerated. ``device`` controls which device the model runs on

    Args:
        sequence: RNA sequence string (A, C, G, U)
        method: Prediction method (only 'ribonanza' is accepted)
        device: Device to run RibonanzaNet on ('cuda' or 'cpu')

    Returns:
        Predicted dot-bracket structure

    Raises:
        ValueError: If method is unsupported
        RuntimeError: If RibonanzaNet weights are not found or prediction fails
    """
    # [DISABLED — eternafold branch removed; RibonanzaNet is the only accepted engine]
    # if method == "eternafold":
    #     ...

    # [DISABLED — vienna branch removed; RibonanzaNet is the only accepted engine]
    # elif method == "vienna":
    #     ...

    if method == "ribonanza":
        if not RIBONANZA_AVAILABLE:
            tried = " (tried: " + ", ".join(str(p) for p in _RIBONANZA_SS_WEIGHTS_CANDIDATES) + ")"
            raise RuntimeError(
                "RibonanzaNet weights not found.\n"
                f"  Config:  {_RIBONANZA_CONFIG}\n"
                f"  Weights: set RIBONANZA_SS_WEIGHTS or place RibonanzaNet-SS.pt in Struct2SeQ or gRNAde checkpoints/tools"  # noqa: E501
                f"{tried}"
            )
        global _hungarian
        try:
            if _hungarian is None:
                from arnie.pk_predictors import _hungarian as _h

                _hungarian = _h

            model = _get_ribonanza_model(device=device)
            tokens = {"A": 0, "C": 1, "G": 2, "U": 3}
            ids = [tokens.get(c, 0) for c in sequence.upper()]
            src = torch.tensor([ids], dtype=torch.long).to(next(model.parameters()).device)

            with (
                torch.no_grad(),
                torch.autocast(
                    device_type="cuda" if str(device).startswith("cuda") else "cpu", enabled=False
                ),
            ):
                bpp = model(src).float().sigmoid().cpu().numpy()[0]  # (L, L)

            # Mask near-diagonal (positions within distance 3 cannot base-pair)
            L = bpp.shape[0]
            for i in range(L):
                for j in range(max(0, i - 3), min(L, i + 4)):
                    bpp[i, j] = 0.0

            structure, _ = _hungarian(bpp, theta=0.5, min_len_helix=1)
            return structure

        except Exception as e:
            raise RuntimeError(
                f"RibonanzaNet prediction failed: {e}. "
                "Ensure arnie is installed and ARNIEFILE is set."
            ) from e

    else:
        raise ValueError(f"Unsupported method: {method!r}. Only 'ribonanza' is accepted.")


def predict_structures_mixed_batch(
    sequences: List[str],
    seq_lens: Optional[List[int]] = None,
    device: str = "cuda",
    fold_batch_size: int = 0,
    allow_fallback: bool = True,
) -> List[str]:
    """Fold mixed-length sequences without changing their RNSS inputs.

    RibonanzaNet does not expose a padding-safe batch API through the accepted
    checkpoint wrapper.  Appending synthetic ``A`` tokens and slicing the BPP
    matrix afterwards is not equivalent to folding the original sequence: the
    extra tokens already changed the transformer's real-position embeddings.
    Therefore sequences are grouped by their exact length, folded in bounded
    same-length batches, and restored to caller order.

    Args:
        sequences: List of RNA sequence strings, possibly different lengths.
        seq_lens: Optional explicit list of sequence lengths (else inferred).
        device: Device to run RibonanzaNet on.
        fold_batch_size: As in predict_structures_batch (auto if 0).
        allow_fallback: If false, any batched RNSS failure raises instead of
            changing execution mode to singleton folding.

    Returns:
        List of dot-bracket structure strings, each of length seq_lens[i].
    """
    if not sequences:
        return []
    assert RIBONANZA_AVAILABLE, (
        "RibonanzaNet weights not found. Config: "
        f"{_RIBONANZA_CONFIG}; set RIBONANZA_SS_WEIGHTS or place weights in "
        "Struct2SeQ/gRNAde paths."
    )
    if seq_lens is None:
        seq_lens = [len(s) for s in sequences]
    if len(seq_lens) != len(sequences):
        raise ValueError("seq_lens must match len(sequences)")
    if any(int(length) != len(sequence) for sequence, length in zip(sequences, seq_lens)):
        raise ValueError("Each seq_lens entry must equal the corresponding sequence length")

    try:
        groups: dict[int, list[tuple[int, str]]] = defaultdict(list)
        for index, (sequence, length) in enumerate(zip(sequences, seq_lens)):
            groups[int(length)].append((index, sequence))

        results: List[Optional[str]] = [None] * len(sequences)
        for items in groups.values():
            group_sequences = [sequence for _index, sequence in items]
            group_structures = predict_structures_batch(
                group_sequences,
                device=device,
                fold_batch_size=fold_batch_size,
                allow_fallback=False,
            )
            if len(group_structures) != len(items):
                raise RuntimeError("RibonanzaNet returned the wrong number of structures")
            for (original_index, _sequence), structure in zip(items, group_structures):
                results[original_index] = structure

        if any(structure is None for structure in results):
            raise RuntimeError("RibonanzaNet did not return every requested structure")
        return [structure for structure in results if structure is not None]

    except Exception as e:
        torch.cuda.empty_cache()
        if not allow_fallback:
            raise RuntimeError(
                "Strict mixed-length RibonanzaNet prediction failed; "
                "singleton fallback is disabled"
            ) from e
        warnings.warn(
            f"Length-grouped RibonanzaNet prediction failed ({e}); falling back "
            "to singleton folding."
        )
        return [
            predict_structure(sequence, method="ribonanza", device=device) for sequence in sequences
        ]


def predict_structures_batch(
    sequences: List[str],
    device: str = "cuda",
    fold_batch_size: int = 0,
    allow_fallback: bool = True,
    return_bpp: bool = False,
):
    """Predict structures for a batch of same-length sequences in one GPU forward pass.

    All sequences must have the same length (guaranteed when folding candidates for
    a single target structure). Falls back to per-sequence predict_structure() on error.
    Uses arnie._hungarian for pseudoknot-aware BPP extraction, matching single-sequence path.

    Args:
        sequences: List of RNA sequence strings (same length)
        device: Device to run RibonanzaNet on ('cuda' or 'cpu')
        fold_batch_size: RibonanzaNet mini-batch size.
            0 (default) = auto-compute from free GPU memory (85% of available,
            empirical constant 2659 B/L² from RibonanzaNet profiling).
            N > 0 = use exactly N sequences per forward pass.
        allow_fallback: If true, retry failures through the singleton
            RibonanzaNet path. AlphaRNA replay sets this false because a
            memory-dependent batch-to-singleton switch changes label numerics.

    Returns:
        List of dot-bracket structure strings (same length as input)
    """
    global _hungarian
    if not sequences:
        return []
    sequence_length = len(sequences[0])
    if any(len(sequence) != sequence_length for sequence in sequences):
        raise ValueError("predict_structures_batch requires equal-length sequences")
    assert RIBONANZA_AVAILABLE, (
        "RibonanzaNet weights not found. Config: "
        f"{_RIBONANZA_CONFIG}; set RIBONANZA_SS_WEIGHTS or place weights in Struct2SeQ/gRNAde paths."  # noqa: E501
    )
    try:
        if _hungarian is None:
            from arnie.pk_predictors import _hungarian as _h

            _hungarian = _h

        model = _get_ribonanza_model(device=device)
        model_device = next(model.parameters()).device
        tokens = {"A": 0, "C": 1, "G": 2, "U": 3}

        # Auto fold_batch_size: empirical constant from RibonanzaNet profiling.
        # Observed: B=23, L=787 tried 54.34 GiB → actual ≈ 4095 bytes/L².
        # Use 4500 with 0.70 safety to stay clear of OOM on A40 (44 GiB).
        L = len(sequences[0])
        if fold_batch_size <= 0:
            _BYTES_PER_L2 = 4500
            _SAFETY = 0.70  # leave 30% headroom for fragmentation/overhead
            try:
                device_idx = torch.device(device).index if "cuda" in device else 0
                free_bytes, _ = torch.cuda.mem_get_info(device_idx or 0)
                target = int(free_bytes * _SAFETY)
            except Exception:
                target = int(65 * (1024**3) * _SAFETY)  # fallback: assume 65 GB free
            fold_batch_size = max(1, min(len(sequences), int(target / (L * L * _BYTES_PER_L2))))
            print(
                f"  [fold] L={L}, free_gpu={target/1e9:.1f} GB target, "
                f"fold_batch_size={fold_batch_size}"
            )

        all_bpps = []
        for i in range(0, len(sequences), fold_batch_size):
            chunk = sequences[i : i + fold_batch_size]
            batch_ids = [[tokens.get(c, 0) for c in seq.upper()] for seq in chunk]
            src = torch.tensor(batch_ids, dtype=torch.long).to(model_device)
            with (
                torch.no_grad(),
                torch.autocast(
                    device_type="cuda" if str(device).startswith("cuda") else "cpu", enabled=False
                ),
            ):
                bpp_chunk = model(src).float().sigmoid().cpu().numpy()
            all_bpps.append(bpp_chunk)
        bpp_batch = np.concatenate(all_bpps, axis=0)  # [B, L, L]

        # Mask near-diagonal (distance <= 3 cannot base-pair) — vectorised over batch
        L = bpp_batch.shape[1]
        diag_mask = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :]) <= 3
        bpp_batch[:, diag_mask] = 0.0

        # arnie's _hungarian writes 1 - column_sum onto the diagonal of the
        # array it is given (add_p_unpaired), in place, so the matrix that
        # survives decoding is no longer the pair-score matrix. Snapshot first
        # when the caller asked for it; decoding still receives the array it
        # expects to mutate, so structures are unchanged.
        pristine_bpps = [np.array(bpp, copy=True) for bpp in bpp_batch] if return_bpp else None

        # Parallelise Hungarian matching across CPU cores — _hungarian releases
        # the GIL (pure numpy/scipy), so threads overlap with each other and
        # with the next GPU operation.
        from concurrent.futures import ThreadPoolExecutor

        def _run_hungarian(bpp):
            structure, _ = _hungarian(bpp, theta=0.5, min_len_helix=1)
            return structure

        # Respect SLURM CPU allocation; fall back to os.cpu_count() outside SLURM.
        _slurm_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", 0))
        _available_cpus = _slurm_cpus if _slurm_cpus > 0 else (os.cpu_count() or 4)
        n_workers = min(len(bpp_batch), _available_cpus)
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            structures = list(pool.map(_run_hungarian, bpp_batch))
        # The pair-score matrix is otherwise discarded here. Constraint margins
        # are defined on it, not on the decoded string, so expose it on request.
        if return_bpp:
            return structures, pristine_bpps
        return structures

    except Exception as e:
        torch.cuda.empty_cache()
        if not allow_fallback:
            raise RuntimeError(
                "Strict batched RibonanzaNet prediction failed; singleton fallback is disabled"
            ) from e
        if return_bpp:
            # The per-sequence fallback cannot produce the matrix. A margin
            # computed without it would be silently wrong, so fail loudly.
            raise RuntimeError(
                "Batched RibonanzaNet prediction failed and return_bpp leaves no valid fallback"
            ) from e
        warnings.warn(f"Batch RibonanzaNet prediction failed ({e}); falling back to per-sequence.")
        return [predict_structure(seq, method="ribonanza", device=device) for seq in sequences]


# Evaluation metrics


def calculate_structure_accuracy(
    pred_structure: str,
    true_structure: str,
) -> Dict[str, float]:
    """Calculate structure prediction accuracy metrics.

    Computes:
    - Precision: TP / (TP + FP)
    - Recall: TP / (TP + FN)
    - F1 score: 2 * (Precision * Recall) / (Precision + Recall)

    Args:
        pred_structure: Predicted dot-bracket structure
        true_structure: Ground truth dot-bracket structure

    Returns:
        Dictionary with precision, recall, and F1 scores
    """
    pred_pairs = set(dot_bracket_to_pairs(pred_structure))
    true_pairs = set(dot_bracket_to_pairs(true_structure))

    if len(true_pairs) == 0 and len(pred_pairs) == 0:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}

    if len(pred_pairs) == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    tp = len(pred_pairs & true_pairs)
    fp = len(pred_pairs - true_pairs)
    fn = len(true_pairs - pred_pairs)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def calculate_jaccard_index(pred_structure: str, target_structure: str) -> float:
    """Calculate Jaccard Index between predicted and target base pairs.

    Jaccard Index = |pred ∩ target| / |pred ∪ target|

    This is a primary headline metric for RNA inverse design evaluation,
    measuring the overlap between predicted and target secondary structures.

    Args:
        pred_structure: Predicted dot-bracket structure
        target_structure: Target dot-bracket structure

    Returns:
        Jaccard index in range [0, 1].
        Returns 1.0 if both structures have no base pairs (perfect match for unpaired).
    """
    pred_pairs = set(dot_bracket_to_pairs(pred_structure))
    target_pairs = set(dot_bracket_to_pairs(target_structure))

    intersection = len(pred_pairs & target_pairs)
    union = len(pred_pairs | target_pairs)

    if union == 0:
        # Both structures have no base pairs (all unpaired)
        return 1.0

    return intersection / union


def calculate_rna_distance(structure1: str, structure2: str) -> int:
    """Calculate RNA distance between two structures.

    RNA distance is the minimum number of base pair additions/removals
    needed to convert one structure to another.

    **PLACEHOLDER**: For production, consider using ViennaRNA's RNAdistance.

    Args:
        structure1: First dot-bracket structure
        structure2: Second dot-bracket structure

    Returns:
        RNA distance (number of base pair differences)
    """
    pairs1 = set(dot_bracket_to_pairs(structure1))
    pairs2 = set(dot_bracket_to_pairs(structure2))

    # Symmetric difference: pairs in one but not both
    return len(pairs1 ^ pairs2)


def calculate_structure_mcc(pred_structure: str, true_structure: str) -> float:
    """Calculate Matthews Correlation Coefficient for structure prediction.

    MCC is a balanced metric for binary classification that works well with
    imbalanced classes (RNA has more unpaired than paired positions).

    MCC is commonly used to evaluate secondary-structure self-consistency in RNA
    inverse design.

    For each position:
    - TP: paired in both structures
    - TN: unpaired in both structures
    - FP: predicted paired, actually unpaired
    - FN: predicted unpaired, actually paired

    MCC = (TP*TN - FP*FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))

    Args:
        pred_structure: Predicted dot-bracket structure
        true_structure: Ground truth dot-bracket structure

    Returns:
        MCC score in range [-1, 1]:
            +1: perfect prediction
             0: random prediction
            -1: total disagreement
    """
    if len(pred_structure) != len(true_structure):
        raise ValueError("Structures must have same length")

    # Get paired positions
    true_paired = set()
    for i, j in dot_bracket_to_pairs(true_structure):
        true_paired.add(i)
        true_paired.add(j)

    pred_paired = set()
    for i, j in dot_bracket_to_pairs(pred_structure):
        pred_paired.add(i)
        pred_paired.add(j)

    # Calculate confusion matrix elements
    length = len(true_structure)
    tp = 0  # Paired in both
    tn = 0  # Unpaired in both
    fp = 0  # Predicted paired, actually unpaired
    fn = 0  # Predicted unpaired, actually paired

    for i in range(length):
        true_is_paired = i in true_paired
        pred_is_paired = i in pred_paired

        if pred_is_paired and true_is_paired:
            tp += 1
        elif not pred_is_paired and not true_is_paired:
            tn += 1
        elif pred_is_paired and not true_is_paired:
            fp += 1
        else:  # not pred_is_paired and true_is_paired
            fn += 1

    # Calculate MCC
    numerator = (tp * tn) - (fp * fn)
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))

    if denominator == 0:
        # Handle edge cases
        if tp == 0 and fp == 0 and fn == 0:
            # All positions unpaired in both structures
            return 1.0
        else:
            return 0.0

    return numerator / denominator


def calculate_relative_mcc(
    generated_sequence: str,
    native_sequence: str,
    target_structure: str,
    folding_method: str = "eternafold",
) -> Optional[float]:
    """Calculate Relative MCC (MCC normalized to native sequence performance).

    This is a critical diagnostic metric for RNA inverse design. Even if absolute
    MCC is low, relative MCC shows how close the generated sequence is to the
    native sequence's folding performance.

    Formula:
        Relative_MCC = MCC(Generated_Sequence, Target) / MCC(Native_Sequence, Target)

    Interpretation:
        - 0.0-0.5: Model is struggling (generated sequence folds poorly)
        - 0.5-0.9: Model is learning (generated sequence approaches native quality)
        - 0.9-1.0: Model is performing well (generated sequence matches native)
        - > 1.0: Model is outperforming native (rare but possible)

    This metric is essential because:
    1. Absolute MCC can be misleading if the folding engine (e.g., ViennaRNA)
       has a "native gap" (native sequences don't achieve MCC > 0.8)
    2. Relative MCC provides a normalized view: "How good is my design relative
       to nature's design?"
    3. It's a key metric used in training/optimization even if papers report
       absolute MCC in final results

    Args:
        generated_sequence: Sequence generated by the model
        native_sequence: Native (ground truth) sequence from dataset
        target_structure: Target dot-bracket structure
        folding_method: Folding engine to use ('eternafold' or 'vienna')

    Returns:
        Relative MCC score (can be > 1.0 if generated outperforms native).
        Returns None if native MCC is 0 or calculation fails.

    Example:
        >>> native_seq = "AACGUUCG"
        >>> target_struct = "((....))"
        >>> gen_seq = "AACGUUCG"  # Same as native
        >>> rel_mcc = calculate_relative_mcc(gen_seq, native_seq, target_struct)
        >>> print(f"Relative MCC: {rel_mcc:.3f}")  # Should be ~1.0
    """
    try:
        # Predict structures for both sequences
        generated_structure = predict_structure(generated_sequence, method=folding_method)
        native_structure = predict_structure(native_sequence, method=folding_method)

        # Validate lengths
        if len(generated_structure) != len(target_structure):
            warnings.warn(
                f"Generated structure length mismatch: {len(generated_structure)} != {len(target_structure)}",  # noqa: E501
                UserWarning,
                stacklevel=2,
            )
            return None

        if len(native_structure) != len(target_structure):
            warnings.warn(
                f"Native structure length mismatch: {len(native_structure)} != {len(target_structure)}",  # noqa: E501
                UserWarning,
                stacklevel=2,
            )
            return None

        # Calculate MCC for generated sequence
        gen_mcc = calculate_structure_mcc(generated_structure, target_structure)

        # Calculate MCC for native sequence (baseline)
        native_mcc = calculate_structure_mcc(native_structure, target_structure)

        # Handle edge case: if native MCC is 0, relative MCC is undefined
        # This can happen when native sequences genuinely don't fold to target structure
        # (common with structural ambiguity or incomplete target structures)
        # Silently return None - this is expected behavior, not an error
        if abs(native_mcc) < 1e-10:
            return None

        # Calculate relative MCC
        relative_mcc = gen_mcc / native_mcc

        return relative_mcc

    except Exception as e:
        warnings.warn(f"Relative MCC calculation failed: {e}", UserWarning, stacklevel=2)
        return None


def sequence_recovery(pred_seq: str, true_seq: str, structure: str) -> Dict[str, float]:
    """Calculate sequence recovery in different structural contexts.

    Computes recovery rates for:
    - Overall sequence
    - Paired positions
    - Unpaired positions

    Args:
        pred_seq: Predicted sequence
        true_seq: True sequence
        structure: Secondary structure (dot-bracket)

    Returns:
        Dictionary with recovery rates
    """
    if len(pred_seq) != len(true_seq) or len(pred_seq) != len(structure):
        raise ValueError("Sequences and structure must have same length")

    paired_positions = set()
    for i, j in dot_bracket_to_pairs(structure):
        paired_positions.add(i)
        paired_positions.add(j)

    total_match = 0
    paired_match = 0
    unpaired_match = 0
    paired_count = 0
    unpaired_count = 0

    for i, (p, t) in enumerate(zip(pred_seq, true_seq)):
        if p == t:
            total_match += 1
            if i in paired_positions:
                paired_match += 1
            else:
                unpaired_match += 1

        if i in paired_positions:
            paired_count += 1
        else:
            unpaired_count += 1

    return {
        "overall": total_match / len(pred_seq),
        "paired": paired_match / paired_count if paired_count > 0 else 0.0,
        "unpaired": unpaired_match / unpaired_count if unpaired_count > 0 else 0.0,
    }


# Multi-bracket dot-bracket parser (pseudoknot-aware)

import scipy.sparse as sp  # noqa: E402
from scipy.sparse.linalg import eigsh  # noqa: E402


def parse_dbn_multi(
    structure: str,
) -> Tuple[List[int], List[Tuple[int, int, int]], List[bool]]:
    """Parse a multi-bracket dot-bracket notation string.

    Handles the canonical Struct2Seq/Arnie-compatible extended notation:
    ``()[]{}<>`` plus lowercase-open/uppercase-close letter pairs.

    Args:
        structure: Dot-bracket string (e.g., "((..[[..))..]]")

    Returns:
        pair_map: List[int] of length L, partner index or -1 if unpaired.
        pairs: List[(i, j, layer)] with i < j and a one-indexed pair layer.
        paired_indicator: List[bool] of length L, True if paired.
    """
    return parse_dotbracket(structure, warn=True)


# Structure to adjacency (pseudoknot-aware)


def structure_to_adjacency_v2(
    structure: str,
) -> Tuple[torch.Tensor, List[Tuple[int, int, int]]]:
    """Convert secondary structure to graph edge_index (pseudoknot-aware).

    Creates bidirectional edges for backbone and all bracket layers.

    Returns:
        edge_index: [2, num_edges] long tensor (bidirectional).
        pairs: List[(i, j, layer)] from parse_dbn_multi.
    """
    length = len(structure)
    _, pairs, _ = parse_dbn_multi(structure)

    edges = []

    # Backbone edges (bidirectional)
    for i in range(length - 1):
        edges.append((i, i + 1))
        edges.append((i + 1, i))

    # Basepair edges (bidirectional)
    for i, j, _layer in pairs:
        edges.append((i, j))
        edges.append((j, i))

    if len(edges) == 0:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
    else:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()

    return edge_index, pairs


# Laplacian Positional Encoding


def compute_laplacian_pe(
    edge_index: torch.Tensor,
    num_nodes: int,
    k: int = 8,
) -> torch.Tensor:
    """Compute Laplacian Positional Encoding (k smallest non-trivial eigenvectors).

    Args:
        edge_index: [2, E] long tensor (should be undirected/bidirectional).
        num_nodes: Number of nodes in the graph.
        k: Number of eigenvectors to return.

    Returns:
        Tensor of shape [num_nodes, k]. Falls back to zeros on failure.
    """
    if num_nodes < k + 1 or edge_index.size(1) == 0:
        return torch.zeros(num_nodes, k, dtype=torch.float32)

    try:
        # Build sparse adjacency
        row = edge_index[0].numpy()
        col = edge_index[1].numpy()
        data = np.ones(len(row), dtype=np.float64)
        A = sp.csr_matrix((data, (row, col)), shape=(num_nodes, num_nodes))
        # Symmetrize (should already be, but just in case)
        A = (A + A.T) / 2.0
        # Remove self-loops and binarize
        A.setdiag(0)
        A.data = np.ones_like(A.data)
        A.eliminate_zeros()

        # Degree matrix
        deg = np.array(A.sum(axis=1)).flatten()
        D = sp.diags(deg)

        # Unnormalized Laplacian
        L = D - A
        L = L.astype(np.float64)

        # Compute k+1 smallest eigenvalues/vectors
        eigenvalues, eigenvectors = eigsh(L, k=k + 1, which="SM", tol=1e-6)

        # Sort by eigenvalue (ascending)
        idx = np.argsort(eigenvalues)
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        # Skip the trivial constant eigenvector (eigenvalue ≈ 0)
        # Take the next k eigenvectors
        pe = eigenvectors[:, 1 : k + 1]

        # Sign ambiguity: random sign flip per eigenvector (common convention)
        # Use deterministic sign: make the element with largest absolute value positive
        for col_i in range(pe.shape[1]):
            max_idx = np.argmax(np.abs(pe[:, col_i]))
            if pe[max_idx, col_i] < 0:
                pe[:, col_i] = -pe[:, col_i]

        return torch.tensor(pe, dtype=torch.float32)

    except Exception:
        return torch.zeros(num_nodes, k, dtype=torch.float32)


# 2D geometric priors (ablation: structural units, RWSE, topological edges)

# Topological edge features
TOPO_EDGE_FEATURE_DIM = 5
_LONG_RANGE_PAIR_THRESHOLD = 12


def compute_rwse(
    edge_index: torch.Tensor,
    num_nodes: int,
    k: int = 16,
) -> torch.Tensor:
    """Compute the Random-Walk Structural Encoding for the pairing graph.

    Each column t (t=1..k) of the [num_nodes, k] output is the diagonal of P^t,
    where P = D^{-1}A is the row-normalized adjacency. Falls back to zeros on
    degenerate input. Uses only graph connectivity, so it is leakage-safe.
    """
    if num_nodes == 0 or k <= 0:
        return torch.zeros(num_nodes, max(k, 0), dtype=torch.float32)
    if edge_index.numel() == 0:
        return torch.zeros(num_nodes, k, dtype=torch.float32)

    try:
        A = torch.zeros(num_nodes, num_nodes, dtype=torch.float32)
        src = edge_index[0].long()
        dst = edge_index[1].long()
        A[src, dst] = 1.0
        A[dst, src] = 1.0  # symmetrize
        A.fill_diagonal_(0.0)

        deg = A.sum(dim=1)
        deg_inv = torch.where(deg > 0, 1.0 / deg, torch.zeros_like(deg))
        P = deg_inv.unsqueeze(1) * A  # row-normalized transition matrix

        rwse = torch.zeros(num_nodes, k, dtype=torch.float32)
        M = P.clone()
        rwse[:, 0] = torch.diagonal(M)
        for t in range(1, k):
            M = M @ P
            rwse[:, t] = torch.diagonal(M)
        return rwse
    except Exception:
        return torch.zeros(num_nodes, k, dtype=torch.float32)


def topological_edge_features(
    edge_index: torch.Tensor,
    pairs: List[Tuple[int, int, int]],
    structure: str,
) -> torch.Tensor:
    """Topological edge features derived from the dot-bracket only. Layout [E, 5]:
        0: same_stem            — both endpoints in the same stem
        1: stack_adjacency      — base-pair edge in a stem of >= 2 pairs (stacks)
        2: pseudoknot_crossing  — base-pair edge in a crossing stem
        3: long_range_pair      — base-pair edge with |i-j| > threshold
        4: same_loop            — both endpoints in the same non-stem loop unit

    Structure-only — leakage-safe.
    """
    num_edges = edge_index.size(1)
    feats = torch.zeros(num_edges, TOPO_EDGE_FEATURE_DIM, dtype=torch.float32)
    if num_edges == 0:
        return feats

    units = extract_structural_units(structure)
    pos_unit: Dict[int, int] = {}
    unit_type: List[str] = []
    unit_is_crossing: List[bool] = []
    stem_pair_count: List[int] = []
    for ui, u in enumerate(units):
        unit_type.append(u.unit_type)
        unit_is_crossing.append(u.crossing_group is not None)
        stem_pair_count.append(len(u.positions) // 2 if u.unit_type == "stem" else 0)
        for p in u.positions:
            pos_unit[p] = ui

    bp_set = {(min(i, j), max(i, j)) for i, j, _ in pairs}

    for e in range(num_edges):
        i = int(edge_index[0, e].item())
        j = int(edge_index[1, e].item())
        ui = pos_unit.get(i, -1)
        uj = pos_unit.get(j, -1)
        same_unit = ui == uj and ui != -1
        ui_type = unit_type[ui] if ui != -1 else None

        if same_unit and ui_type == "stem":
            feats[e, 0] = 1.0  # same_stem
        if (min(i, j), max(i, j)) in bp_set:
            if same_unit and ui_type == "stem":
                if stem_pair_count[ui] >= 2:
                    feats[e, 1] = 1.0  # stack adjacency
                if unit_is_crossing[ui]:
                    feats[e, 2] = 1.0  # pseudoknot crossing
            if abs(i - j) > _LONG_RANGE_PAIR_THRESHOLD:
                feats[e, 3] = 1.0  # long-range pair
        elif same_unit and ui_type != "stem":
            feats[e, 4] = 1.0  # same loop

    return feats


# Geometric scalar node features
GEOMETRIC_SCALAR_FEATURE_DIM = 5
_NESTING_DEPTH_NORM = 8.0
_JUNCTION_DEGREE_NORM = 5.0


def _bfs_distances(adj: List[List[int]], src: int, num_nodes: int) -> List[int]:
    """Single-source BFS distances on an adjacency list (unreached = -1)."""
    dist = [-1] * num_nodes
    dist[src] = 0
    queue = [src]
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        for v in adj[u]:
            if dist[v] < 0:
                dist[v] = dist[u] + 1
                queue.append(v)
    return dist


def geometric_scalar_node_features(structure: str) -> torch.Tensor:
    """Per-nucleotide geometric scalars derived from the dot-bracket only.

    Layout [L, 5] (all bounded to ~[0, 1], structure-only -> leakage-safe):
        0: loop_size       — size of the containing loop unit / L (0 for stem)
        1: stem_length     — size of the containing stem unit / L (0 for loop)
        2: nesting_depth   — # enclosing base pairs, min(depth/8, 1)
        3: junction_degree — for a loop nucleotide, (branches+1) of the loop's
                             closing pair, min(order/5, 1): 1=hairpin,
                             2=internal/bulge, >=3=multiloop. 0 for stems
        4: dist_to_end     — graph-distance to the nearest terminus on the
                             pairing graph / L
    """
    length = len(structure)
    feats = torch.zeros(length, GEOMETRIC_SCALAR_FEATURE_DIM, dtype=torch.float32)
    if length == 0:
        return feats

    pair_map, pairs, _ = parse_dbn_multi(structure)
    spans = [(min(i, j), max(i, j)) for i, j, _ in pairs]

    # 0/1: containing-unit size (loop vs stem), as a fraction of L
    for unit in extract_structural_units(structure):
        size_frac = len(unit.positions) / length
        col = 1 if unit.unit_type == "stem" else 0
        for p in unit.positions:
            if 0 <= p < length:
                feats[p, col] = size_frac

    # 2: nesting depth via difference array (# spans strictly containing p)
    diff = [0] * (length + 1)
    for a, b in spans:
        if a + 1 <= b - 1:
            diff[a + 1] += 1
            diff[b] -= 1
    run = 0
    for p in range(length):
        run += diff[p]
        feats[p, 2] = min(run / _NESTING_DEPTH_NORM, 1.0)

    # 3: junction degree — each unpaired nucleotide is assigned by its innermost
    # enclosing pair (outer pairs skip over nested spans, so no double-assignment)
    for a, b in spans:
        branches = 0
        loop_positions: List[int] = []
        k = a + 1
        while k < b:
            partner = pair_map[k]
            if partner != -1 and partner > k and partner < b:
                branches += 1
                k = partner + 1
            else:
                loop_positions.append(k)
                k += 1
        order = branches + 1
        for p in loop_positions:
            if pair_map[p] == -1:
                feats[p, 3] = min(order / _JUNCTION_DEGREE_NORM, 1.0)

    # 4: graph-distance to the nearest terminus (BFS on backbone + base-pair edges)
    if length > 1:
        adj: List[List[int]] = [[] for _ in range(length)]
        for i in range(length - 1):
            adj[i].append(i + 1)
            adj[i + 1].append(i)
        for a, b in spans:
            adj[a].append(b)
            adj[b].append(a)
        d0 = _bfs_distances(adj, 0, length)
        dl = _bfs_distances(adj, length - 1, length)
        for p in range(length):
            d_a = d0[p] if d0[p] >= 0 else length
            d_b = dl[p] if dl[p] >= 0 else length
            feats[p, 4] = min(d_a, d_b) / length

    return feats


# Secondary-structure feature spec v2 (candidate additions to `union`)
#   Arm 1 — directional positional node features (feature-v2.md §3)
#   Arm 2 — fine energetic-size node features       (feature-v2.md §4)
#   Arm 3 — structural stacking / coaxial edges     (feature-v2.md §5)
# All derived ONLY from the secondary structure (dot-bracket / pair graph) — no
# sequence, no folding energies — so every feature is available at inference time
# and lands in the struct channel x[:, 5:] (leakage-safe, like the other structure-only features).
# Shared preprocessing (pair table, stem + loop decomposition) is defined here and
# reused by Arms 2 and 3. The pair table itself is parse_dbn_multi() above.


def _stems_from_pairmap(pair_map: List[int], length: int) -> List[List[Tuple[int, int]]]:
    """Helix / stem decomposition, 0-indexed.

    A stem is a maximal run of stacked pairs (i, j), (i+1, j-1), ... Start a new
    stem only at the OUTER end of a helix — a pair whose outward neighbour
    (i-1, j+1) is not also a pair — then walk inward while still stacked.

    Returns a list of chains, where each chain is [(a, b), ...] with chain[0] the
    outer (terminal) pair. Both nucleotides of a pair share the stem.
    """
    result: List[List[Tuple[int, int]]] = []
    for i in range(length):
        j = pair_map[i]
        if j > i:  # i is the 5' side of a pair
            outer_is_pair = i - 1 >= 0 and j + 1 < length and pair_map[i - 1] == j + 1
            if not outer_is_pair:  # outer boundary of a helix
                chain: List[Tuple[int, int]] = []
                a, b = i, j
                while a < b and pair_map[a] == b:  # walk inward while stacked
                    chain.append((a, b))
                    a += 1
                    b -= 1
                result.append(chain)
    return result


def _loop_closed_by(i: int, j: int, pair_map: List[int]) -> Tuple[List[Tuple[int, int]], List[int]]:
    """Region enclosed by pair (i, j), one level in, 0-indexed.

    Returns (enclosed, unpaired): the directly-enclosed pairs (each nested helix is
    jumped over) and the unpaired bases between them. Use i=-1, j=length for the
    EXTERNAL loop (virtual closing pair).

    Pseudoknot-robust: a base whose partner falls outside (k, j) is a crossing
    partner for this loop and is counted as single-stranded here (so the walk
    terminates and loop-typing degrades gracefully instead of mis-nesting).
    """
    enclosed: List[Tuple[int, int]] = []
    unpaired: List[int] = []
    k = i + 1
    while k < j:
        l = pair_map[k]
        if l > k and l < j:  # properly nested pair inside this loop
            enclosed.append((k, l))
            k = l + 1
        else:  # unpaired, or a crossing partner outside this loop
            unpaired.append(k)
            k += 1
    return enclosed, unpaired


# Arm 1 — directional positional node features (feature-v2.md §3)

# Arm 2 — fine energetic-size node features (feature-v2.md §4)

ENERGETIC_SIZE_FEATURE_DIM = 16
_ENERGETIC_SIZE_CAP = 30.0  # log1p clip cap for local-size quantities (§6)
_MULTILOOP_DEGREE_NORM = 6.0  # clip-scale cap for branch degree


def _norm_size(x: float, cap: float = _ENERGETIC_SIZE_CAP) -> float:
    """Compute the log1p clip-scaled value for a local size quantity (loop/helix sizes, asymmetry).

    Local sizes do NOT scale with sequence length, so they must not be divided by
    N. log1p(x)/log1p(cap) compresses the long tail into [0, 1].
    """
    return float(min(np.log1p(max(x, 0.0)) / np.log1p(cap), 1.0))


def energetic_size_node_features(structure: str) -> torch.Tensor:
    """Compute loop and helix size features used by the nearest-neighbour (Turner) energy model.

    Covers sizes, asymmetry, helix length, tetraloops, and lonely pairs, which
    determine which sequences can fold. This complements the structural units from
    ``extract_structural_units``, which type each element but do not carry these
    magnitudes.

    Layout [L, 16] (structure-only -> leakage-safe). Conditional features pair with
    an "applies here" mask bit so a true 0 is distinguishable from "not applicable":
        0-2: hairpin size class one-hot {<=3 (triloop), 4 (tetraloop), >=5 (larger)}
        3:   is_hairpin mask
        4:   internal-loop 5' side size (log1p-normed)
        5:   internal-loop 3' side size (log1p-normed)
        6:   internal-loop asymmetry |five - three| (log1p-normed)
        7:   is_internal mask
        8:   bulge size (log1p-normed)
        9:   is_bulge mask
        10:  multiloop degree (branches+1, clip-scaled)
        11:  multiloop unpaired count (log1p-normed)
        12:  is_multiloop mask
        13:  helix length (log1p-normed)          [both nucleotides of every pair]
        14:  position within helix k/(L-1)         [both nucleotides of every pair]
        15:  lonely-pair flag (helix length == 1)  [both nucleotides of every pair]
    """
    length = len(structure)
    feats = torch.zeros(length, ENERGETIC_SIZE_FEATURE_DIM, dtype=torch.float32)
    if length == 0:
        return feats

    pair_map, _, _ = parse_dbn_multi(structure)

    # Helix features on paired bases (cols 13-15) from the stem decomposition.
    for chain in _stems_from_pairmap(pair_map, length):
        stem_len = len(chain)
        hl = _norm_size(stem_len)
        lonely = 1.0 if stem_len == 1 else 0.0
        for k, (a, b) in enumerate(chain):
            pos_in_helix = k / (stem_len - 1) if stem_len > 1 else 0.0
            for p in (a, b):
                if 0 <= p < length:
                    feats[p, 13] = hl
                    feats[p, 14] = pos_in_helix
                    feats[p, 15] = lonely

    # Loop features on unpaired bases (cols 0-12). Every base pair closes one loop
    # one level in; classify by the number of directly-enclosed helices m.
    for i in range(length):
        j = pair_map[i]
        if j <= i:
            continue
        enclosed, unpaired = _loop_closed_by(i, j, pair_map)
        m = len(enclosed)
        if m == 0:  # hairpin loop
            size = j - i - 1
            bin_ = 0 if size <= 3 else (1 if size == 4 else 2)
            for p in unpaired:
                feats[p, bin_] = 1.0
                feats[p, 3] = 1.0
        elif m == 1:  # stack / bulge / internal loop
            k, l = enclosed[0]
            five = k - i - 1
            three = j - l - 1
            if five == 0 and three == 0:
                continue  # stacked pair (helix interior); no loop feature
            if five == 0 or three == 0:  # bulge
                bulge = _norm_size(max(five, three))
                for p in unpaired:
                    feats[p, 8] = bulge
                    feats[p, 9] = 1.0
            else:  # internal loop
                fv = _norm_size(five)
                tv = _norm_size(three)
                asym = _norm_size(abs(five - three))
                for p in unpaired:
                    feats[p, 4] = fv
                    feats[p, 5] = tv
                    feats[p, 6] = asym
                    feats[p, 7] = 1.0
        else:  # multiloop (multibranch)
            deg = min((m + 1) / _MULTILOOP_DEGREE_NORM, 1.0)
            unpaired_count = _norm_size(len(unpaired))
            for p in unpaired:
                feats[p, 10] = deg
                feats[p, 11] = unpaired_count
                feats[p, 12] = 1.0

    return feats


# Arm 3 — structural stacking / coaxial edges (feature-v2.md §5)

# New node features (v2)

# Default distance bucket boundaries
DEFAULT_DISTANCE_BOUNDARIES = [1, 2, 4, 8, 16, 32, 64, 128, 256]


def create_node_features_v2(
    structure: str,
    sequence: Optional[str] = None,
    mask: Optional[torch.Tensor] = None,
    lap_pe: Optional[torch.Tensor] = None,
    concat_lap_pe: bool = True,
    include_scalar_pos: bool = True,
    rwse: Optional[torch.Tensor] = None,
    add_geometric_scalars: bool = False,
    add_energetic_sizes: bool = False,
    element_type_onehot: Optional[torch.Tensor] = None,
    stem_position: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Create v2 node features for RNA graph.

    Feature layout [6/7 + k + optional dims]:
        0-4: Masked nucleotide one-hot [A, C, G, U, MASK] (5 dims)
        5:   Paired indicator (1.0 if paired, 0.0 if unpaired)
        6:   Optional positional scalar i/(L-1), 0.0 for L==1
        7+:  LapPE/RWSE block (k dims, if concat_lap_pe)
        +:   Optional element type one-hot [L, 6] (stem/hairpin/interior/multiloop/external/pseudo)
        +:   Optional stem position [L, 1] (1.0 = terminal pair, 0.0 = interior or unpaired)

    Ablation add-ons (all appended after dim 5, so they stay in the struct
    channel ``x[:, 5:]`` and never leak nucleotide identity):
        - rwse: append a precomputed [L, k] random-walk structural encoding block.
        - add_geometric_scalars: append the geometric scalar features (+5) from
          ``geometric_scalar_node_features``.
        - add_energetic_sizes: append the energetic-size features
          (+ENERGETIC_SIZE_FEATURE_DIM) from ``energetic_size_node_features``.

    Masking:
        - If mask is None: all positions get MASK token [0,0,0,0,1]
        - If mask is provided: True positions get MASK, False get true one-hot

    Args:
        structure: Dot-bracket structure string.
        sequence: RNA sequence string (needed for unmasked positions).
        mask: Boolean tensor [L], True = masked. If None, all masked.
        lap_pe: Laplacian PE tensor [L, k]. Optional.
        concat_lap_pe: Whether to concatenate LapPE to node features.
        include_scalar_pos: Whether to include the scalar 5'->3' position feature.
        element_type_onehot: Optional [L, 6] precomputed element type one-hot.
        stem_position: Optional [L, 1] precomputed terminal-stem-pair indicator.

    Returns:
        node_features: [L, D] tensor.
        y: [L] long tensor of original token indices (A=0, C=1, G=2, U=3).
    """
    length = len(structure)
    _, _, paired_indicator = parse_dbn_multi(structure)

    # Original token indices (target)
    if sequence is not None:
        y = torch.tensor([NUC_TO_IDX.get(c.upper(), 0) for c in sequence], dtype=torch.long)
    else:
        y = torch.zeros(length, dtype=torch.long)

    # Build nucleotide one-hot (5 dims: A, C, G, U, MASK)
    nuc_onehot = torch.zeros(length, 5, dtype=torch.float32)
    if mask is None:
        # All masked
        nuc_onehot[:, 4] = 1.0
    else:
        for i in range(length):
            if mask[i]:
                nuc_onehot[i, 4] = 1.0  # MASK token
            else:
                nuc_onehot[i, y[i].item()] = 1.0  # true nucleotide

    # Paired indicator (1 dim)
    paired = torch.tensor(
        [1.0 if p else 0.0 for p in paired_indicator], dtype=torch.float32
    ).unsqueeze(1)

    # Positional scalar (1 dim)
    if length <= 1:
        pos = torch.zeros(length, 1, dtype=torch.float32)
    else:
        pos = torch.arange(length, dtype=torch.float32).unsqueeze(1) / (length - 1)

    # Concatenate core features [L, 7] by default, [L, 6] for no-scalar ablations.
    if include_scalar_pos:
        features = torch.cat([nuc_onehot, paired, pos], dim=1)
    else:
        features = torch.cat([nuc_onehot, paired], dim=1)

    # Optionally append Laplacian PE / RWSE
    if concat_lap_pe and lap_pe is not None:
        features = torch.cat([features, lap_pe], dim=1)

    # Random-walk structural encoding (precomputed)
    if rwse is not None:
        features = torch.cat([features, rwse], dim=1)

    # Geometric scalar features (structure-only)
    if add_geometric_scalars:
        features = torch.cat([features, geometric_scalar_node_features(structure)], dim=1)

    # Arm 2: fine energetic-size features (structure-only)
    if add_energetic_sizes:
        features = torch.cat([features, energetic_size_node_features(structure)], dim=1)

    # Optionally append structural element type one-hot [L, 6]
    if element_type_onehot is not None:
        features = torch.cat([features, element_type_onehot], dim=1)

    # Optionally append terminal-stem-pair indicator [L, 1]
    if stem_position is not None:
        features = torch.cat([features, stem_position], dim=1)

    return features, y


def compute_random_walk_pe(
    edge_index: torch.Tensor,
    num_nodes: int,
    k: int = 8,
) -> torch.Tensor:
    """Compute Random Walk Structural Encoding (RWSE) return probabilities.

    Returns columns ``diag(P^1), diag(P^2), ..., diag(P^k)`` where ``P`` is the
    row-normalized transition matrix of the RNA graph. This is a sign-free PE/SE
    alternative to LapPE for graph-native PE ablations. Isolated nodes get zero
    return probabilities.

    The implementation is intentionally dense because active PE ablations cap
    targets at <=512 nt. The dense form is simple, deterministic, and
    CPU-friendly at this scale.
    """
    if k <= 0:
        return torch.zeros(num_nodes, 0, dtype=torch.float32)

    device = edge_index.device
    adj = torch.zeros(num_nodes, num_nodes, dtype=torch.float32, device=device)
    if edge_index.numel() > 0:
        adj[edge_index[0].long(), edge_index[1].long()] = 1.0

    deg = adj.sum(dim=1, keepdim=True)
    transition = torch.where(deg > 0, adj / deg.clamp_min(1.0), torch.zeros_like(adj))

    powers = []
    current = transition
    for _ in range(k):
        powers.append(torch.diagonal(current, 0).clone())
        current = current @ transition
    return torch.stack(powers, dim=1).cpu()


# Structural element type (forgi-based)

_FORGI_LABEL_TO_ELEM_IDX: Dict[str, int] = {
    "s": 0,  # stem
    "h": 1,  # hairpin loop
    "i": 2,  # interior loop / bulge
    "m": 3,  # multiloop / junction
    "external": 4,  # 5'/3' external (forgi labels 'f' and 't', merged)
    "pseudoknot": 5,  # positions involved in non-canonical bracket pairs
}


def compute_element_type_onehot(structure: str) -> torch.Tensor:
    """Return [L, 6] one-hot element type per position using forgi.

    Categories (index): stem(0), hairpin(1), interior/bulge(2), multiloop(3),
    external(4, merges forgi f/t), pseudoknot(5, layers 2+).

    Pseudoknot brackets ([], {}, <>) are stripped before passing to forgi.
    Positions involved in any pseudoknot pair are assigned category 5.
    """
    import forgi.graph.bulge_graph as fgb

    _, pairs_with_layer, _ = parse_dbn_multi(structure)
    pseudo_positions: Set[int] = set()
    layer1_pairs: List[Tuple[int, int]] = []
    for i, j, layer in pairs_with_layer:
        if layer > 1:
            pseudo_positions.add(i)
            pseudo_positions.add(j)
        else:
            layer1_pairs.append((i, j))

    # Reconstruct a balanced () string from layer-1 pairs only.
    # str.translate cannot be used because bpRNA encodes some pseudoknot crossings
    # with () brackets (layer 2+), leaving an unbalanced string that forgi rejects.
    L = len(structure)
    clean_arr = ["."] * L
    for i, j in layer1_pairs:
        clean_arr[i] = "("
        clean_arr[j] = ")"
    clean = "".join(clean_arr)
    bg = fgb.BulgeGraph.from_dotbracket(clean)

    indices = torch.zeros(L, dtype=torch.long)
    for pos in range(L):
        if pos in pseudo_positions:
            indices[pos] = 5
        else:
            elem_name = bg.get_elem(pos + 1)  # forgi is 1-indexed
            label = elem_name[0]
            if label in ("f", "t"):
                label = "external"
            indices[pos] = _FORGI_LABEL_TO_ELEM_IDX.get(label, 4)

    onehot = torch.zeros(L, 6, dtype=torch.float32)
    onehot.scatter_(1, indices.unsqueeze(1), 1.0)
    return onehot


def compute_stem_position_feature(pairs: List[Tuple[int, int, int]], length: int) -> torch.Tensor:
    """Return [L, 1] terminal-stem-pair indicator.

    1.0 = terminal pair: at least one stacking neighbor (i-1,j+1) or (i+1,j-1)
          is missing — the pair is at a stem boundary (adjacent to a loop).
    0.0 = interior pair (fully stacked on both sides) or unpaired position.
    """
    pair_map: Dict[int, int] = {}
    for i, j, _ in pairs:
        pair_map[i] = j
        pair_map[j] = i

    feat = torch.zeros(length, 1, dtype=torch.float32)
    for i, j, _ in pairs:
        outer_stacked = pair_map.get(i - 1) == j + 1
        inner_stacked = pair_map.get(i + 1) == j - 1
        if not (outer_stacked and inner_stacked):
            feat[i, 0] = 1.0
            feat[j, 0] = 1.0
    return feat


# New edge features (v2)


def _sequence_distance_bucket(
    dist: int,
    boundaries: List[int],
) -> int:
    """Return the bucket index for a sequence distance.

    boundaries defines the upper bound of each bucket (exclusive for the next).
    Default boundaries [1, 2, 4, 8, 16, 32, 64, 128, 256] produce 10 buckets:
        bucket 0: dist == 1
        bucket 1: dist == 2
        bucket 2: 3 <= dist <= 4
        bucket 3: 5 <= dist <= 8
        ...
        bucket 9: dist >= 257
    """
    for idx, boundary in enumerate(boundaries):
        if dist <= boundary:
            return idx
    return len(boundaries)  # last bucket (overflow)


def create_edge_features_v2(
    edge_index: torch.Tensor,
    pairs: List[Tuple[int, int, int]],
    distance_boundaries: Optional[List[int]] = None,
    add_topo: bool = False,
    structure: Optional[str] = None,
) -> torch.Tensor:
    """Create v2 edge features for RNA graph.

    Feature layout [2 + num_buckets + 1 dims]:
        0-1:         Edge type one-hot [backbone, basepair] (2 dims)
        2 to 2+B-1:  Distance bucket one-hot (B bins)
        2+B:         Basepair layer scalar (0=backbone, 1=(), 2=[], 3={}, 4=<>)

    Ablation add-ons (appended, structure-only — leakage-safe):
        - add_topo: append topological edge features (+5) from
          ``topological_edge_features``. Requires ``structure``.

    Args:
        edge_index: [2, E] long tensor.
        pairs: List[(i, j, layer)] from parse_dbn_multi.
        distance_boundaries: Bucket boundaries. Default: [1,2,4,8,16,32,64,128,256].

    Returns:
        edge_attr: [E, D] tensor.
    """
    if distance_boundaries is None:
        distance_boundaries = DEFAULT_DISTANCE_BOUNDARIES

    num_buckets = len(distance_boundaries) + 1  # +1 for overflow bucket
    num_edges = edge_index.size(1)

    # Build basepair lookup: (min(i,j), max(i,j)) → layer
    bp_set = {}
    for i, j, layer in pairs:
        key = (min(i, j), max(i, j))
        bp_set[key] = layer

    features = torch.zeros(num_edges, 2 + num_buckets + 1, dtype=torch.float32)

    for k in range(num_edges):
        src = edge_index[0, k].item()
        dst = edge_index[1, k].item()
        dist = abs(src - dst)
        key = (min(src, dst), max(src, dst))

        # Edge type
        # Pair membership takes precedence.  This matters for concatenated
        # multi-chain records, where paired residues from different chains can
        # become neighbours in the flattened index.
        if key in bp_set:
            features[k, 1] = 1.0  # basepair
            bp_layer = bp_set[key]
        elif dist == 1:
            features[k, 0] = 1.0  # backbone
            bp_layer = 0
        else:
            features[k, 0] = 1.0  # treat as backbone-like
            bp_layer = 0

        # Distance bucket one-hot
        bucket = _sequence_distance_bucket(dist, distance_boundaries)
        features[k, 2 + bucket] = 1.0

        # Basepair layer scalar
        features[k, 2 + num_buckets] = float(bp_layer)

    # Topological edge features (structure-only)
    if add_topo:
        if structure is None:
            raise ValueError("create_edge_features_v2(add_topo=True) requires `structure`")
        features = torch.cat(
            [features, topological_edge_features(edge_index, pairs, structure)], dim=1
        )

    return features
