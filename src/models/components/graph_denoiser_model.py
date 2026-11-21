"""Unified GraphGPS denoiser for MDLM-style training.

No separate encoder/decoder split: a single GNN processes noisy sequence tokens,
structural node features, and a time/sigma embedding at once.

Switch from RNAMDLMModel: set ``model=rna_graph_denoiser`` in your config.

Architecture
------------
node_features [total_nodes, 15]
  struct_feats [total_nodes, 10]  <- x[:, 5:]  (paired, pos, LapPE — NO sequence)
  y            [total_nodes]      <- clean sequence tokens (from dense batch)
                                     noisy tokens x_t sampled via MDLM masking
  ↓
h = struct_proj(struct_feats)       [total_nodes, D]
  + token_embedding(x_t)           [total_nodes, D]
  + time_mlp(sigma)[batch]         [total_nodes, D]   ← broadcast per graph
  ↓
GNNEncoder (GraphGPS, K layers) over (h, edge_index, edge_attr)
  node_emb [total_nodes, D]
  ↓
output_proj(node_emb)               [total_nodes, vocab_size=4]
  ↓
to_dense_batch → logits [B, L_seq, 4]
  ↓
MDLM ELBO loss (same math as RNAMDLMModel)

NOTE: output logits are 4-way. The output has no MASK token, since MASK is input-only.
"""

import hashlib
import math
from typing import Dict, Literal, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import to_dense_batch

from .discrete_diffusion.loglinear_noise_schedule import LogLinearNoiseSchedule
from .gnn_encoder import GNNEncoder

IDX_TO_BASE = {0: "A", 1: "C", 2: "G", 3: "U"}
BASE_TO_IDX = {v: k for k, v in IDX_TO_BASE.items()}
WC_PAIRS = ("AU", "UA", "GC", "CG")
WOBBLE_PAIRS = WC_PAIRS + ("GU", "UG")
ATOMIC_WC_WOBBLE_ROLLOUT = "atomic_wc_wobble"


def _clamped_categorical_log_probs(
    probabilities: torch.Tensor,
    *,
    min_probability: float = 1e-12,
) -> torch.Tensor:
    """Normalize categorical probabilities after numerical support clamping."""

    log_weights = torch.log(probabilities.clamp(min=min_probability))
    return log_weights - torch.logsumexp(log_weights, dim=-1, keepdim=True)


def _make_isolated_order_generator(device: torch.device) -> torch.Generator:
    """Create a schedule RNG derived from, but independent of, the action RNG.

    Cloning a fixed ``torch.initial_seed()`` on every generation call makes the
    random commit schedule repeat across generation chunks.  Instead, hash the
    *current* default-generator state.  The derived stream therefore advances
    between calls as action sampling advances the default stream, while creating
    it does not itself consume an action draw.  Resetting the default RNG still
    reproduces the same schedule exactly, which preserves paired sampler tests.
    """

    resolved_device = torch.device(device)
    if resolved_device.type == "cuda":
        default_state = torch.cuda.get_rng_state(resolved_device)
    elif resolved_device.type == "cpu":
        default_state = torch.random.get_rng_state()
    else:
        raise ValueError(
            "Random commit-order generation currently supports CPU/CUDA devices, "
            f"got {resolved_device}"
        )
    state_bytes = default_state.detach().cpu().numpy().tobytes()
    digest = hashlib.sha256(b"knitnet-random-commit-order-v1\0" + state_bytes).digest()
    schedule_seed = int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)
    generator = torch.Generator(device=resolved_device)
    generator.manual_seed(schedule_seed)
    return generator


def _allowed_pairs(allow_wobble: bool = True) -> Tuple[str, ...]:
    return WOBBLE_PAIRS if allow_wobble else WC_PAIRS


def _atomic_pair_metadata(
    structures: Optional[list],
    seq_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return partner indices and one canonical action site per target pair.

    Atomic pair actions are stored at the lower-index (leader) endpoint.  The
    partner tensor is nevertheless symmetric so state-integrity checks can
    detect half-committed pairs.  Padding positions remain unpaired.
    """

    from src.utils.rna_utils import dot_bracket_to_pairs

    if structures is None or len(structures) != seq_mask.size(0):
        raise ValueError("atomic pair rollout requires one target structure per sequence")
    batch_size, seq_len = seq_mask.shape
    partner = torch.full(
        (batch_size, seq_len),
        -1,
        dtype=torch.long,
        device=seq_mask.device,
    )
    leader = torch.zeros_like(seq_mask, dtype=torch.bool)
    follower = torch.zeros_like(seq_mask, dtype=torch.bool)
    for batch_index, structure in enumerate(structures):
        valid_length = int(seq_mask[batch_index].sum().item())
        if len(structure) != valid_length:
            raise ValueError(
                "atomic pair target length must match the valid sequence mask: "
                f"{len(structure)} versus {valid_length}"
            )
        for left, right in dot_bracket_to_pairs(structure):
            if not (0 <= left < right < valid_length):
                raise ValueError(f"invalid target pair {(left, right)}")
            if partner[batch_index, left] >= 0 or partner[batch_index, right] >= 0:
                raise ValueError("target structure is not a disjoint partner map")
            partner[batch_index, left] = right
            partner[batch_index, right] = left
            leader[batch_index, left] = True
            follower[batch_index, right] = True
    return partner, leader, follower


def _atomic_pair_clean_log_probs(
    clean_log_probs: torch.Tensor,
    partner_index: torch.Tensor,
) -> torch.Tensor:
    """Normalize the six target-pair chemistries from endpoint logits."""

    if clean_log_probs.ndim != 3 or clean_log_probs.size(-1) != 4:
        raise ValueError("clean nucleotide log-probabilities must have shape [B,L,4]")
    if partner_index.shape != clean_log_probs.shape[:2]:
        raise ValueError("partner_index must have shape [B,L]")
    safe_partner = partner_index.clamp(min=0)
    partner_log_probs = clean_log_probs.gather(
        1,
        safe_partner.unsqueeze(-1).expand(-1, -1, clean_log_probs.size(-1)),
    )
    pair_scores = torch.stack(
        [
            clean_log_probs[..., BASE_TO_IDX[left]] + partner_log_probs[..., BASE_TO_IDX[right]]
            for left, right in WOBBLE_PAIRS
        ],
        dim=-1,
    )
    return pair_scores - torch.logsumexp(pair_scores, dim=-1, keepdim=True)


def _atomic_pair_transition_log_probs(
    pair_clean_log_probs: torch.Tensor,
    move_t: torch.Tensor,
    move_s: torch.Tensor,
) -> torch.Tensor:
    """Seven-way pair macro with the native per-nucleotide reveal marginal."""

    reveal_probability = (move_t - move_s) / move_t.clamp(min=1e-12)
    stay_probability = move_s / move_t.clamp(min=1e-12)
    pair_probabilities = torch.exp(pair_clean_log_probs) * reveal_probability
    stay = stay_probability.expand(pair_clean_log_probs.size(0), pair_clean_log_probs.size(1), 1)
    return _clamped_categorical_log_probs(torch.cat([pair_probabilities, stay], dim=-1))


def _sample_from_log_probs(
    log_probs: torch.Tensor,
    *,
    row_generators: Optional[Sequence[torch.Generator]] = None,
) -> torch.Tensor:
    """Sample a categorical with the same Gumbel-max convention as KnitNet."""

    if row_generators is None:
        uniforms = torch.rand_like(log_probs)
    else:
        if log_probs.ndim < 1 or len(row_generators) != log_probs.shape[0]:
            raise ValueError("row_generators must match the categorical batch dimension")
        uniforms = torch.stack(
            [
                torch.rand(
                    row.shape,
                    dtype=row.dtype,
                    device=row.device,
                    generator=generator,
                )
                for row, generator in zip(log_probs, row_generators, strict=True)
            ],
            dim=0,
        )
    gumbel = -torch.log((-torch.log(uniforms.clamp(min=1e-12))).clamp(min=1e-12))
    return (log_probs + gumbel).argmax(dim=-1)


def _top_k_clean_log_probs(
    clean_log_probs: torch.Tensor,
    top_k: Optional[int],
    support_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Restrict a clean-action categorical to its highest-probability actions.

    Atomic rollouts have two native action domains: four nucleotide actions at
    unpaired sites and six WC/wobble chemistry actions at target-pair leaders.
    Applying this helper separately to those domains is the faithful atomic
    analogue of the established nucleotide-wise top-k sampler.
    """

    if top_k is None:
        if support_mask is not None:
            raise ValueError("top-k support mask requires a finite top_k")
        return clean_log_probs
    if isinstance(top_k, bool) or not 1 <= int(top_k):
        raise ValueError("top_k must be a positive integer")
    retained = min(int(top_k), clean_log_probs.size(-1))
    if support_mask is None:
        keep_indices = clean_log_probs.topk(retained, dim=-1).indices
        support_mask = torch.zeros_like(clean_log_probs, dtype=torch.bool)
        support_mask.scatter_(-1, keep_indices, True)
    else:
        if support_mask.shape != clean_log_probs.shape:
            raise ValueError("top-k support mask must match clean log-probabilities")
        if support_mask.dtype != torch.bool:
            raise ValueError("top-k support mask must be boolean")
        support_mask = support_mask.to(device=clean_log_probs.device)
        expected = torch.full_like(
            support_mask.sum(dim=-1),
            retained,
        )
        if not torch.equal(support_mask.sum(dim=-1), expected):
            raise ValueError(f"top-k support mask must retain exactly {retained} actions")
    truncated = clean_log_probs.masked_fill(~support_mask, float("-inf"))
    return truncated - torch.logsumexp(truncated, dim=-1, keepdim=True)


def _top_k_clean_support_mask(
    clean_log_probs: torch.Tensor,
    top_k: Optional[int],
) -> Optional[torch.Tensor]:
    """Return the behavior support that must remain fixed during PPO replay."""

    if top_k is None:
        return None
    if isinstance(top_k, bool) or not 1 <= int(top_k):
        raise ValueError("top_k must be a positive integer")
    retained = min(int(top_k), clean_log_probs.size(-1))
    indices = clean_log_probs.topk(retained, dim=-1).indices
    support = torch.zeros_like(clean_log_probs, dtype=torch.bool)
    support.scatter_(-1, indices, True)
    return support


def _write_atomic_pair_tokens(
    actions: torch.Tensor,
    pair_action_indices: torch.Tensor,
    pair_commit_leaders: torch.Tensor,
    partner_index: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Write both endpoints for committed pair macros and return follower mask."""

    updated = actions.clone()
    committed_followers = torch.zeros_like(pair_commit_leaders)
    pair_left = torch.tensor(
        [BASE_TO_IDX[pair[0]] for pair in WOBBLE_PAIRS],
        dtype=torch.long,
        device=actions.device,
    )
    pair_right = torch.tensor(
        [BASE_TO_IDX[pair[1]] for pair in WOBBLE_PAIRS],
        dtype=torch.long,
        device=actions.device,
    )
    for batch_index in range(actions.size(0)):
        leaders = torch.where(pair_commit_leaders[batch_index])[0]
        if leaders.numel() == 0:
            continue
        categories = pair_action_indices[batch_index, leaders]
        followers = partner_index[batch_index, leaders]
        updated[batch_index, leaders] = pair_left[categories]
        updated[batch_index, followers] = pair_right[categories]
        committed_followers[batch_index, followers] = True
    return updated, committed_followers


def _validate_atomic_pair_state(
    tokens: torch.Tensor,
    partner_index: torch.Tensor,
    pair_leader_mask: torch.Tensor,
    mask_idx: int,
) -> None:
    """Fail closed if a target pair has only one committed endpoint."""

    safe_partner = partner_index.clamp(min=0)
    partner_tokens = tokens.gather(1, safe_partner)
    half_committed = pair_leader_mask & ((tokens == mask_idx) != (partner_tokens == mask_idx))
    if bool(half_committed.any()):
        raise RuntimeError("atomic pair rollout produced a half-committed target pair")


def project_tokens_to_wc_pairs(
    tokens: torch.Tensor,
    structures: Optional[list],
    mask_idx: int,
    vocab_size: int,
    mode: str = "unconstrained",
) -> torch.Tensor:
    """Project dense token batches onto target-pair compatibility constraints."""
    if mode in ("unconstrained", None) or not structures:
        return tokens
    if mode not in (
        "final_wc_repair",
        "joint_wc",
        "joint_wc_wobble",
        "joint_wc_nowobble",
    ):
        raise ValueError(f"Unknown GraphDenoiser rollout mode: {mode}")

    from src.utils.rna_utils import dot_bracket_to_pairs

    allow_wobble = mode == "joint_wc_wobble" or mode == "final_wc_repair"
    allowed = _allowed_pairs(allow_wobble)
    allowed_idx = [(BASE_TO_IDX[a], BASE_TO_IDX[b]) for a, b in allowed]
    allowed_set = set(allowed_idx)
    projected = tokens.clone()

    for b, structure in enumerate(structures):
        if b >= projected.size(0):
            break
        for pair_idx, (i, j) in enumerate(dot_bracket_to_pairs(structure)):
            if i >= projected.size(1) or j >= projected.size(1):
                continue
            left = int(projected[b, i].item())
            right = int(projected[b, j].item())
            if left < vocab_size and right < vocab_size and (left, right) in allowed_set:
                continue
            replacement = allowed_idx[pair_idx % len(allowed_idx)]
            projected[b, i] = replacement[0]
            projected[b, j] = replacement[1]

    return torch.where(tokens == mask_idx, projected, projected)


class GraphDenoiserModel(nn.Module):
    """Unified GraphGPS denoiser for MDLM training.

    A single GNN processes noisy sequence tokens + structural features +
    time embedding.  There is no separate encoder/decoder split.

    Args:
        node_in_dim:        Full node feature dimension (struct features are [5:]).
        edge_in_dim:        Edge feature dimension.
        hidden_dim:         GNN and embedding dimension.
        n_layers:           Number of GNN layers.
        gnn_type:           GNN type ('gcn', 'gat', 'graph_gps').
        gat_heads:          Number of GAT/GPS attention heads.
        vocab_size:         Number of nucleotide types (4: A/C/G/U).
        noise_schedule:     Ignored (always loglinear), kept for config compat.
        high_mask_prob:     Fraction of samples using high mask values.
        low_mask_range:     (min, max) for normal mask sigma sampling.
        high_mask_values:   (min, max) for high-mask sigma sampling.
        force_full_mask_prob: Fraction of training batches fully masked.
        use_elbo_weighting: Use ELBO importance weighting on loss.
        use_entropy_reg:    Add entropy regularisation term.
        entropy_weight:     Weight for entropy regularisation.
        target_entropy:     Minimum desired entropy (nats).
    """

    def __init__(
        self,
        node_in_dim: int = 15,
        edge_in_dim: int = 13,
        hidden_dim: int = 256,
        n_layers: int = 6,
        gnn_type: Literal["gcn", "gat", "graph_gps"] = "graph_gps",
        gat_heads: int = 8,
        vocab_size: int = 4,
        noise_schedule: str = "cosine",  # kept for config compat, always loglinear
        high_mask_prob: float = 0.15,
        low_mask_range: Tuple[float, float] = (0.3, 0.9),
        high_mask_values: Tuple[float, ...] = (0.95, 1.0),
        force_full_mask_prob: float = 0.0,
        use_elbo_weighting: bool = True,
        use_entropy_reg: bool = True,
        entropy_weight: float = 0.01,
        target_entropy: float = 1.2,
        masking_mode: str = "uniform",
        struct_mask_prob: float = 0.0,
        full_mask_prob: float = 0.0,
    ) -> None:
        super().__init__()

        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.use_elbo_weighting = use_elbo_weighting
        self.use_entropy_reg = use_entropy_reg
        self.entropy_weight = entropy_weight
        self.target_entropy = target_entropy
        self.high_mask_prob = high_mask_prob
        self.low_mask_range = low_mask_range
        self.high_mask_values = high_mask_values
        self.force_full_mask_prob = force_full_mask_prob

        # Three-way masking (ProteinSGM recipe):
        #   "uniform" = standard per-position random masking (default)
        #   "three_way" = each batch item randomly picks one of:
        #       (1) full mask (all positions, prob=full_mask_prob)
        #       (2) structural unit mask (prob=struct_mask_prob)
        #       (3) uniform random mask (remaining prob)
        self.masking_mode = masking_mode
        self.struct_mask_prob = struct_mask_prob
        self.full_mask_prob = full_mask_prob
        self.sampling_eps = 1e-3
        self.neg_infinity = -1e6

        # Structural feature projection (dims 5+ of node features; NO sequence)
        struct_dim = node_in_dim - 5
        self.struct_proj = nn.Linear(struct_dim, hidden_dim)

        # Noisy token embedding (A/C/G/U + MASK = vocab_size + 1 tokens)
        self.token_embedding = nn.Embedding(vocab_size + 1, hidden_dim)

        # Time/sigma Fourier embedding
        self.time_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # GNN backbone (pre-projected, so node_in_dim == hidden_dim after projection)
        self.denoiser = GNNEncoder(
            node_in_dim=hidden_dim,
            edge_in_dim=edge_in_dim if gnn_type in ("gat", "graph_gps") else 0,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            gnn_type=gnn_type,
            gat_heads=gat_heads,
        )

        # Output: 4 nucleotide logits (MASK is input-only, not predicted)
        self.output_proj = nn.Linear(hidden_dim, vocab_size)

        # Noise schedule
        self.noise = LogLinearNoiseSchedule(eps=self.sampling_eps)

    def _pair_action_log_probs(
        self,
        nucleotide_log_probs: torch.Tensor,
        partner_index: torch.Tensor,
        *,
        node_embeddings: Optional[torch.Tensor] = None,
        edge_index: Optional[torch.Tensor] = None,
        edge_attr: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
        seq_len: Optional[int] = None,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Return clean six-way pair-action log-probabilities.

        The nucleotide GraphDenoiser uses the product of its two endpoint
        marginals.  Pair-token architectures override this hook with a direct
        six-chemistry head while retaining the same atomic sampler and replay
        contract.
        """

        del node_embeddings, edge_index, edge_attr, batch, seq_len, temperature
        return _atomic_pair_clean_log_probs(nucleotide_log_probs, partner_index)

    # Time embedding (same as MDLMDecoder._time_embedding)

    def _time_embedding(self, sigma: torch.Tensor, dim: int) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(0, half, device=sigma.device).float() / half
        )
        args = sigma[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb

    # Three-way masking (ProteinSGM recipe)

    def _three_way_mask(
        self,
        default_mask: torch.Tensor,
        seq_mask: torch.Tensor,
        structures: list,
        move_chance: torch.Tensor,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        structural_units_batch: Optional[list] = None,
    ) -> torch.Tensor:
        """Apply three-way masking: full / structural_unit / uniform.

        For each sample in the batch, randomly select a masking mode:
        - full_mask_prob: mask ALL valid positions (forces reliance on structure)
        - struct_mask_prob: mask entire structural units up to target ratio
        - remaining: standard per-position random mask (unchanged)

        Args:
            structural_units_batch: Optional list[list[tuple] | None], one per
                batch item.  When provided (from precomputed motif cache), the
                cached tuples are passed directly to _structural_unit_mask,
                skipping live extraction.  None entries fall back to live
                extraction from the structure string.
        """
        mask = default_mask.clone()
        rand = torch.rand(batch_size, device=device)

        for b in range(batch_size):
            if rand[b] < self.full_mask_prob:
                # Mode 1: full mask
                mask[b] = seq_mask[b]
            elif rand[b] < self.full_mask_prob + self.struct_mask_prob:
                # Mode 2: structural unit mask
                if b < len(structures) and structures[b]:
                    cached_units = (
                        structural_units_batch[b]
                        if structural_units_batch is not None and b < len(structural_units_batch)
                        else None
                    )
                    mask[b] = self._structural_unit_mask(
                        structures[b],
                        seq_mask[b],
                        float(move_chance[b].item()),
                        seq_len,
                        device,
                        cached_units=cached_units,
                    )
                # else: fall through to default (uniform) mask
            # else: Mode 3: keep default uniform mask

        return mask

    # Class-level flag to log motif-cache path once per run.
    _motif_cache_logged: bool = False

    def _structural_unit_mask(
        self,
        structure: str,
        valid_mask: torch.Tensor,
        target_ratio: float,
        seq_len: int,
        device: torch.device,
        cached_units: Optional[list] = None,
    ) -> torch.Tensor:
        """Mask entire structural units until target_ratio of positions are masked.

        Respects crossing groups: when a stem in a pseudoknot crossing group is
        selected, all stems (and pseudoknot loops) in that group are masked
        together. This prevents the masking schedule from destroying co-dependent
        structural context in pseudoknots.

        Args:
            cached_units: Optional list[tuple] from precomputed motif cache.
                Tuple layout: (unit_type, positions_tuple, bracket_layer,
                crossing_group). When provided, live extraction is skipped.
        """
        import random

        from src.utils.rna_utils import StructuralUnit, extract_structural_units

        mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
        n_valid = int(valid_mask.sum().item())
        target_count = max(1, int(target_ratio * n_valid))

        # Resolve structural units: cached path (fast) or live extraction.
        if cached_units is not None:
            # Convert cached tuples → StructuralUnit objects.
            # Tuple layout: (unit_type, positions_tuple, bracket_layer, crossing_group)
            units = [
                StructuralUnit(
                    unit_type=t[0],
                    positions=list(t[1]),
                    bracket_layer=t[2],
                    crossing_group=t[3],
                )
                for t in cached_units
            ]
            if not GraphDenoiserModel._motif_cache_logged:
                print("[motif cache] using precomputed structural units from cache")
                GraphDenoiserModel._motif_cache_logged = True
        else:
            if not GraphDenoiserModel._motif_cache_logged:
                print("[motif cache] MISS — falling back to live " "extract_structural_units()")
                GraphDenoiserModel._motif_cache_logged = True
            try:
                units = extract_structural_units(structure[:seq_len])
            except Exception:
                # Fallback to random masking if parsing fails
                mask = (torch.rand(seq_len, device=device) < target_ratio) & valid_mask
                return mask

        if not units:
            mask = (torch.rand(seq_len, device=device) < target_ratio) & valid_mask
            return mask

        # Build maskable items: crossing groups are masked atomically
        # Each item is a list of unit indices to mask together
        crossing_group_map = {}  # crossing_group_id -> [unit_indices]
        independent_items = []  # [[unit_idx], ...] for non-crossing units

        for idx, unit in enumerate(units):
            if unit.crossing_group is not None:
                gid = unit.crossing_group
                if gid not in crossing_group_map:
                    crossing_group_map[gid] = []
                crossing_group_map[gid].append(idx)
            else:
                independent_items.append([idx])

        # Crossing group items (each is a list of unit indices)
        group_items = list(crossing_group_map.values())

        # Combine all maskable items and shuffle
        all_items = independent_items + group_items
        random.shuffle(all_items)

        masked_count = 0
        for item in all_items:
            for unit_idx in item:
                unit = units[unit_idx]
                for pos in unit.positions:
                    if pos < seq_len and valid_mask[pos]:
                        mask[pos] = True
                        masked_count += 1
            if masked_count >= target_count:
                break

        return mask & valid_mask

    # Forward

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
        edge_attr: Optional[torch.Tensor] = None,
        seq: Optional[torch.Tensor] = None,
        seq_mask: Optional[torch.Tensor] = None,
        structures: Optional[list] = None,
        structural_units_batch: Optional[list] = None,
        pair_partner_index: Optional[torch.Tensor] = None,
        pair_leader_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass through graph denoiser.

        Args:
            x:                      Node features [num_nodes, node_in_dim].
            edge_index:             Edge connectivity [2, num_edges].
            batch:                  Batch assignment [num_nodes].
            edge_attr:              Edge features [num_edges, edge_in_dim].
            seq:                    Target sequence tokens [B, L_seq].
            seq_mask:               Valid-position mask [B, L_seq] (True = valid).
            structures:             List[str] of dot-bracket strings, one per batch
                                    item.  Used for three-way masking fallback.
            structural_units_batch: Optional list[list[tuple] | None], one per
                                    batch item, from the precomputed motif cache.
                                    When present, avoids live extract_structural_units
                                    calls in _structural_unit_mask.

        Returns:
            dict with keys: 'loss', 'logits', 'mask_positions'.
        """
        outputs: Dict[str, torch.Tensor] = {}
        device = x.device

        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=device)

        if seq is None:
            raise ValueError("GraphDenoiserModel requires seq for training")

        batch_size, seq_len = seq.shape

        # 1. Clean target sequence
        seq_clean = seq.clone().long()
        seq_clean[seq_clean == -100] = 0
        seq_clean = torch.clamp(seq_clean, min=0, max=self.vocab_size - 1)

        if seq_mask is None:
            seq_mask = torch.ones(batch_size, seq_len, dtype=torch.bool, device=device)

        # 2. Sample MDLM mask schedule (same as RNAMDLMModel)
        high_mask = torch.rand(batch_size, device=device) < self.high_mask_prob
        t = torch.where(
            high_mask,
            torch.empty(batch_size, device=device).uniform_(*self.high_mask_values),
            torch.empty(batch_size, device=device).uniform_(*self.low_mask_range),
        )
        t = torch.clamp(t, min=self.sampling_eps, max=1.0 - self.sampling_eps)

        if self.training and self.force_full_mask_prob > 0:
            full_mask_batch = torch.rand(batch_size, device=device) < self.force_full_mask_prob
            t = torch.where(
                full_mask_batch,
                torch.full_like(t, 1.0 - self.sampling_eps),
                t,
            )

        sigma, dsigma_dt = self.noise(t)
        move_chance = 1.0 - torch.exp(-sigma)

        # Default: per-position random masking. Architectures whose diffusion
        # variables are structural units (rather than individual nucleotides)
        # override this hook so paired endpoints share one mask draw.
        mask_positions = self._sample_mask_positions(
            move_chance=move_chance,
            seq_mask=seq_mask,
            structures=structures,
            pair_partner_index=pair_partner_index,
            pair_leader_mask=pair_leader_mask,
        )

        # Three-way masking override (ProteinSGM recipe)
        if self.training and self.masking_mode == "three_way" and structures is not None:
            mask_positions = self._three_way_mask(
                mask_positions,
                seq_mask,
                structures,
                move_chance,
                batch_size,
                seq_len,
                device,
                structural_units_batch=structural_units_batch,
            )

        # 3. Build noisy token sequence (per-node)
        mask_idx = self.vocab_size
        xt_dense = seq_clean.clone()
        xt_dense[mask_positions] = mask_idx  # [B, L_seq]

        # Convert dense xt to sparse per-node tokens
        counts = batch.bincount(minlength=batch_size)
        offsets = torch.zeros(batch_size, device=device, dtype=torch.long)
        offsets[1:] = counts[:-1].cumsum(0)
        pos_in_graph = torch.arange(x.size(0), device=device) - offsets[batch]
        xt_flat = xt_dense[batch, pos_in_graph]  # [num_nodes]

        # 4. Build per-node features: struct + token + time
        struct_feats = x[:, 5:]  # [num_nodes, struct_dim]
        h = self.struct_proj(struct_feats)  # [num_nodes, D]
        h = h + self.token_embedding(xt_flat)  # add noisy token emb

        # Sigma conditioning broadcast per-node (sigma is per-graph / per-sample)
        time_emb_per_graph = self._time_embedding(sigma, self.hidden_dim)  # [B, D]
        time_emb_per_graph = self.time_mlp(time_emb_per_graph)  # [B, D]
        h = h + time_emb_per_graph[batch]  # [num_nodes, D]

        # 5. Run GNNEncoder (denoiser)
        node_emb, _ = self.denoiser(h, edge_index, batch, edge_attr)  # [num_nodes, D]

        # 6. Project to logits and densify
        node_logits = self._project_node_logits(node_emb)  # [num_nodes, vocab_size]

        # Densify: [num_nodes, vocab_size] → [B, L_seq, vocab_size]
        logits_dense, _ = to_dense_batch(node_logits, batch)  # [B, max_L, vocab_size]
        # Trim to seq_len if needed
        logits_dense = logits_dense[:, :seq_len, :]

        outputs["logits"] = logits_dense

        # 7. MDLM ELBO loss  (same math as RNAMDLMModel, duplicated here)
        # Compute log-probs via SUBS parameterization:
        # For unmasked positions: delta distribution on observed token.
        # For masked positions: categorical over vocab.
        log_probs = self._subs_parameterization(logits_dense, xt_dense)
        log_p_x0 = log_probs.gather(-1, seq_clean[..., None]).squeeze(-1)  # [B, L]

        if self.use_elbo_weighting:
            w = dsigma_dt / torch.expm1(sigma)
            outputs["elbo_weight_clamped_frac"] = ((w > 100) | (w < 1e-3)).float().mean().detach()
            w = torch.clamp(w, min=1e-3, max=100)
            loss_per_token = -log_p_x0 * w[:, None]
        else:
            w = torch.ones_like(sigma)
            loss_per_token = -log_p_x0

        masked_and_valid = mask_positions & seq_mask
        n_masked = masked_and_valid.sum().clamp(min=1)
        total_loss = (loss_per_token * seq_mask).sum() / n_masked

        # Entropy regularisation
        if self.use_entropy_reg and mask_positions.any():
            raw_log_probs = torch.log_softmax(logits_dense, dim=-1)
            raw_probs = torch.exp(raw_log_probs)
            entropy = -(raw_probs * raw_log_probs).sum(dim=-1)  # [B, L]
            masked_entropy = entropy[mask_positions]
            entropy_gap = torch.relu(self.target_entropy - masked_entropy)
            entropy_loss = (
                entropy_gap.mean()
                if masked_entropy.numel() > 0
                else torch.tensor(0.0, device=device)
            )
            total_loss = total_loss + self.entropy_weight * entropy_loss
            outputs["entropy_loss"] = entropy_loss
        else:
            # Preserve the established metric key in no-entropy carrier runs;
            # this is an explicit zero, not an omitted or renamed quantity.
            outputs["entropy_loss"] = total_loss.new_zeros(())

        if not torch.isfinite(total_loss):
            raise FloatingPointError(
                "GraphDenoiserModel produced a non-finite training loss; "
                "aborting instead of substituting a detached placeholder."
            )

        outputs["loss"] = total_loss
        # ``seq_loss`` keeps the nucleotide MDLM term separate from additive
        # architecture-specific objectives, which subclasses such as the direct
        # pair auxiliary add to ``loss`` only.
        outputs["seq_loss"] = total_loss
        # Subclasses use the same sampled-time importance weights for their
        # direct categorical variables.  The underscore marks this as an
        # internal training tensor rather than a public metric.
        outputs["_elbo_weight"] = w
        outputs["mask_positions"] = mask_positions
        return outputs

    def _sample_mask_positions(
        self,
        *,
        move_chance: torch.Tensor,
        seq_mask: torch.Tensor,
        structures: Optional[list],
        pair_partner_index: Optional[torch.Tensor] = None,
        pair_leader_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Sample the model's native diffusion variables.

        The ordinary GraphDenoiser has one variable per nucleotide.  Keeping
        this as a hook lets subclasses that draw once per target pair reuse it
        without changing the masking distribution used by other models.
        """

        del structures, pair_partner_index, pair_leader_mask
        return (torch.rand_like(seq_mask, dtype=torch.float32) < move_chance[:, None]) & seq_mask

    def _project_node_logits(self, node_embeddings: torch.Tensor) -> torch.Tensor:
        """Policy-logit hook shared by training and every inference path.

        The base model retains the exact output projection, unmodified.
        Residual-policy subclasses override this single hook so iterative
        generation cannot silently bypass their learned logits.
        """

        return self.output_proj(node_embeddings)

    # SUBS parameterization (same as RNAMDLMModel)

    def _subs_parameterization(self, logits: torch.Tensor, xt: torch.Tensor) -> torch.Tensor:
        """MDLM SUBS parameterization for log-probs.

        Args:
            logits: [B, L, vocab_size]  (4-way, no mask token in output)
            xt:     [B, L] long, mask_idx = vocab_size for masked positions

        Returns:
            log_probs: [B, L, vocab_size]
        """
        log_probs = logits - torch.logsumexp(logits, dim=-1, keepdim=True)

        mask_idx = self.vocab_size
        unmasked = xt != mask_idx  # [B, L]
        batch_size, seq_len = xt.shape

        # Unmasked positions: delta distribution on observed token
        log_probs[unmasked] = self.neg_infinity
        batch_indices = torch.arange(batch_size, device=xt.device)[:, None].expand(-1, seq_len)
        seq_indices = torch.arange(seq_len, device=xt.device)[None, :].expand(batch_size, -1)
        obs = xt[unmasked].clamp(max=self.vocab_size - 1)
        log_probs[batch_indices[unmasked], seq_indices[unmasked], obs] = 0.0
        return log_probs

    @torch.no_grad()
    def generate(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        seq_len: int,
        batch: Optional[torch.Tensor] = None,
        edge_attr: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        single_top_k: Optional[int] = None,
        pair_top_k: Optional[int] = None,
        separate_top_k: bool = False,
        temperature_end: Optional[float] = None,
        time_grid: str = "linear_time",
        num_steps: int = 10,
        structures: Optional[list] = None,
        rollout_mode: str = "unconstrained",
        commit_order: str = "confidence",
        final_step_policy: str = "argmax_no_pg",
        reference_net: Optional["GraphDenoiserModel"] = None,
        unpaired_reference_mix_alpha: float = 0.0,
    ) -> torch.Tensor:
        """Generate sequences via iterative MDLM denoising.

        Args:
            x:          Node features [num_nodes, node_in_dim].
            edge_index: Edge connectivity [2, num_edges].
            seq_len:    Length of sequences to generate.
            batch:      Batch assignment [num_nodes].
            edge_attr:  Edge features [num_edges, edge_in_dim].
            mask:       Padding mask [B, seq_len] (True = valid).
            temperature: Sampling temperature.
            top_k: Optional native-action support truncation. ``None``
                preserves native sampling, while an integer in [1, 4] retains
                and renormalizes the highest-probability clean bases at
                unpaired sites. In atomic pair mode it separately retains the
                same number of highest-probability WC/wobble pair actions.
            single_top_k: Unpaired-site support size for an explicitly
                asymmetric atomic sampler. Use with ``separate_top_k=True``.
            pair_top_k: Six-way pair-chemistry support size for an explicitly
                asymmetric atomic sampler. Use with ``separate_top_k=True``.
            temperature_end: Optional final reverse-step temperature. When
                supplied, temperature is interpolated linearly from
                ``temperature`` to this value.
            time_grid: Reverse-time grid. The default value is ``linear_time``.
            num_steps:  Number of MDLM denoising steps.
            commit_order: Position schedule used during denoising. ``confidence``
                preserves the original independent MDLM sampler, while
                ``entropy`` and ``random`` reproduce the learned-order samplers
                used in RL experiments.
            final_step_policy: ``sample`` reproduces the on-policy RL terminal
                sampler, while ``argmax_no_pg`` preserves the original
                evaluation behavior.
            reference_net: Optional frozen GraphDenoiser parent used only for
                inference-time support restoration at target-unpaired sites.
            unpaired_reference_mix_alpha: Geometric/logit interpolation weight
                assigned to ``reference_net`` at target-unpaired sites. Paired
                endpoint logits are always taken entirely from ``self``.

        Returns:
            Generated tokens [B, seq_len].
        """
        device = x.device
        if commit_order not in ("confidence", "entropy", "random"):
            raise ValueError(f"Unknown commit_order={commit_order!r}")
        if final_step_policy not in ("sample", "argmax_no_pg"):
            raise ValueError(f"Unknown final_step_policy={final_step_policy!r}")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if top_k is not None and not 1 <= int(top_k) <= self.vocab_size:
            raise ValueError(f"top_k must lie in [1, {self.vocab_size}]")
        if not 0.0 <= float(unpaired_reference_mix_alpha) < 1.0:
            raise ValueError("unpaired_reference_mix_alpha must lie in [0, 1)")
        if (reference_net is None) != (float(unpaired_reference_mix_alpha) == 0.0):
            raise ValueError(
                "reference_net and a positive unpaired_reference_mix_alpha "
                "must be provided together"
            )
        if rollout_mode == ATOMIC_WC_WOBBLE_ROLLOUT:
            sequences, _ = self.generate_with_logprobs(
                x=x,
                edge_index=edge_index,
                seq_len=seq_len,
                batch=batch,
                edge_attr=edge_attr,
                mask=mask,
                temperature=temperature,
                temperature_end=temperature_end,
                time_grid=time_grid,
                num_steps=num_steps,
                structures=structures,
                rollout_mode=rollout_mode,
                return_trajectory=False,
                final_step_policy=final_step_policy,
                action_logprob_mode="all_actions",
                commit_order=commit_order,
                reference_net=reference_net,
                unpaired_reference_mix_alpha=unpaired_reference_mix_alpha,
                top_k=top_k,
                single_top_k=single_top_k,
                pair_top_k=pair_top_k,
                separate_top_k=separate_top_k,
            )
            return sequences
        if separate_top_k or temperature_end is not None or time_grid != "linear_time":
            raise ValueError(
                "asymmetric support and scheduled sampling controls require "
                "atomic_wc_wobble rollout"
            )
        if reference_net is not None:
            raise ValueError(
                "unpaired reference mixing is currently registered only for "
                "atomic_wc_wobble inference"
            )
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=device)
        batch_size = int(batch.max().item()) + 1

        if mask is not None and mask.size(1) != seq_len:
            if mask.size(1) > seq_len:
                mask = mask[:, :seq_len]
            else:
                mask = torch.cat(
                    [
                        mask,
                        torch.zeros(
                            mask.size(0),
                            seq_len - mask.size(1),
                            dtype=torch.bool,
                            device=device,
                        ),
                    ],
                    dim=1,
                )

        mask_idx = self.vocab_size
        xt_dense = torch.full((batch_size, seq_len), mask_idx, dtype=torch.long, device=device)
        if mask is None:
            mask = torch.ones(batch_size, seq_len, dtype=torch.bool, device=device)
        order_generator = None
        if commit_order == "random":
            # Keep random position ordering on a separate stream so it does not
            # shift the nucleotide-action draws relative to confidence/entropy
            # schedule ablations under the same target seed. Deriving it from
            # the current default-generator state also avoids repeating an
            # identical position schedule in every generation chunk.
            order_generator = _make_isolated_order_generator(device)

        # Precompute per-node structural embeddings (shared across steps)
        struct_feats = x[:, 5:]
        h_struct = self.struct_proj(struct_feats)  # [num_nodes, D]

        counts = batch.bincount(minlength=batch_size)
        offsets = torch.zeros(batch_size, device=device, dtype=torch.long)
        offsets[1:] = counts[:-1].cumsum(0)
        pos_in_graph = torch.arange(x.size(0), device=device) - offsets[batch]

        timesteps = torch.linspace(1.0, self.sampling_eps, num_steps + 1, device=device)
        ones = torch.ones(batch_size, device=device)

        for i in range(num_steps):
            t_val = timesteps[i] * ones
            s_val = timesteps[i + 1] * ones
            sigma_t, _ = self.noise(t_val)
            sigma_s, _ = self.noise(s_val)
            move_t = (1.0 - torch.exp(-sigma_t))[:, None, None]
            move_s = (1.0 - torch.exp(-sigma_s))[:, None, None]

            # Build per-node features
            xt_flat = xt_dense[batch, pos_in_graph]
            time_emb = self.time_mlp(self._time_embedding(sigma_t, self.hidden_dim))
            h = h_struct + self.token_embedding(xt_flat) + time_emb[batch]

            node_emb, _ = self.denoiser(h, edge_index, batch, edge_attr)
            node_logits = self._project_node_logits(node_emb)
            logits_dense, _ = to_dense_batch(node_logits, batch)
            logits_dense = logits_dense[:, :seq_len, :]

            if temperature != 1.0:
                logits_dense = logits_dense / temperature

            log_probs = self._subs_parameterization(logits_dense, xt_dense)
            p_x0 = torch.exp(log_probs)  # [B, L, 4]
            if top_k is not None:
                keep_indices = p_x0.topk(int(top_k), dim=-1).indices
                keep = torch.zeros_like(p_x0, dtype=torch.bool)
                keep.scatter_(-1, keep_indices, True)
                p_x0 = p_x0 * keep
                p_x0 = p_x0 / p_x0.sum(dim=-1, keepdim=True).clamp(min=1e-12)

            if commit_order == "entropy":
                entropy = torch.nan_to_num(-(p_x0 * log_probs).sum(dim=-1), nan=0.0)
                entropy = entropy * (xt_dense == mask_idx).float() * mask.float()

            # MDLM DDPM update
            q_xs = p_x0 * (move_t - move_s)  # [B, L, 4]
            # Probability of staying masked: move_s
            # Extend to [B, L, 5] by appending mask prob
            stay_masked = move_s.expand(batch_size, seq_len, 1)
            q_xs_full = torch.cat([q_xs, stay_masked], dim=-1)  # [B, L, 5]

            # Match the sampling and optional commit schedules used by
            # ``generate_with_logprobs`` during learned-order RL training.
            q_norm = q_xs_full / q_xs_full.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            # Match the exact numerical categorical logged by the native RL
            # sampler.  Post-clamp renormalization is a position-wise constant
            # for Gumbel-max, but keeping one implementation prevents the
            # formal evaluator and trajectory sampler from drifting silently.
            log_q = _clamped_categorical_log_probs(q_norm)
            gumbel = -torch.log(
                (-torch.log(torch.rand_like(q_norm).clamp(min=1e-12))).clamp(min=1e-12)
            )
            actions = (log_q + gumbel).argmax(dim=-1)
            currently_masked = xt_dense == mask_idx
            if commit_order in ("entropy", "random"):
                n_masked_per_seq = currently_masked.float().sum(dim=1)
                budget = (move_t - move_s) / move_t.clamp(min=1e-12)
                rho = (n_masked_per_seq * budget.squeeze(-1).squeeze(-1)).round().long()
                rho = torch.clamp(rho, min=0)
                rho = torch.minimum(rho, n_masked_per_seq.long())
                if commit_order == "entropy":
                    order_scores = entropy.clone()
                else:
                    order_scores = torch.rand(
                        currently_masked.shape,
                        dtype=torch.float32,
                        device=device,
                        generator=order_generator,
                    )
                order_scores[~currently_masked] = float("inf")
                sorted_idx = order_scores.argsort(dim=1)
                selected = torch.zeros_like(currently_masked)
                for b in range(batch_size):
                    if rho[b] > 0:
                        selected[b].scatter_(0, sorted_idx[b, : rho[b]], True)
                is_commit = selected & (actions < self.vocab_size) & mask
            else:
                is_commit = currently_masked & (actions < self.vocab_size) & mask

            xt_dense = torch.where(is_commit, actions, xt_dense)
            xt_dense = torch.where(mask, xt_dense, torch.full_like(xt_dense, mask_idx))
            if rollout_mode in ("joint_wc", "joint_wc_wobble", "joint_wc_nowobble"):
                xt_dense = project_tokens_to_wc_pairs(
                    xt_dense, structures, mask_idx, self.vocab_size, rollout_mode
                )

        # Final step
        sigma_eps, _ = self.noise(torch.full((batch_size,), self.sampling_eps, device=device))
        xt_flat = xt_dense[batch, pos_in_graph]
        time_emb = self.time_mlp(self._time_embedding(sigma_eps, self.hidden_dim))
        h = h_struct + self.token_embedding(xt_flat) + time_emb[batch]
        node_emb, _ = self.denoiser(h, edge_index, batch, edge_attr)
        node_logits = self._project_node_logits(node_emb)
        logits_dense, _ = to_dense_batch(node_logits, batch)
        logits_dense = logits_dense[:, :seq_len, :]
        if temperature != 1.0:
            logits_dense = logits_dense / temperature

        log_probs = self._subs_parameterization(logits_dense, xt_dense)
        still_masked = (xt_dense == mask_idx) & mask
        if final_step_policy == "sample":
            final_probs = torch.softmax(log_probs, dim=-1)
            if top_k is not None:
                keep_indices = final_probs.topk(int(top_k), dim=-1).indices
                keep = torch.zeros_like(final_probs, dtype=torch.bool)
                keep.scatter_(-1, keep_indices, True)
                final_probs = final_probs * keep
                final_probs = final_probs / final_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            sampled_final = torch.multinomial(
                final_probs.reshape(-1, self.vocab_size), num_samples=1
            ).reshape(batch_size, seq_len)
        else:
            sampled_final = log_probs.argmax(dim=-1)
        sequences = torch.where(still_masked, sampled_final, xt_dense)
        sequences = torch.where(mask, sequences, torch.full_like(sequences, mask_idx))
        if rollout_mode != "unconstrained":
            sequences = project_tokens_to_wc_pairs(
                sequences, structures, mask_idx, self.vocab_size, rollout_mode
            )
        return sequences

    # RL helpers

    def generate_with_logprobs(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        seq_len: int,
        batch: Optional[torch.Tensor] = None,
        edge_attr: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
        temperature_end: Optional[float] = None,
        time_grid: str = "linear_time",
        num_steps: int = 8,
        structures: Optional[list] = None,
        use_wc_constraints: bool = False,  # ignored — kept for API parity
        rollout_mode: str = "unconstrained",
        return_trajectory: bool = False,
        final_step_policy: str = "sample",
        action_logprob_mode: str = "commit_only",
        commit_order: str = "confidence",
        expose_entropy: bool = False,
        stochastic_final_step: Optional[bool] = None,
        epsilon_greedy_p: float = 0.0,
        reference_net: Optional["GraphDenoiserModel"] = None,
        unpaired_reference_mix_alpha: float = 0.0,
        top_k: Optional[int] = None,
        single_top_k: Optional[int] = None,
        pair_top_k: Optional[int] = None,
        separate_top_k: bool = False,
        initial_tokens: Optional[torch.Tensor] = None,
        start_step_index: int = 0,
        end_step_index: Optional[int] = None,
        sample_seeds: Optional[Sequence[int]] = None,
        include_terminal_cleanup: bool = True,
    ):
        """Iterative MDLM denoising with differentiable log-prob accumulation.

        At every denoising step, each currently-masked position samples an
        action from the normalized 5-way categorical (4 nucleotides + "stay
        masked") derived from the MDLM reverse-process distribution. The
        log-prob of the sampled action is accumulated into a per-sequence sum
        that is differentiable w.r.t. model parameters. This is the standard
        score-function estimator for REINFORCE on a discrete diffusion policy.

        Positions that are already committed in prior steps contribute nothing
        further to the log-prob. The final step samples stochastically (unlike
        the argmax in ``generate()``) so the policy has a well-defined
        distribution at every step. Any positions still masked at entry to the
        final step sample from a temperature-tempered p_x0.

        Args:
            x:          Node features [num_nodes, node_in_dim].
            edge_index: Edge connectivity [2, num_edges].
            seq_len:    Length of sequences to generate.
            batch:      Batch assignment [num_nodes].
            edge_attr:  Edge features [num_edges, edge_in_dim].
            mask:       Padding mask [B, seq_len] (True = valid).
            temperature: Sampling temperature (must be > 0 for RL).
            num_steps:  Number of MDLM denoising steps.
            structures: Ignored (interface parity with GraphARModel).
            use_wc_constraints: Ignored (WC is AR-specific).

        Returns:
            sequences:  Generated token indices [B, seq_len].
            log_probs:  Per-sequence sum of log π_θ of all sampled actions [B],
                        differentiable via the score-function estimator.
        """
        device = x.device
        if isinstance(start_step_index, bool) or not isinstance(start_step_index, int):
            raise TypeError("start_step_index must be an integer")
        if end_step_index is None:
            end_step_index = num_steps
        if isinstance(end_step_index, bool) or not isinstance(end_step_index, int):
            raise TypeError("end_step_index must be an integer")
        # Preserve the terminal-only sampler used by inference and replay tests:
        # ``num_steps=0`` means sample just the cleanup action. The clean-state
        # predictor registers eight reverse steps, and its strict transition replay
        # API continues to require a positive original grid.
        if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps < 0:
            raise ValueError("num_steps must be a non-negative integer")
        if not 0 <= start_step_index <= end_step_index <= num_steps:
            raise ValueError(
                "partial rollout indices must lie on the original full time grid: "
                f"start={start_step_index}, end={end_step_index}, num_steps={num_steps}"
            )
        if include_terminal_cleanup and end_step_index != num_steps:
            raise ValueError(
                "terminal cleanup is defined only after the final original reverse step"
            )
        if start_step_index == end_step_index and not include_terminal_cleanup:
            raise ValueError("an empty partial rollout has no sampled transition")
        if stochastic_final_step is not None:
            # ``stochastic_final_step`` is a boolean alias for ``final_step_policy``.
            final_step_policy = "sample" if stochastic_final_step else "argmax_no_pg"
        if final_step_policy not in {"sample", "argmax_no_pg"}:
            raise ValueError("final_step_policy must be 'sample' or 'argmax_no_pg'")
        if action_logprob_mode not in {"commit_only", "all_actions"}:
            raise ValueError("action_logprob_mode must be 'commit_only' or 'all_actions'")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if temperature_end is not None and temperature_end <= 0:
            raise ValueError("temperature_end must be positive")
        if time_grid not in {"linear_time", "uniform_mask_mass", "early_dense", "late_dense"}:
            raise ValueError(f"unknown time_grid={time_grid!r}")
        if top_k is not None and (
            isinstance(top_k, bool) or not 1 <= int(top_k) <= self.vocab_size
        ):
            raise ValueError(f"top_k must lie in [1, {self.vocab_size}]")
        if separate_top_k:
            if top_k is not None:
                raise ValueError("separate_top_k cannot be combined with top_k")
            if (
                isinstance(single_top_k, bool)
                or not isinstance(single_top_k, int)
                or not 1 <= single_top_k <= self.vocab_size
            ):
                raise ValueError(f"single_top_k must lie in [1, {self.vocab_size}]")
            if (
                isinstance(pair_top_k, bool)
                or not isinstance(pair_top_k, int)
                or not 1 <= pair_top_k <= len(WOBBLE_PAIRS)
            ):
                raise ValueError(f"pair_top_k must lie in [1, {len(WOBBLE_PAIRS)}]")
        elif single_top_k is not None or pair_top_k is not None:
            raise ValueError("single_top_k/pair_top_k require separate_top_k=True")
        resolved_single_top_k = single_top_k if separate_top_k else top_k
        resolved_pair_top_k = pair_top_k if separate_top_k else top_k
        if not 0.0 <= epsilon_greedy_p <= 1.0:
            raise ValueError("epsilon_greedy_p must be in [0, 1]")
        if not 0.0 <= float(unpaired_reference_mix_alpha) < 1.0:
            raise ValueError("unpaired_reference_mix_alpha must lie in [0, 1)")
        if (reference_net is None) != (float(unpaired_reference_mix_alpha) == 0.0):
            raise ValueError(
                "reference_net and a positive unpaired_reference_mix_alpha "
                "must be provided together"
            )
        atomic_pair_mode = rollout_mode == ATOMIC_WC_WOBBLE_ROLLOUT
        if atomic_pair_mode:
            if commit_order != "confidence":
                raise ValueError("atomic pair rollout requires confidence/native commitment")
            if epsilon_greedy_p != 0.0:
                raise ValueError("atomic pair rollout rejects unlogged epsilon exploration")
            if return_trajectory and (
                separate_top_k or temperature_end is not None or time_grid != "linear_time"
            ):
                raise ValueError(
                    "advanced frozen-sampler controls are inference-only and do not "
                    "define a PPO replay trajectory"
                )
        elif rollout_mode not in {
            "unconstrained",
            "joint_wc",
            "joint_wc_wobble",
            "joint_wc_nowobble",
            "final_wc_repair",
        }:
            raise ValueError(f"unknown rollout_mode={rollout_mode!r}")
        if reference_net is not None and not atomic_pair_mode:
            raise ValueError(
                "unpaired reference mixing is currently registered only for "
                "atomic_wc_wobble inference"
            )
        if reference_net is not None:
            if reference_net.training:
                raise ValueError("reference_net must be in eval mode")
            if reference_net.vocab_size != self.vocab_size:
                raise ValueError("reference and policy vocabularies must match")
            reference_device = next(reference_net.parameters()).device
            if reference_device != device:
                raise ValueError(
                    f"reference_net must share the policy device: "
                    f"{reference_device} != {device}"
                )
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=device)
        batch_size = int(batch.max().item()) + 1
        row_generators = None
        if sample_seeds is not None:
            if len(sample_seeds) != batch_size:
                raise ValueError("sample_seeds must contain one seed per sequence")
            row_generators = []
            for value in sample_seeds:
                generator = torch.Generator(device=device)
                generator.manual_seed(int(value))
                row_generators.append(generator)

        # Collated batches use seq_mask [B, L_max]; per-graph rollouts pass
        # seq_len = true length L_i < L_max. Align mask width to seq_len.
        if mask is not None and mask.size(1) != seq_len:
            if mask.size(1) > seq_len:
                mask = mask[:, :seq_len]
            else:
                mask = torch.cat(
                    [
                        mask,
                        torch.zeros(
                            mask.size(0),
                            seq_len - mask.size(1),
                            dtype=torch.bool,
                            device=device,
                        ),
                    ],
                    dim=1,
                )

        mask_idx = self.vocab_size
        if initial_tokens is None:
            if start_step_index != 0:
                raise ValueError("a nonzero partial-rollout start requires explicit initial_tokens")
            xt_dense = torch.full((batch_size, seq_len), mask_idx, dtype=torch.long, device=device)
        else:
            if initial_tokens.shape != (batch_size, seq_len):
                raise ValueError(
                    "initial_tokens must have shape [batch, seq_len], got "
                    f"{tuple(initial_tokens.shape)} versus {(batch_size, seq_len)}"
                )
            if initial_tokens.dtype != torch.long or initial_tokens.device != device:
                raise ValueError("initial_tokens must be torch.long on the graph-feature device")
            xt_dense = initial_tokens.clone()
        if mask is None:
            mask = torch.ones(batch_size, seq_len, dtype=torch.bool, device=device)
        valid_initial = xt_dense[mask]
        if bool(((valid_initial < 0) | (valid_initial > mask_idx)).any()):
            raise ValueError(f"initial valid tokens must lie in [0, {mask_idx}]")
        if bool((xt_dense[~mask] != mask_idx).any()):
            raise ValueError("padded initial-token positions must contain MASK")

        pair_partner_index = torch.full_like(xt_dense, -1)
        pair_leader_mask = torch.zeros_like(mask, dtype=torch.bool)
        pair_follower_mask = torch.zeros_like(mask, dtype=torch.bool)
        if atomic_pair_mode:
            (
                pair_partner_index,
                pair_leader_mask,
                pair_follower_mask,
            ) = _atomic_pair_metadata(structures, mask)
            _validate_atomic_pair_state(
                xt_dense,
                pair_partner_index,
                pair_leader_mask,
                mask_idx,
            )
        unpaired_position_mask = (pair_partner_index < 0) & mask

        log_probs_total = torch.zeros(batch_size, device=device)
        trajectory_steps = [] if return_trajectory else None
        order_generator = None
        if commit_order == "random":
            # Isolate schedule randomness from action randomness. This makes
            # same-seed commit-order comparisons use the same sequence of
            # Gumbel/action draws even though their partial states diverge.
            order_generator = _make_isolated_order_generator(device)

        struct_feats = x[:, 5:]
        h_struct = self.struct_proj(struct_feats)
        reference_h_struct = None
        if reference_net is not None:
            with torch.no_grad():
                reference_h_struct = reference_net.struct_proj(struct_feats)

        counts = batch.bincount(minlength=batch_size)
        offsets = torch.zeros(batch_size, device=device, dtype=torch.long)
        offsets[1:] = counts[:-1].cumsum(0)
        pos_in_graph = torch.arange(x.size(0), device=device) - offsets[batch]

        if time_grid == "linear_time":
            # Preserve bit-exact historical behavior for every existing caller.
            timesteps = torch.linspace(1.0, self.sampling_eps, num_steps + 1, device=device)
        else:
            from src.search.sampling import build_time_grid

            timesteps = build_time_grid(
                noise=self.noise,
                sampling_eps=self.sampling_eps,
                num_steps=num_steps,
                mode=time_grid,
                device=device,
            )
        ones = torch.ones(batch_size, device=device)
        terminal_temperature = temperature if temperature_end is None else float(temperature_end)

        def mix_reference_logits(
            policy_logits: torch.Tensor,
            sigma: torch.Tensor,
            current_tokens: torch.Tensor,
            current_temperature: float,
        ) -> torch.Tensor:
            if reference_net is None:
                return policy_logits
            assert reference_h_struct is not None
            with torch.no_grad():
                reference_xt_flat = current_tokens[batch, pos_in_graph]
                reference_time_emb = reference_net.time_mlp(
                    reference_net._time_embedding(sigma, reference_net.hidden_dim)
                )
                reference_h = (
                    reference_h_struct
                    + reference_net.token_embedding(reference_xt_flat)
                    + reference_time_emb[batch]
                )
                reference_node_emb, _ = reference_net.denoiser(
                    reference_h, edge_index, batch, edge_attr
                )
                reference_node_logits = reference_net._project_node_logits(reference_node_emb)
                reference_logits, _ = to_dense_batch(reference_node_logits, batch)
                reference_logits = reference_logits[:, :seq_len, :]
                if current_temperature != 1.0:
                    reference_logits = reference_logits / current_temperature
            alpha = float(unpaired_reference_mix_alpha)
            mixed = (1.0 - alpha) * policy_logits + alpha * reference_logits
            return torch.where(unpaired_position_mask.unsqueeze(-1), mixed, policy_logits)

        for i in range(start_step_index, end_step_index):
            if temperature_end is None:
                # Preserve the literal historical operation path.  Avoid even
                # no-op interpolation arithmetic in deployed-baseline replay.
                step_temperature = temperature
            else:
                progress = i / max(1, num_steps - 1)
                step_temperature = float(temperature) + progress * (
                    terminal_temperature - float(temperature)
                )
            t_val = timesteps[i] * ones
            s_val = timesteps[i + 1] * ones
            sigma_t, _ = self.noise(t_val)
            sigma_s, _ = self.noise(s_val)
            move_t = (1.0 - torch.exp(-sigma_t))[:, None, None]
            move_s = (1.0 - torch.exp(-sigma_s))[:, None, None]

            xt_flat = xt_dense[batch, pos_in_graph]
            time_emb = self.time_mlp(self._time_embedding(sigma_t, self.hidden_dim))
            h = h_struct + self.token_embedding(xt_flat) + time_emb[batch]

            node_emb, _ = self.denoiser(h, edge_index, batch, edge_attr)
            node_logits = self._project_node_logits(node_emb)
            logits_dense, _ = to_dense_batch(node_logits, batch)
            logits_dense = logits_dense[:, :seq_len, :]

            if step_temperature != 1.0:
                logits_dense = logits_dense / step_temperature
            logits_dense = mix_reference_logits(logits_dense, sigma_t, xt_dense, step_temperature)

            # Posterior over the 4 nucleotides conditional on x_t, with the
            # SUBS parameterization: unmasked positions are pinned to their
            # observed token (log-prob 0 there).
            log_p_x0 = self._subs_parameterization(logits_dense, xt_dense)
            single_top_k_support = _top_k_clean_support_mask(log_p_x0, resolved_single_top_k)
            single_log_p_x0 = _top_k_clean_log_probs(
                log_p_x0,
                resolved_single_top_k,
                single_top_k_support,
            )
            p_x0 = torch.exp(single_log_p_x0)  # [B, L, 4]

            # Entropy over p_x0 at masked positions (used by Condition B / expose_entropy).
            # 0 * log(0) = NaN in IEEE 754; nan_to_num collapses those to 0 (correct convention).
            if commit_order == "entropy" or expose_entropy:
                H = torch.nan_to_num(-(p_x0 * single_log_p_x0).sum(dim=-1), nan=0.0)  # [B, L]
                H = H * (xt_dense == mask_idx).float() * mask.float()

            # Unnormalized 5-way categorical (4 nuc + stay masked).
            q_nuc = p_x0 * (move_t - move_s)  # [B, L, 4]
            stay_masked = move_s.expand(batch_size, seq_len, 1)
            q_xs_full = torch.cat([q_nuc, stay_masked], dim=-1)  # [B, L, 5]

            # Normalize per (B, L) so we have a proper categorical; the sum is
            # move_t since p_x0 sums to 1 on masked positions.
            q_norm = q_xs_full / q_xs_full.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            # Gumbel-max samples a categorical proportional to its exponentiated
            # logits. Clamping tiny support values changes their sum, so normalize
            # once more *after* the clamp and store the log-probabilities of the
            # exact numerical categorical that is sampled.
            log_q = _clamped_categorical_log_probs(q_norm)  # [B, L, 5]

            # Sample actions at every (B, L). Use Gumbel-max for stability.
            xt_before = xt_dense.clone()
            # Gumbel-max with defensive double clamp. Parenthesize the inner
            # negation BEFORE the second clamp: without the outer parens,
            # `-torch.log(x).clamp(min=1e-12)` parses as
            # `-(torch.log(x).clamp(min=1e-12))`, which clamps the negative
            # log(uniform) up to 1e-12 and then negates to -1e-12, so the
            # outer `torch.log(-1e-12)` produces NaN at every position.
            # That NaN bug deterministically pushed argmax to category 0 (A)
            # and collapsed generated sequences to poly-A.
            actions = _sample_from_log_probs(log_q, row_generators=row_generators)  # [B, L]
            if epsilon_greedy_p > 0:
                epsilon_mask = (
                    torch.rand_like(actions, dtype=torch.float32) < epsilon_greedy_p
                ) & (xt_dense == mask_idx)
                random_nucleotides = torch.randint(
                    0,
                    self.vocab_size,
                    actions.shape,
                    device=actions.device,
                    dtype=actions.dtype,
                )
                actions = torch.where(epsilon_mask, random_nucleotides, actions)

            # Committed-this-step mask: position is currently masked AND
            # action is a nucleotide (< vocab_size). Atomic target-pair mode
            # replaces the two endpoint decisions with one seven-way macro
            # (six pair chemistries + joint stay-masked) stored at the leader.
            currently_masked = xt_dense == mask_idx  # [B, L]
            pair_action_indices = torch.full_like(actions, -1)
            if atomic_pair_mode:
                _validate_atomic_pair_state(
                    xt_dense,
                    pair_partner_index,
                    pair_leader_mask,
                    mask_idx,
                )
                pair_clean_log_probs = self._pair_action_log_probs(
                    log_p_x0,
                    pair_partner_index,
                    node_embeddings=node_emb,
                    edge_index=edge_index,
                    edge_attr=edge_attr,
                    batch=batch,
                    seq_len=seq_len,
                    temperature=step_temperature,
                )
                pair_top_k_support = _top_k_clean_support_mask(
                    pair_clean_log_probs,
                    resolved_pair_top_k,
                )
                pair_clean_log_probs = _top_k_clean_log_probs(
                    pair_clean_log_probs,
                    resolved_pair_top_k,
                    pair_top_k_support,
                )
                pair_transition_log_probs = _atomic_pair_transition_log_probs(
                    pair_clean_log_probs,
                    move_t,
                    move_s,
                )
                pair_action_indices = _sample_from_log_probs(
                    pair_transition_log_probs,
                    row_generators=row_generators,
                )
                partner_masked = currently_masked.gather(1, pair_partner_index.clamp(min=0))
                pair_currently_masked = pair_leader_mask & currently_masked & partner_masked
                pair_commit_leaders = pair_currently_masked & (
                    pair_action_indices < len(WOBBLE_PAIRS)
                )
                actions, pair_commit_followers = _write_atomic_pair_tokens(
                    actions,
                    pair_action_indices,
                    pair_commit_leaders,
                    pair_partner_index,
                )
                single_currently_masked = unpaired_position_mask & currently_masked
                single_commit = single_currently_masked & (actions < self.vocab_size)
                is_commit = single_commit | pair_commit_leaders | pair_commit_followers
                native_action_lp = log_q.gather(
                    2, actions.clamp(max=self.vocab_size).unsqueeze(-1)
                ).squeeze(-1)
                pair_action_lp = pair_transition_log_probs.gather(
                    2,
                    pair_action_indices.clamp(min=0).unsqueeze(-1),
                ).squeeze(-1)
                action_lp = torch.where(
                    pair_leader_mask,
                    pair_action_lp,
                    native_action_lp,
                )
                action_lp = torch.where(
                    pair_follower_mask,
                    torch.zeros_like(action_lp),
                    action_lp,
                )
                logprob_mask = (
                    (single_currently_masked | pair_currently_masked)
                    if action_logprob_mode == "all_actions"
                    else (single_commit | pair_commit_leaders)
                )
            elif commit_order in ("entropy", "random"):
                n_masked_per_seq = currently_masked.float().sum(dim=1)  # [B]
                budget = (move_t - move_s) / move_t.clamp(min=1e-12)  # [B, 1, 1]
                rho = (n_masked_per_seq * budget.squeeze(-1).squeeze(-1)).round().long()
                rho = torch.clamp(rho, min=0)
                rho = torch.minimum(rho, n_masked_per_seq.long())
                if commit_order == "entropy":
                    # Commit the lowest-entropy (most confident) positions first.
                    H_masked = H.clone()
                    H_masked[~currently_masked] = float("inf")
                    sorted_idx = H_masked.argsort(dim=1)  # ascending H
                else:
                    # Random ordering: shuffle masked positions, ignore confidence.
                    _m = currently_masked.float()
                    random_order_scores = torch.rand(
                        _m.shape,
                        dtype=_m.dtype,
                        device=_m.device,
                        generator=order_generator,
                    )
                    rand_scores = torch.where(
                        currently_masked,
                        random_order_scores,
                        torch.full_like(_m, float("inf")),
                    )
                    sorted_idx = rand_scores.argsort(dim=1)
                is_commit = torch.zeros_like(currently_masked)
                for b in range(batch_size):
                    if rho[b] > 0:
                        is_commit[b].scatter_(0, sorted_idx[b, : rho[b]], True)
                is_commit = is_commit & (actions < self.vocab_size) & mask
            else:
                is_commit = currently_masked & (actions < self.vocab_size) & mask

            # Accumulate log-prob according to the explicit credit assignment
            # mode. ``commit_only`` credits only nucleotide commits; ``all_actions``
            # also credits stay-masked decisions while positions are still masked.
            if not atomic_pair_mode:
                action_lp = log_q.gather(2, actions.unsqueeze(-1)).squeeze(-1)  # [B, L]
                logprob_mask = (
                    (currently_masked & mask) if action_logprob_mode == "all_actions" else is_commit
                )
            log_probs_total = log_probs_total + (action_lp * logprob_mask.float()).sum(dim=1)
            if return_trajectory:
                _step_dict = {
                    "step_index": i,
                    "is_final": False,
                    "t": float(timesteps[i].detach().cpu().item()),
                    "s": float(timesteps[i + 1].detach().cpu().item()),
                    "xt": xt_before.detach().cpu(),
                    "actions": actions.detach().cpu(),
                    "logprob_mask": logprob_mask.detach().cpu(),
                    "commit_mask": is_commit.detach().cpu(),
                    "action_logprob_mode": action_logprob_mode,
                    "log_probs": action_lp.detach().cpu(),
                }
                if atomic_pair_mode:
                    _step_dict["pair_action_indices"] = pair_action_indices.detach().cpu()
                if top_k is not None:
                    assert single_top_k_support is not None
                    _step_dict["single_top_k_support"] = single_top_k_support.detach().cpu()
                    if atomic_pair_mode:
                        assert pair_top_k_support is not None
                        _step_dict["pair_top_k_support"] = pair_top_k_support.detach().cpu()
                if expose_entropy:
                    _step_dict["entropy"] = H.detach().cpu()
                trajectory_steps.append(_step_dict)

            # Update sequence at committed positions
            new_tokens = torch.where(is_commit, actions, xt_dense)
            xt_dense = new_tokens
            if rollout_mode in ("joint_wc", "joint_wc_wobble", "joint_wc_nowobble"):
                xt_dense = project_tokens_to_wc_pairs(
                    xt_dense, structures, mask_idx, self.vocab_size, rollout_mode
                )

        if not include_terminal_cleanup:
            xt_dense = torch.where(
                mask,
                xt_dense,
                torch.full_like(xt_dense, mask_idx),
            )
            if atomic_pair_mode:
                _validate_atomic_pair_state(
                    xt_dense,
                    pair_partner_index,
                    pair_leader_mask,
                    mask_idx,
                )
            if return_trajectory:
                trajectory = {
                    "steps": trajectory_steps,
                    "seq_mask": mask.detach().cpu(),
                    "temperature": float(temperature),
                    "num_steps": int(num_steps),
                    "total_num_steps": int(num_steps),
                    "start_step_index": int(start_step_index),
                    "end_step_index": int(end_step_index),
                    "terminal_cleanup_included": False,
                    "rollout_mode": rollout_mode,
                    "final_step_policy": final_step_policy,
                    "action_logprob_mode": action_logprob_mode,
                    "commit_order": commit_order,
                    "epsilon_greedy_p": float(epsilon_greedy_p),
                    "top_k": None if top_k is None else int(top_k),
                }
                if atomic_pair_mode:
                    trajectory.update(
                        {
                            "pair_partner_index": pair_partner_index.detach().cpu(),
                            "pair_leader_mask": pair_leader_mask.detach().cpu(),
                            "pair_follower_mask": pair_follower_mask.detach().cpu(),
                            "pair_alphabet": list(WOBBLE_PAIRS),
                            "pair_transition_alphabet": list(WOBBLE_PAIRS) + ["MASK,MASK"],
                            "pair_reveal_marginal": "native_per_nucleotide",
                        }
                    )
                return xt_dense, log_probs_total, trajectory
            return xt_dense, log_probs_total

        # Final step: handle any positions still masked. Sample from p_x0
        # directly (temperature-tempered) and accumulate that log-prob.
        sigma_eps, _ = self.noise(torch.full((batch_size,), self.sampling_eps, device=device))
        xt_flat = xt_dense[batch, pos_in_graph]
        time_emb = self.time_mlp(self._time_embedding(sigma_eps, self.hidden_dim))
        h = h_struct + self.token_embedding(xt_flat) + time_emb[batch]
        node_emb, _ = self.denoiser(h, edge_index, batch, edge_attr)
        node_logits = self._project_node_logits(node_emb)
        logits_dense, _ = to_dense_batch(node_logits, batch)
        logits_dense = logits_dense[:, :seq_len, :]
        if terminal_temperature != 1.0:
            logits_dense = logits_dense / terminal_temperature
        logits_dense = mix_reference_logits(logits_dense, sigma_eps, xt_dense, terminal_temperature)

        log_p_final = self._subs_parameterization(logits_dense, xt_dense)  # [B, L, 4]
        xt_before_final = xt_dense.clone()

        # Final step: make the terminal policy explicit. ``sample`` is the
        # on-policy RL mode; ``argmax_no_pg`` is an eval/control mode and its
        # terminal argmax actions are excluded from policy-gradient log-probs.
        if final_step_policy == "sample":
            # SUBS returns normalized mathematical log-probabilities, but the
            # sampler applies a numerical softmax. Record that same normalized
            # categorical rather than gathering from the pre-softmax tensor.
            pair_source_final_log_probs = torch.log_softmax(log_p_final, dim=-1)
            final_single_top_k_support = _top_k_clean_support_mask(
                pair_source_final_log_probs,
                resolved_single_top_k,
            )
            final_log_probs = _clamped_categorical_log_probs(
                torch.exp(
                    _top_k_clean_log_probs(
                        pair_source_final_log_probs,
                        resolved_single_top_k,
                        final_single_top_k_support,
                    )
                )
            )
            final_probs = torch.exp(final_log_probs)
            if row_generators is None:
                sampled_final = torch.multinomial(
                    final_probs.reshape(-1, self.vocab_size), num_samples=1
                ).reshape(batch_size, seq_len)
            else:
                sampled_final = torch.stack(
                    [
                        torch.multinomial(
                            probabilities,
                            num_samples=1,
                            generator=generator,
                        ).squeeze(-1)
                        for probabilities, generator in zip(
                            final_probs, row_generators, strict=True
                        )
                    ],
                    dim=0,
                )
            final_sampled_policy = True
        else:
            pair_source_final_log_probs = log_p_final
            final_single_top_k_support = _top_k_clean_support_mask(
                pair_source_final_log_probs,
                resolved_single_top_k,
            )
            final_log_probs = _clamped_categorical_log_probs(
                torch.exp(
                    _top_k_clean_log_probs(
                        log_p_final,
                        resolved_single_top_k,
                        final_single_top_k_support,
                    )
                )
            )
            sampled_final = final_log_probs.argmax(dim=-1)
            final_sampled_policy = False

        still_masked = (xt_dense == mask_idx) & mask
        final_pair_action_indices = torch.full_like(sampled_final, -1)
        if atomic_pair_mode:
            _validate_atomic_pair_state(
                xt_dense,
                pair_partner_index,
                pair_leader_mask,
                mask_idx,
            )
            final_pair_log_probs = self._pair_action_log_probs(
                pair_source_final_log_probs,
                pair_partner_index,
                node_embeddings=node_emb,
                edge_index=edge_index,
                edge_attr=edge_attr,
                batch=batch,
                seq_len=seq_len,
                temperature=terminal_temperature,
            )
            final_pair_top_k_support = _top_k_clean_support_mask(
                final_pair_log_probs,
                resolved_pair_top_k,
            )
            final_pair_log_probs = _clamped_categorical_log_probs(
                torch.exp(
                    _top_k_clean_log_probs(
                        final_pair_log_probs,
                        resolved_pair_top_k,
                        final_pair_top_k_support,
                    )
                )
            )
            if final_step_policy == "sample":
                final_pair_action_indices = _sample_from_log_probs(
                    final_pair_log_probs,
                    row_generators=row_generators,
                )
            else:
                final_pair_action_indices = final_pair_log_probs.argmax(dim=-1)
            partner_still_masked = still_masked.gather(1, pair_partner_index.clamp(min=0))
            final_pair_leaders = pair_leader_mask & still_masked & partner_still_masked
            sampled_final, final_pair_followers = _write_atomic_pair_tokens(
                sampled_final,
                final_pair_action_indices,
                final_pair_leaders,
                pair_partner_index,
            )
            native_final_lp = final_log_probs.gather(2, sampled_final.unsqueeze(-1)).squeeze(-1)
            pair_final_lp = final_pair_log_probs.gather(
                2,
                final_pair_action_indices.clamp(min=0).unsqueeze(-1),
            ).squeeze(-1)
            action_lp_final = torch.where(
                pair_leader_mask,
                pair_final_lp,
                native_final_lp,
            )
            action_lp_final = torch.where(
                pair_follower_mask,
                torch.zeros_like(action_lp_final),
                action_lp_final,
            )
            final_logprob_mask = (
                (unpaired_position_mask & still_masked) | final_pair_leaders
                if final_step_policy == "sample"
                else torch.zeros_like(still_masked)
            )
            final_commit_mask = (
                (unpaired_position_mask & still_masked) | final_pair_leaders | final_pair_followers
            )
        else:
            action_lp_final = final_log_probs.gather(2, sampled_final.unsqueeze(-1)).squeeze(-1)
            final_logprob_mask = (
                still_masked if final_step_policy == "sample" else torch.zeros_like(still_masked)
            )
            final_commit_mask = still_masked
        log_probs_total = log_probs_total + (action_lp_final * final_logprob_mask.float()).sum(
            dim=1
        )
        if return_trajectory:
            _final_step_dict = {
                "step_index": num_steps,
                "is_final": True,
                "t": float(self.sampling_eps),
                "s": 0.0,
                "xt": xt_before_final.detach().cpu(),
                "actions": sampled_final.detach().cpu(),
                "logprob_mask": final_logprob_mask.detach().cpu(),
                "final_step_policy": final_step_policy,
                "sampled_policy": final_sampled_policy,
                "action_logprob_mode": action_logprob_mode,
                "log_probs": action_lp_final.detach().cpu(),
                "commit_mask": final_commit_mask.detach().cpu(),
            }
            if atomic_pair_mode:
                _final_step_dict["pair_action_indices"] = final_pair_action_indices.detach().cpu()
            if top_k is not None:
                assert final_single_top_k_support is not None
                _final_step_dict["single_top_k_support"] = final_single_top_k_support.detach().cpu()
                if atomic_pair_mode:
                    assert final_pair_top_k_support is not None
                    _final_step_dict["pair_top_k_support"] = final_pair_top_k_support.detach().cpu()
            trajectory_steps.append(_final_step_dict)

        xt_dense = torch.where(still_masked, sampled_final, xt_dense)
        # Fill any invalid positions with mask_idx for downstream decoding
        xt_dense = torch.where(mask, xt_dense, torch.full_like(xt_dense, mask_idx))
        if rollout_mode not in {"unconstrained", ATOMIC_WC_WOBBLE_ROLLOUT}:
            xt_dense = project_tokens_to_wc_pairs(
                xt_dense, structures, mask_idx, self.vocab_size, rollout_mode
            )
        if atomic_pair_mode:
            _validate_atomic_pair_state(
                xt_dense,
                pair_partner_index,
                pair_leader_mask,
                mask_idx,
            )

        if return_trajectory:
            trajectory = {
                "steps": trajectory_steps,
                "seq_mask": mask.detach().cpu(),
                "temperature": float(temperature),
                "num_steps": int(num_steps),
                "total_num_steps": int(num_steps),
                "start_step_index": int(start_step_index),
                "end_step_index": int(end_step_index),
                "terminal_cleanup_included": True,
                "rollout_mode": rollout_mode,
                "final_step_policy": final_step_policy,
                "action_logprob_mode": action_logprob_mode,
                "commit_order": commit_order,
                "epsilon_greedy_p": float(epsilon_greedy_p),
                "top_k": None if top_k is None else int(top_k),
            }
            if atomic_pair_mode:
                trajectory.update(
                    {
                        "pair_partner_index": pair_partner_index.detach().cpu(),
                        "pair_leader_mask": pair_leader_mask.detach().cpu(),
                        "pair_follower_mask": pair_follower_mask.detach().cpu(),
                        "pair_alphabet": list(WOBBLE_PAIRS),
                        "pair_transition_alphabet": list(WOBBLE_PAIRS) + ["MASK,MASK"],
                        "pair_reveal_marginal": "native_per_nucleotide",
                    }
                )
            return xt_dense, log_probs_total, trajectory
        return xt_dense, log_probs_total

