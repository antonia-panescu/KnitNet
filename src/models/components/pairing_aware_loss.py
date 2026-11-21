"""Pairing-aware loss function for RNA inverse design.

This module implements a structure-aware loss that penalizes non-canonical
base pairs in predicted sequences. The total loss is:

    L_total = L_CE + λ · L_pairing

Where:
    - L_CE: Standard cross-entropy loss
    - λ: Pairing penalty weight (hyperparameter)
    - L_pairing: Penalty for non-canonical base pairs
"""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from src.utils.rna_utils import NUC_TO_IDX, parse_dbn_multi  # noqa: E402


def compute_pairing_penalty(
    logits: torch.Tensor,
    structures: List[str],
    pairing_weight: float = 1.0,
    mask_positions: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Vectorized computation of pairing penalty."""
    batch_size, seq_len, vocab_size = logits.shape
    device = logits.device

    # 1. Collect all pairs across the batch into flat indices
    # We create three lists: batch_idx, i_idx, j_idx
    batch_indices = []
    i_indices = []
    j_indices = []

    for b, structure in enumerate(structures):
        _, pair_tuples, _ = parse_dbn_multi(structure)
        pairs = [(i, j) for (i, j, _layer) in pair_tuples]
        for i, j in pairs:
            if i < seq_len and j < seq_len:
                batch_indices.append(b)
                i_indices.append(i)
                j_indices.append(j)

    if not batch_indices:
        return torch.tensor(0.0, device=device, requires_grad=True)

    # Convert to tensors
    b_idx, i_idx, j_idx = torch.tensor(
        [batch_indices, i_indices, j_indices], device=device, dtype=torch.long
    )

    # 2. Filter based on mask (MDLM specific)
    # Only keep pairs where at least one position is masked
    if mask_positions is not None:
        # mask_positions shape: [B, L]
        # Gather mask values for i and j positions
        mask_i = mask_positions[b_idx, i_idx]
        mask_j = mask_positions[b_idx, j_idx]

        # Keep if EITHER is masked (logical OR)
        active_pairs = mask_i | mask_j

        # Filter indices
        b_idx = b_idx[active_pairs]
        i_idx = i_idx[active_pairs]
        j_idx = j_idx[active_pairs]

        if b_idx.numel() == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)

    # 3. Vectorized Probability Calculation
    # Slice to nucleotide-only logits (drop mask token at index 4 if present)
    A = NUC_TO_IDX["A"]  # 0
    C = NUC_TO_IDX["C"]  # 1
    G = NUC_TO_IDX["G"]  # 2
    U = NUC_TO_IDX["U"]  # 3
    nuc_logits = logits[:, :, :4]  # [B, L, 4] — nucleotides only
    probs = torch.softmax(nuc_logits, dim=-1)  # [B, L, 4]

    # Gather probabilities for all left (i) and right (j) positions at once
    # Shape: [Num_Pairs, 4]
    probs_i = probs[b_idx, i_idx]
    probs_j = probs[b_idx, j_idx]

    # 4. Compute Joint Probabilities for Valid Pairs
    # Calculate sum(P(i=x)*P(j=y)) for valid canonical pairs (x,y)

    # A-U and U-A
    p_au = probs_i[:, A] * probs_j[:, U]
    p_ua = probs_i[:, U] * probs_j[:, A]

    # G-C and C-G
    p_gc = probs_i[:, G] * probs_j[:, C]
    p_cg = probs_i[:, C] * probs_j[:, G]

    # G-U and U-G (Wobble)
    p_gu = probs_i[:, G] * probs_j[:, U]
    p_ug = probs_i[:, U] * probs_j[:, G]

    valid_pair_prob = p_au + p_ua + p_gc + p_cg + p_gu + p_ug

    # 5. Compute Loss
    # maximize probability => minimize -log(prob)
    valid_pair_prob = torch.clamp(valid_pair_prob, min=1e-8, max=1.0)
    penalties = -torch.log(valid_pair_prob)

    return penalties.mean() * pairing_weight


def pairing_aware_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    structures: List[str],
    criterion: nn.Module,
    mask: torch.Tensor = None,
    pairing_weight: float = 1.0,
    mask_positions: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute pairing-aware loss: L_total = L_CE + λ · L_pairing.

    Args:
        logits: Predicted logits [batch_size, seq_len, vocab_size]
        targets: Target sequence tokens [batch_size, seq_len]
        structures: List of dot-bracket structure strings (one per sample)
        criterion: Cross-entropy loss function
        mask: Optional mask for valid positions [batch_size, seq_len]
        pairing_weight: Weight for pairing penalty (λ)
        mask_positions: Optional boolean mask of masked/predicted positions [batch_size, seq_len]
            (MDLM: only pairs with at least one masked endpoint are penalized)

    Returns:
        total_loss: Combined loss (L_CE + λ · L_pairing)
        loss_dict: Dictionary with individual loss components
    """
    batch_size, seq_len, vocab_size = logits.shape

    # Standard cross-entropy loss
    logits_flat = logits.reshape(-1, vocab_size)
    targets_flat = targets.reshape(-1)

    # Apply mask if provided
    if mask is not None:
        mask_flat = mask.reshape(-1)
        targets_flat = targets_flat.masked_fill(~mask_flat, -100)

    ce_loss = criterion(logits_flat, targets_flat)

    # Pairing penalty
    pairing_penalty = compute_pairing_penalty(
        logits, structures, pairing_weight, mask_positions=mask_positions
    )

    # Total loss
    total_loss = ce_loss + pairing_penalty

    # Return loss components for logging
    loss_dict = {
        "ce_loss": ce_loss,
        "pairing_penalty": pairing_penalty,
        "total_loss": total_loss,
    }

    return total_loss, loss_dict
