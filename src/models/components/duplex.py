"""GraphGPS denoiser with a six-way target-pair head."""

from __future__ import annotations

from typing import Optional

import torch

import torch.nn as nn

import torch.nn.functional as F


from .graph_denoiser_model import (
    ATOMIC_WC_WOBBLE_ROLLOUT,
    WOBBLE_PAIRS,
    GraphDenoiserModel,
)

from .pair_token_denoiser import PairTokenTopology, build_pair_endpoint_topology

_PAIR_CLASS = torch.tensor(
    [
        [-1, -1, -1, 0],  # AU
        [-1, -1, 3, -1],  # CG
        [-1, 2, -1, 4],  # GC, GU
        [1, -1, 5, -1],  # UA, UG
    ],
    dtype=torch.long,
)


class DirectPairHeadEncoder(nn.Module):
    """Add a direct six-way chemistry head without pair-node message passing."""

    def __init__(self, backbone: nn.Module, hidden_dim: int, dropout: float = 0.1) -> None:
        """Wrap the backbone encoder and build the pair readout and chemistry head."""
        super().__init__()
        self.backbone = backbone
        self.hidden_dim = hidden_dim
        pair_hidden = max(hidden_dim // 2, 32)
        self.pair_readout = nn.Sequential(
            nn.Linear(4 * hidden_dim, pair_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(pair_hidden, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.pair_chemistry_head = nn.Linear(hidden_dim, 6)
        self.last_topology: Optional[PairTokenTopology] = None
        self.last_pair_logits: Optional[torch.Tensor] = None

    def _pair_tokens(
        self, node_embeddings: torch.Tensor, topology: PairTokenTopology
    ) -> torch.Tensor:
        if topology.num_pairs == 0:
            return node_embeddings.new_empty((0, self.hidden_dim))
        left = node_embeddings[topology.endpoints[:, 0]]
        right = node_embeddings[topology.endpoints[:, 1]]
        return self.pair_readout(
            torch.cat([left, right, left * right, torch.abs(left - right)], dim=-1)
        )

    def forward(self, x, edge_index, batch=None, edge_attr=None):
        """Run the backbone encoder and cache six-way pair-chemistry logits."""
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        if edge_attr is None:
            raise ValueError("direct pair denoising requires edge_attr")
        nodes, graph = self.backbone(x, edge_index, batch, edge_attr)
        topology = build_pair_endpoint_topology(edge_index, edge_attr, batch)
        pair_embeddings = self._pair_tokens(nodes, topology)
        self.last_topology = topology
        self.last_pair_logits = self.pair_chemistry_head(pair_embeddings)
        return nodes, graph


class _DirectPairPolicyMixin:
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
        """Return dense per-position log-probs for the six-way pair actions.

        Uses the pair logits cached by the denoiser's last forward call and
        validates that they were produced for the current graph.
        """
        del node_embeddings
        if edge_index is None or edge_attr is None or batch is None or seq_len is None:
            raise ValueError("direct pair actions require graph tensors")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        logits = self.denoiser.last_pair_logits
        topology = self.denoiser.last_topology
        if logits is None or topology is None:
            raise RuntimeError("direct pair logits were not produced by the denoiser")
        current = build_pair_endpoint_topology(edge_index, edge_attr, batch)
        if not torch.equal(current.endpoints, topology.endpoints):
            raise RuntimeError("cached pair logits do not match the current graph")
        pair_log_probs = F.log_softmax(logits / float(temperature), dim=-1)
        dense = nucleotide_log_probs.new_zeros(
            nucleotide_log_probs.size(0), seq_len, len(WOBBLE_PAIRS)
        )
        if not topology.num_pairs:
            return dense
        counts = torch.bincount(batch, minlength=nucleotide_log_probs.size(0))
        offsets = torch.zeros_like(counts)
        offsets[1:] = counts[:-1].cumsum(0)
        left = topology.endpoints[:, 0] - offsets[topology.pair_batch]
        right = topology.endpoints[:, 1] - offsets[topology.pair_batch]
        dense[topology.pair_batch, left] = pair_log_probs
        dense[topology.pair_batch, right] = pair_log_probs
        encoded_partner = torch.full_like(partner_index, -1)
        encoded_partner[topology.pair_batch, left] = right
        encoded_partner[topology.pair_batch, right] = left
        valid = partner_index >= 0
        if not torch.equal(encoded_partner[valid], partner_index[valid]):
            raise ValueError("structure strings and graph pair edges disagree")
        return dense

    def _add_pair_objective(
        self,
        outputs: dict[str, torch.Tensor],
        seq: torch.Tensor,
        batch: torch.Tensor,
        loss_weight: float,
    ) -> dict[str, torch.Tensor]:
        """Add the weighted six-way pair-chemistry cross-entropy loss to outputs."""
        topology = self.denoiser.last_topology
        pair_logits = self.denoiser.last_pair_logits
        zero = outputs["loss"].new_zeros(())
        if topology is None or pair_logits is None or not topology.num_pairs:
            outputs.update(
                pair_token_loss=zero,
                valid_pair_tokens=zero,
                invalid_pair_tokens=zero,
                supervised_pair_tokens=zero,
            )
            return outputs
        counts = torch.bincount(batch, minlength=seq.size(0))
        offsets = torch.zeros_like(counts)
        offsets[1:] = counts[:-1].cumsum(0)
        left = topology.endpoints[:, 0] - offsets[topology.pair_batch]
        right = topology.endpoints[:, 1] - offsets[topology.pair_batch]
        clean = seq.long().clamp(min=0, max=self.vocab_size - 1)
        target = _PAIR_CLASS.to(seq.device)[
            clean[topology.pair_batch, left], clean[topology.pair_batch, right]
        ]
        valid = target >= 0
        mask = outputs["mask_positions"]
        supervised = valid & mask[topology.pair_batch, left] & mask[topology.pair_batch, right]
        if bool(supervised.any()):
            ce = F.cross_entropy(pair_logits[supervised], target[supervised], reduction="none")
            ce = ce * outputs["_elbo_weight"][topology.pair_batch[supervised]]
            pair_loss = ce.mean()
            outputs["loss"] = outputs["loss"] + float(loss_weight) * pair_loss
        else:
            pair_loss = zero
        outputs.update(
            pair_token_loss=pair_loss,
            valid_pair_tokens=valid.sum().to(zero.dtype),
            invalid_pair_tokens=(~valid).sum().to(zero.dtype),
            supervised_pair_tokens=supervised.sum().to(zero.dtype),
        )
        return outputs

    @torch.no_grad()
    def generate(self, *args, rollout_mode=ATOMIC_WC_WOBBLE_ROLLOUT, **kwargs):
        """Generate sequences, defaulting to the atomic WC/wobble rollout mode."""
        return super().generate(*args, rollout_mode=rollout_mode, **kwargs)

    def generate_with_logprobs(self, *args, rollout_mode=ATOMIC_WC_WOBBLE_ROLLOUT, **kwargs):
        """Generate with log-probs, defaulting to the atomic WC/wobble rollout mode."""
        return super().generate_with_logprobs(*args, rollout_mode=rollout_mode, **kwargs)


class DirectPairGraphDenoiserModel(_DirectPairPolicyMixin, GraphDenoiserModel):
    """Small GraphGPS with a non-lifted direct pair chemistry head."""

    def __init__(self, *args, pair_token_loss_weight=1.0, pair_head_dropout=0.1, **kwargs):
        """Wrap the base denoiser with a direct pair chemistry head."""
        super().__init__(*args, **kwargs)
        self.denoiser = DirectPairHeadEncoder(
            self.denoiser, self.hidden_dim, dropout=pair_head_dropout
        )
        self.pair_token_loss_weight = float(pair_token_loss_weight)

    def forward(self, *args, **kwargs):
        """Run the base forward pass and add the pair-chemistry loss term."""
        outputs = super().forward(*args, **kwargs)
        seq = kwargs.get("seq")
        x = kwargs.get("x")
        batch = kwargs.get("batch")
        if seq is None:
            raise ValueError("direct pair training requires seq")
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        return self._add_pair_objective(outputs, seq, batch, self.pair_token_loss_weight)
