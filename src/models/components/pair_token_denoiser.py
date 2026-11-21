"""Pair-token topology helpers for RNA graph denoising.

The ordinary GraphDenoiser represents every nucleotide as a graph node.  This
module builds the ordered target-pair endpoint topology that direct chemistry
heads and structural-unit tokenization consume.  The construction uses only
target-structure graph features, so it does not expose the native sequence.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PairTokenTopology:
    """Sparse dual-graph topology for one batched nucleotide graph."""

    endpoints: torch.Tensor
    pair_batch: torch.Tensor
    stack_edge_index: torch.Tensor
    crossing_edge_index: torch.Tensor

    @property
    def num_pairs(self) -> int:
        return int(self.endpoints.size(0))


def build_pair_endpoint_topology(
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    batch: torch.Tensor,
) -> PairTokenTopology:
    """Build only pair endpoints for heads that do not message between pairs.

    Direct chemistry heads and structural-unit tokenization need the ordered
    target-pair endpoints but never consume stack/crossing relations.  Avoiding
    per-RNA quadratic relation discovery is especially important for large
    batches.
    """

    if edge_index.ndim != 2 or edge_index.size(0) != 2:
        raise ValueError("edge_index must have shape [2, num_edges]")
    if edge_attr.ndim != 2 or edge_attr.size(0) != edge_index.size(1):
        raise ValueError("edge_attr must have shape [num_edges, edge_features]")
    if edge_attr.size(1) < 2:
        raise ValueError("pair-token denoising requires the v2 base-pair edge indicator")
    source, destination = edge_index
    selected = (edge_attr[:, 1] > 0.5) & (source < destination)
    endpoints = torch.stack([source[selected], destination[selected]], dim=1)
    pair_batch = batch[endpoints[:, 0]]
    if not torch.equal(pair_batch, batch[endpoints[:, 1]]):
        raise ValueError("a base-pair edge cannot cross graph boundaries")
    empty = torch.empty((2, 0), dtype=torch.long, device=edge_index.device)
    return PairTokenTopology(endpoints, pair_batch, empty, empty.clone())

