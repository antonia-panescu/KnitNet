"""Graph Neural Network Encoder for RNA structure graphs.

This module implements GNN encoders (GCN, GAT, Graph GPS) for encoding RNA 2D structure
graphs into node-level and graph-level embeddings.
"""

from typing import Literal, Optional

import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv, GCNConv, GPSConv, global_add_pool, global_mean_pool


class GNNEncoder(nn.Module):
    """GNN encoder for RNA structure graphs.

    Encodes RNA secondary structure graphs into node embeddings and a global
    graph embedding. Supports GCN and GAT architectures.

    Args:
        node_in_dim: Input dimension for node features
        edge_in_dim: Input dimension for edge features (for GAT/Graph GPS)
        hidden_dim: Hidden dimension for GNN layers
        n_layers: Number of GNN layers
        gnn_type: Type of GNN ('gcn', 'gat', or 'graph_gps')
        dropout: Dropout rate
        use_residual: Whether to use residual connections
        pooling: Graph-level pooling method ('mean' or 'add')
        gat_heads: Number of attention heads (for GAT/Graph GPS)
    """

    def __init__(
        self,
        node_in_dim: int,
        edge_in_dim: int = 0,
        hidden_dim: int = 128,
        n_layers: int = 3,
        gnn_type: Literal["gcn", "gat", "graph_gps"] = "gcn",
        dropout: float = 0.1,
        use_residual: bool = True,
        pooling: Literal["mean", "add"] = "mean",
        gat_heads: int = 4,
    ) -> None:

        super().__init__()

        self.node_in_dim = node_in_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.gnn_type = gnn_type
        self.use_residual = use_residual
        self.pooling = pooling

        # Input projection to map node features to hidden dimension
        self.node_embedding = nn.Linear(node_in_dim, hidden_dim)

        # Edge feature projection (if using edge features)
        self.use_edge_features = edge_in_dim > 0
        if self.use_edge_features and gnn_type in ("gat", "graph_gps"):
            self.edge_embedding = nn.Linear(edge_in_dim, hidden_dim)

        # GNN layers
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for i in range(n_layers):
            if gnn_type == "gcn":
                self.convs.append(GCNConv(hidden_dim, hidden_dim))
            elif gnn_type == "gat":
                # GAT with multiple heads
                self.convs.append(
                    GATv2Conv(
                        hidden_dim,
                        hidden_dim // gat_heads,
                        heads=gat_heads,
                        dropout=dropout,
                        edge_dim=hidden_dim if self.use_edge_features else None,
                    )
                )
            elif gnn_type == "graph_gps":
                # Graph GPS: combine local message-passing with global attention
                # Use higher dropout for GPS since it has more parameters and global attention
                gps_dropout = dropout * 1.5  # Increase dropout for stability
                self.convs.append(
                    GPSConv(
                        hidden_dim,
                        conv=GATv2Conv(
                            hidden_dim,
                            hidden_dim // gat_heads,
                            heads=gat_heads,
                            dropout=gps_dropout,
                            edge_dim=hidden_dim if self.use_edge_features else None,
                        ),
                        heads=gat_heads,
                        dropout=gps_dropout,
                        attn_kwargs={"dropout": 0.2},  # Explicit attention dropout for stability
                    )
                )
            else:
                raise ValueError(f"Unknown GNN type: {gnn_type}")

            self.norms.append(nn.LayerNorm(hidden_dim))

        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through GNN encoder.

        Args:
            x: Node features [num_nodes, node_in_dim]
            edge_index: Edge connectivity [2, num_edges]
            batch: Batch assignment for each node [num_nodes]
            edge_attr: Edge features [num_edges, edge_in_dim] (optional)

        Returns:
            node_embeddings: Node-level embeddings [num_nodes, hidden_dim]
            graph_embedding: Graph-level embedding [batch_size, hidden_dim]
        """

        # VALIDATION CHECK A: Check node/edge indices (PyG)

        ei = edge_index  # shape [2, E]
        n = x.size(0)  # num_nodes

        assert ei.dtype == torch.long, f"edge_index must be long, got {ei.dtype}"
        min_e = int(ei.min().item())
        max_e = int(ei.max().item())
        if min_e < 0 or max_e >= n:
            print(f"BAD edge_index! min={min_e}, max={max_e}, num_nodes={n}")
            # Print a few offending edges
            bad = (ei < 0) | (ei >= n)
            bad_count = bad.any(dim=0).sum().item()
            print(f"bad edges count: {bad_count}")
            if bad_count > 0:
                bad_edges = ei[:, bad.any(dim=0)]
                print(f"Sample bad edges (first 10): {bad_edges[:, :10]}")
            raise RuntimeError(
                f"edge_index out of bounds: indices in [{min_e}, {max_e}], but num_nodes={n}"
            )

        # Handle batch tensor for single graphs
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        # Project node features to hidden dimension
        h = self.node_embedding(x)
        h = self.activation(h)

        # Process edge features if provided
        edge_emb = None
        if self.use_edge_features and edge_attr is not None:
            edge_emb = self.edge_embedding(edge_attr)

        # Apply GNN layers with residual connections
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            h_in = h

            # Message passing
            if self.gnn_type == "graph_gps":
                # Use GPSConv (combines local GAT with global attention)
                h = conv(
                    h,
                    edge_index,
                    batch=batch,
                    edge_attr=edge_emb if edge_emb is not None else None,
                )
            elif self.gnn_type == "gat" and edge_emb is not None:
                h = conv(h, edge_index, edge_attr=edge_emb)
            else:
                h = conv(h, edge_index)

            # Post-processing
            h = self.dropout(h)
            h = norm(h)

            # Residual connection (skip first layer)
            if self.use_residual and i > 0:
                h = h + h_in

            h = self.activation(h)

        # Stabilize node embeddings before pooling (especially for Graph GPS)
        if self.gnn_type == "graph_gps":
            # Clip extreme values that can occur with global attention
            h = torch.clamp(h, min=-10.0, max=10.0)
            # Apply additional layer normalization for stability
            h = torch.nn.functional.layer_norm(h, normalized_shape=(self.hidden_dim,))

        # Graph-level pooling
        if self.pooling == "mean":
            graph_emb = global_mean_pool(h, batch)
        elif self.pooling == "add":
            graph_emb = global_add_pool(h, batch)
        else:
            raise ValueError(f"Unknown pooling: {self.pooling}")

        # For Graph GPS: check for NaN/Inf in graph embeddings
        # Graph GPS uses global attention which can produce extreme values
        if self.gnn_type == "graph_gps":
            if torch.isnan(graph_emb).any() or torch.isinf(graph_emb).any():
                # Replace NaN/Inf with zeros (will be normalized in model forward)
                graph_emb = torch.where(
                    torch.isnan(graph_emb) | torch.isinf(graph_emb),
                    torch.zeros_like(graph_emb),
                    graph_emb,
                )

        return h, graph_emb
