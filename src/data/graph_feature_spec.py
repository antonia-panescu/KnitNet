"""Checkpoint-faithful GraphDenoiser featurization specifications."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

from src.utils.rna_utils import (
    DEFAULT_DISTANCE_BOUNDARIES,
    ENERGETIC_SIZE_FEATURE_DIM,
    GEOMETRIC_SCALAR_FEATURE_DIM,
    TOPO_EDGE_FEATURE_DIM,
)


@dataclass(frozen=True)
class GraphFeatureSpec:
    """All structure-graph settings needed to reproduce a checkpoint input."""

    arm: str
    node_dim: int
    edge_dim: int
    lap_pe_k: int = 8
    concat_lap_pe: bool = True
    pe_feature_type: str = "laplacian"
    include_scalar_pos: bool = True
    include_element_type: bool = False
    include_stem_position: bool = False
    distance_boundaries: tuple[int, ...] = tuple(DEFAULT_DISTANCE_BOUNDARIES)
    add_rwse: bool = False
    rwse_k: int = 16
    add_topo_edges: bool = False
    add_geometric_scalars: bool = False
    add_energetic_sizes: bool = False

    @property
    def dataset_kwargs(self) -> dict[str, Any]:
        """Return the featurization fields as dataset-constructor keyword arguments."""

        return {
            "lap_pe_k": self.lap_pe_k,
            "concat_lap_pe": self.concat_lap_pe,
            "pe_feature_type": self.pe_feature_type,
            "include_scalar_pos": self.include_scalar_pos,
            "include_element_type": self.include_element_type,
            "include_stem_position": self.include_stem_position,
            "distance_boundaries": list(self.distance_boundaries),
            "add_rwse": self.add_rwse,
            "rwse_k": self.rwse_k,
            "add_topo_edges": self.add_topo_edges,
            "add_geometric_scalars": self.add_geometric_scalars,
            "add_energetic_sizes": self.add_energetic_sizes,
        }

    def to_dict(self) -> dict[str, Any]:
        """Return the spec as a plain dictionary, with distance boundaries as a list."""

        payload = asdict(self)
        payload["distance_boundaries"] = list(self.distance_boundaries)
        return payload

    def validate_dimensions(self) -> None:
        """Raise ValueError if the declared node/edge dims do not match this config.

        Recomputes the expected node and edge feature widths from the enabled feature
        flags and compares them against ``node_dim``/``edge_dim``.
        """

        expected_node_dim = 6 + int(self.include_scalar_pos)
        if self.concat_lap_pe:
            expected_node_dim += self.lap_pe_k
        if self.include_element_type:
            expected_node_dim += 6
        if self.include_stem_position:
            expected_node_dim += 1
        if self.add_rwse:
            expected_node_dim += self.rwse_k
        if self.add_geometric_scalars:
            expected_node_dim += GEOMETRIC_SCALAR_FEATURE_DIM
        if self.add_energetic_sizes:
            expected_node_dim += ENERGETIC_SIZE_FEATURE_DIM

        expected_edge_dim = 2 + len(self.distance_boundaries) + 1 + 1
        if self.add_topo_edges:
            expected_edge_dim += TOPO_EDGE_FEATURE_DIM

        if expected_node_dim != self.node_dim or expected_edge_dim != self.edge_dim:
            raise ValueError(
                "Checkpoint feature metadata does not match model dimensions: "
                f"declared={self.node_dim}/{self.edge_dim}, "
                f"constructed={expected_node_dim}/{expected_edge_dim}, "
                f"arm={self.arm}"
            )


def _graph_dimensions(state_dict: Mapping[str, Any]) -> tuple[int, int]:
    """Infer node and edge feature dimensions from checkpoint state-dict tensor shapes."""

    struct_projection = state_dict.get("net.struct_proj.weight")
    if struct_projection is None:
        raise ValueError("Checkpoint is not a GraphDenoiser: missing net.struct_proj.weight")
    node_dim = int(struct_projection.shape[1]) + 5
    edge_embedding = state_dict.get("net.denoiser.edge_embedding.weight")
    if edge_embedding is None:
        # PairTokenInteractionEncoder wraps the unchanged nucleotide encoder;
        # checkpoints therefore retain the same feature contract one level
        # deeper in the state dict.
        edge_embedding = state_dict.get("net.denoiser.nucleotide_encoder.edge_embedding.weight")
    if edge_embedding is None:
        for key in (
            "net.denoiser.backbone.edge_embedding.weight",
            "net.denoiser.relation_bias.weight",
            "net.denoiser.backbone.relation_bias.weight",
            "net.denoiser.transformer.relation_bias.weight",
        ):
            edge_embedding = state_dict.get(key)
            if edge_embedding is not None:
                break
    edge_dim = int(edge_embedding.shape[1]) if edge_embedding is not None else 0
    return node_dim, edge_dim


def graph_feature_spec_from_checkpoint(
    checkpoint: Mapping[str, Any],
) -> GraphFeatureSpec:
    """Infer and validate graph featurization from saved checkpoint metadata."""

    node_dim, edge_dim = _graph_dimensions(checkpoint["state_dict"])
    metadata = dict(checkpoint.get("datamodule_hyper_parameters", {}) or {})

    if not metadata:
        known = {
            (15, 13): "a0",
            (36, 18): "union",
            (52, 18): "energ",
        }
        arm = known.get((node_dim, edge_dim))
        if arm is None:
            raise ValueError(
                "Cannot infer graph featurization for checkpoint dimensions "
                f"{node_dim}/{edge_dim}; saved datamodule metadata is absent"
            )
        metadata = {
            "add_rwse": arm in {"union", "energ"},
            "add_topo_edges": arm in {"union", "energ"},
            "add_geometric_scalars": arm in {"union", "energ"},
            "add_energetic_sizes": arm == "energ",
        }

    add_rwse = bool(metadata.get("add_rwse", False))
    add_topo = bool(metadata.get("add_topo_edges", False))
    add_geom = bool(metadata.get("add_geometric_scalars", False))
    add_energ = bool(metadata.get("add_energetic_sizes", False))
    if add_rwse and add_topo and add_geom:
        arm = "energ" if add_energ else "union"
    elif not any((add_rwse, add_topo, add_geom, add_energ)):
        arm = "a0"
    else:
        arm = "custom"

    boundaries = metadata.get("distance_buckets", DEFAULT_DISTANCE_BOUNDARIES)
    spec = GraphFeatureSpec(
        arm=arm,
        node_dim=node_dim,
        edge_dim=edge_dim,
        lap_pe_k=int(metadata.get("lap_pe_k", 8)),
        concat_lap_pe=bool(metadata.get("concat_lap_pe", True)),
        pe_feature_type=str(metadata.get("pe_feature_type", "laplacian")),
        include_scalar_pos=bool(metadata.get("include_scalar_pos", True)),
        include_element_type=bool(metadata.get("include_element_type", False)),
        include_stem_position=bool(metadata.get("include_stem_position", False)),
        distance_boundaries=tuple(int(value) for value in boundaries),
        add_rwse=add_rwse,
        rwse_k=int(metadata.get("rwse_k", 16)),
        add_topo_edges=add_topo,
        add_geometric_scalars=add_geom,
        add_energetic_sizes=add_energ,
    )
    spec.validate_dimensions()
    return spec
