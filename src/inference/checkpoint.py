"""Load and export the pretrained KnitNet generator checkpoint."""

from pathlib import Path

import torch

from src.data.graph_feature_spec import graph_feature_spec_from_checkpoint
from src.models.components.duplex import DirectPairGraphDenoiserModel
from src.models.rna_module import RNAInverseDesignModule

ARCHITECTURE = {
    "node_in_dim": 36,
    "edge_in_dim": 18,
    "hidden_dim": 512,
    "n_layers": 12,
    "gnn_type": "graph_gps",
    "gat_heads": 8,
    "vocab_size": 4,
}


def load_checkpoint(path: str | Path, device: str = "cpu"):
    """Load the release format, requiring every model tensor to match."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "knitnet-inference-v1":
        raise ValueError("Use the exported KnitNet inference checkpoint.")
    if checkpoint["architecture"] != ARCHITECTURE:
        raise ValueError("Checkpoint architecture differs from the released KnitNet generator.")
    feature_spec = graph_feature_spec_from_checkpoint(checkpoint)
    model = RNAInverseDesignModule(
        net=DirectPairGraphDenoiserModel(**checkpoint["architecture"]),
        optimizer=torch.optim.AdamW,
        scheduler=None,
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval().to(device), feature_spec


def export_checkpoint(source: str | Path, destination: str | Path):
    """Export a trusted training checkpoint without training or path metadata."""
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    if int(checkpoint.get("global_step", -1)) != 802294:
        raise ValueError("Expected the paper checkpoint at optimizer step 802294.")
    spec = graph_feature_spec_from_checkpoint(checkpoint)
    metadata = dict(spec.dataset_kwargs)
    # The checkpoint reader uses the datamodule's field name.
    metadata["distance_buckets"] = metadata.pop("distance_boundaries", spec.distance_boundaries)
    payload = {
        "format": "knitnet-inference-v1",
        "architecture": ARCHITECTURE,
        "global_step": 802294,
        "datamodule_hyper_parameters": metadata,
        "state_dict": {
            name: value.detach().cpu() for name, value in checkpoint["state_dict"].items()
        },
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, destination)
    restored = torch.load(destination, map_location="cpu", weights_only=True)
    if restored["state_dict"].keys() != checkpoint["state_dict"].keys():
        raise RuntimeError("Inference export changed checkpoint keys.")
    for name, original in checkpoint["state_dict"].items():
        if not torch.equal(original.cpu(), restored["state_dict"][name]):
            raise RuntimeError(f"Inference export changed tensor {name}.")
    if graph_feature_spec_from_checkpoint(restored) != spec:
        raise RuntimeError("Inference export changed graph features.")
    return payload
