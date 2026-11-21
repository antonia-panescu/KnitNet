"""Single-sequence, unrelaxed RhoFold+ prediction."""

from __future__ import annotations
import logging
import os
from pathlib import Path
import random
import sys
from .common import file_hash


def validate_predictions(path: Path, sequence: str) -> None:
    """Verify a RhoFold+ PDB's C3' residue sequence and coordinates against ``sequence``.

    Raises:
        ValueError: If the C3' sequence differs from ``sequence`` or a coordinate
            is non-finite.
    """
    coords = []
    bases = []
    seen = set()
    for line in path.read_text().splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and line[12:16].strip() == "C3'":
            key = (line[21:22], line[22:27])
            if key in seen:
                raise ValueError("Duplicate C3' residue in RhoFold prediction")
            seen.add(key)
            bases.append(line[17:20].strip())
            coords.extend(float(line[i : i + 8]) for i in (30, 38, 46))
    import math

    if "".join(bases) != sequence or not all(math.isfinite(x) for x in coords):
        raise ValueError("RhoFold PDB sequence/C3' count or coordinates are invalid")


class RhoFoldPredictor:
    """Single-sequence, unrelaxed RhoFold+ model, loaded once and reused across predictions."""

    def __init__(self, settings: dict):
        """Load RhoFold+ from ``settings['checkpoint']`` in deterministic, eval mode.

        Args:
            settings: Must provide ``repo`` and ``checkpoint``, and may include
                ``threads`` and ``device``.

        Raises:
            RuntimeError: If a CUDA device is requested but unavailable.
        """
        repo = Path(settings["repo"]).resolve()
        sys.path.insert(0, str(repo))
        # No remote services or automatic checkpoint downloads at inference time.
        import numpy as np
        import torch
        from rhofold.rhofold import RhoFold
        from rhofold.config import rhofold_config
        from rhofold.utils.alphabet import get_features

        self.np, self.torch, self.get_features = np, torch, get_features
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_num_threads(int(settings.get("threads", 4)))
        self.device = settings.get("device", "cpu")
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no usable GPU is available")
        self.model = RhoFold(rhofold_config)
        checkpoint = torch.load(settings["checkpoint"], map_location="cpu", weights_only=False)
        self.model.load_state_dict(checkpoint["model"], strict=True)
        self.model.eval().to(self.device)

    def predict(self, sequence: str, directory: Path, seed: int) -> dict:
        """Predict a single-sequence structure with RhoFold+ and write its outputs.

        Args:
            sequence: RNA sequence to fold.
            directory: Directory to write the FASTA, PDB and pLDDT outputs into.
            seed: Seed applied to the Python, NumPy and PyTorch RNGs before prediction.

        Returns:
            A dict with the predicted PDB path, its SHA-256, mean raw pLDDT, and the
            pLDDT array path.
        """
        np, torch = self.np, self.torch
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        directory.mkdir(parents=True, exist_ok=True)
        fasta = directory / "sequence.fasta"
        fasta.write_text(">design\n" + sequence + "\n")
        data = self.get_features(str(fasta), str(fasta))
        with torch.inference_mode():
            outputs = self.model(
                tokens=data["tokens"].to(self.device),
                rna_fm_tokens=data["rna_fm_tokens"].to(self.device),
                seq=data["seq"],
            )
        output = outputs[-1]
        xyz = output["cord_tns_pred"][-1].squeeze(0).detach().cpu().numpy()
        confidence = output["plddt"][0].detach().cpu().numpy()
        if not np.isfinite(xyz).all() or not np.isfinite(confidence).all():
            raise ValueError("Non-finite RhoFold output")
        temporary = directory / "prediction.tmp.pdb"
        final = directory / "unrelaxed_model.pdb"
        self.model.structure_module.converter.export_pdb_file(
            data["seq"],
            xyz,
            path=str(temporary),
            chain_id=None,
            confidence=confidence,
            logger=logging.getLogger("rhofold"),
        )
        validate_predictions(temporary, sequence)
        os.replace(temporary, final)
        np.save(directory / "plddt.npy", confidence)
        return {
            "refolded_pdb": str(final.resolve()),
            "prediction_sha256": file_hash(final),
            "plddt_mean_raw": float(np.mean(confidence)),
            "plddt_path": str((directory / "plddt.npy").resolve()),
        }
