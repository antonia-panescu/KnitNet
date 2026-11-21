"""Package evaluation panels, frozen ablation roots, and the distributed model weights.

Each archive is also written as numbered parts no larger than ``--part-mib`` so that the
parts fit within the per-file limit of a Git host. ``cat`` joins them again.
"""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[2]
ARCHIVES = (
    "evaluation-data.zip",
    "knitnet_generator_36M.zip",
    "ablation-initialization.zip",
)


def digest(path):
    """Return the SHA-256 hex digest of the file at ``path``."""
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def write_parts(archive, part_bytes):
    """Split ``archive`` into fixed-size part files and return their metadata."""
    parts = []
    with archive.open("rb") as handle:
        for index, block in enumerate(iter(lambda: handle.read(part_bytes), b""), start=1):
            part = archive.with_name(f"{archive.name}.part-{index:02d}")
            with part.open("xb") as destination:
                destination.write(block)
            parts.append(
                {"name": part.name, "bytes": len(block), "sha256": hashlib.sha256(block).hexdigest()}
            )
    return parts


def main():
    """Validate registered assets, package requested archives, and write a manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archives", nargs="+", choices=ARCHIVES, default=list(ARCHIVES))
    parser.add_argument("--part-mib", type=int, default=45)
    args = parser.parse_args()
    output = ROOT / args.output
    panels = json.loads((ROOT / "data/evaluation/manifest.json").read_text())
    checkpoint = json.loads((ROOT / "configs/checkpoint.json").read_text())
    protocol = json.loads((ROOT / "configs/ablation500_protocol.json").read_text())
    roots = protocol["source_roots"]
    registered = {
        "evaluation-data.zip": list(panels.values()),
        "knitnet_generator_36M.zip": [checkpoint],
        "ablation-initialization.zip": [roots],
    }
    # Members are checkout-relative paths, or (source, archive name) pairs. The weight
    # archives hold only files absent from Git, so extraction never meets a tracked file.
    members = {
        "evaluation-data.zip": [
            *(entry["path"] for entry in panels.values()),
            "data/evaluation/manifest.json",
            "data/evaluation/ablation500_selection.json",
        ],
        "knitnet_generator_36M.zip": [checkpoint["path"]],
        "ablation-initialization.zip": [roots["path"]],
    }
    for name in args.archives:
        for entry in registered[name]:
            if digest(ROOT / entry["path"]) != entry["sha256"]:
                raise ValueError(f"Unregistered asset bytes: {entry['path']}")
    for path in [output / "assets.json", output / "SHA256SUMS"]:
        if path.exists():
            raise FileExistsError(path)
    for name in args.archives:
        if any(output.glob(f"{name}*")):
            raise FileExistsError(output / name)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name in args.archives:
        target = output / name
        with ZipFile(target, "x", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for member in members[name]:
                source, arcname = (member, member) if isinstance(member, str) else member
                archive.write(ROOT / source, arcname=arcname)
        with ZipFile(target) as archive:
            if archive.testzip() is not None:
                raise RuntimeError(f"Archive validation failed: {name}")
        manifest[name] = {
            "bytes": target.stat().st_size,
            "sha256": digest(target),
            "parts": write_parts(target, args.part_mib * 1024 * 1024),
        }
    (output / "assets.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "SHA256SUMS").write_text(
        "".join(f"{entry['sha256']}  {name}\n" for name, entry in manifest.items())
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
