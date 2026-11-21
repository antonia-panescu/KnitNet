"""Fold one RNAcentral FASTA chunk with RibonanzaNet and write a CSV.

Reads a FASTA file of same-alphabet RNA sequences (produced by
rnacentral_download_filter.sh), groups sequences by length (required by
predict_structures_batch), folds each group with RibonanzaNet, and writes
a CSV with columns: name, sequence, structure.

Usage:
    python scripts/data_preparation/rnacentral_fold_chunk.py \\
        --chunk    /path/to/chunks/chunk_042.fasta \\
        --output   /path/to/rnacentral_oracle/chunk_042.csv \\
        [--device  cuda] \\
        [--fold-batch-size 64]
"""

import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path


def _find_project_root() -> Path:
    """Walk up from this file to find the directory containing arnie_file.txt."""
    candidate = Path(__file__).resolve().parent
    for _ in range(10):
        if (candidate / "arnie_file.txt").exists():
            return candidate
        candidate = candidate.parent
    raise RuntimeError("Cannot locate project root (no arnie_file.txt found in parents).")


def _setup_env(project_root: Path) -> None:
    """Add project root to sys.path and export ARNIEFILE."""
    root_str = str(project_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    arnie_path = project_root / "arnie_file.txt"
    if arnie_path.exists():
        os.environ.setdefault("ARNIEFILE", str(arnie_path))


def _read_fasta(fasta_path: Path) -> list[tuple[str, str]]:
    """Return list of (name, sequence) from a FASTA file.

    The name is the header stripped of the leading '>' and any trailing
    whitespace.  Sequences are upper-cased and T→U-converted.
    """
    records: list[tuple[str, str]] = []
    name = None
    parts: list[str] = []

    with open(fasta_path) as fh:
        for raw_line in fh:
            line = raw_line.rstrip("\n")
            if line.startswith(">"):
                if name is not None:
                    records.append((name, "".join(parts).upper().replace("T", "U")))
                name = line[1:].split()[0]  # URS accession only
                parts = []
            else:
                parts.append(line)
        if name is not None:
            records.append((name, "".join(parts).upper().replace("T", "U")))

    return records


def _fold_all(
    records: list[tuple[str, str]],
    device: str,
    fold_batch_size: int,
    predict_fn,
) -> list[str]:
    """Fold all sequences grouped by length (required by predict_structures_batch).

    Returns structures aligned to records order.
    """
    length_to_indices: dict[int, list[int]] = defaultdict(list)
    for idx, (_, seq) in enumerate(records):
        length_to_indices[len(seq)].append(idx)

    predicted = [""] * len(records)
    seqs = [seq for _, seq in records]
    processed = 0

    for seq_len in sorted(length_to_indices):
        indices = length_to_indices[seq_len]
        batch_seqs = [seqs[i] for i in indices]
        preds = predict_fn(batch_seqs, device=device, fold_batch_size=fold_batch_size)
        for row_idx, pred in zip(indices, preds):
            predicted[row_idx] = pred
        processed += len(indices)
        if processed % 10000 == 0 or processed == len(records):
            print(f"  Folded {processed}/{len(records)} sequences...")

    return predicted


def main() -> None:
    """Entry point: fold one chunk and write CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk", required=True, help="Input FASTA chunk file")
    parser.add_argument("--output", required=True, help="Output CSV file (name,sequence,structure)")
    parser.add_argument("--device", default="cuda", help="Torch device (default: cuda)")
    parser.add_argument(
        "--fold-batch-size",
        type=int,
        default=0,
        help="RibonanzaNet sequences per forward pass (0=auto, default: 0)",
    )
    args = parser.parse_args()

    project_root = _find_project_root()
    _setup_env(project_root)

    # Import after sys.path setup
    from src.utils.rna_utils import predict_structures_batch

    chunk_path = Path(args.chunk)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[fold_chunk] Chunk   : {chunk_path}")
    print(f"[fold_chunk] Output  : {output_path}")
    print(f"[fold_chunk] Device  : {args.device}")
    bs = args.fold_batch_size if args.fold_batch_size > 0 else "auto"
    print(f"[fold_chunk] Batch   : {bs}")

    records = _read_fasta(chunk_path)
    print(f"[fold_chunk] Loaded  : {len(records)} sequences")

    if not records:
        print("[fold_chunk] Empty chunk — writing empty CSV and exiting.")
        output_path.write_text("name,sequence,structure\n")
        return

    structures = _fold_all(records, args.device, args.fold_batch_size, predict_structures_batch)

    # Write CSV (no pandas dependency — avoids import overhead for large chunks)
    import csv

    with open(output_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["name", "sequence", "structure"])
        for (name, seq), struct in zip(records, structures):
            writer.writerow([name, seq, struct])

    print(f"[fold_chunk] Wrote   : {len(records)} rows → {output_path}")


if __name__ == "__main__":
    main()
