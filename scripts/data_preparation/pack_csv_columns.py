#!/usr/bin/env python3
"""Dump a dataset's CSV columns into the packed form the DataModule can memory-map.

At RNAcentral scale ``pd.read_csv`` on the 12 GB train split costs about two
minutes and ~38 GB of transient Python string objects, and under DDP every rank
pays it independently -- on every start and on every resume. Packing the columns
once into contiguous byte buffers turns that into a memory-map: the ranks share a
single physical copy, and when the output lives in tmpfs nothing touches the
network filesystem at all.

This is deliberately a separate build step rather than a lazy write inside
``setup()``: four ranks racing to create the same file is a bug waiting to happen,
so training only ever reads.

usage:
    python scripts/data_preparation/pack_csv_columns.py \
        --dataset-dir data/rnacentral-826 \
        --out /dev/shm/$USER/knitnet-cache/rnacentral-826/packed
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.rna_datamodule_diffusion import PackedStrCols  # noqa: E402


def main() -> None:
    """Pack each requested split's CSV columns into memory-mappable buffers."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = parser.parse_args()

    import pandas as pd

    args.out.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        source = args.dataset_dir / f"{split}.csv"
        if not source.exists():
            print(f"[{split}] no {source}, skipping")
            continue
        prefix = str(args.out / split)
        if PackedStrCols.load(prefix) is not None:
            print(f"[{split}] already packed at {prefix}.*")
            continue

        began = time.time()
        # Column order must match `_build_data_list`: structure, sequence, name.
        frame = pd.read_csv(source, usecols=lambda c: c in {"structure", "sequence", "name"})
        columns = [
            frame["structure"].astype(str).tolist(),
            frame["sequence"].astype(str).tolist(),
        ]
        if "name" in frame.columns:
            columns.append(frame["name"].astype(str).tolist())
        rows = len(frame)
        del frame

        packed = PackedStrCols(columns)
        del columns
        packed.save(prefix)
        nbytes = sum(b.nbytes + o.nbytes for b, o in zip(packed._bufs, packed._offs))
        print(
            f"[{split}] {rows:,} rows -> {nbytes / 1e9:.2f} GB packed "
            f"in {time.time() - began:.0f}s"
        )


if __name__ == "__main__":
    main()
