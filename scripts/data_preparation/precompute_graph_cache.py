#!/usr/bin/env python3
"""Precompute the structure-derived graph cache read by ``src/data/rna_graph_cache.py``.

Every feature the dataset builds except the nucleotide one-hot is a pure function
of the dot-bracket string: the adjacency, the Laplacian PE, the RWSE block, the
topological edge features, the geometric scalars and the energetic loop
sizes.  Computing them inside the DataLoader costs 39 ms per item, so feeding
four H200s on the fly would need ~300 cores.  Cached, the same item costs about
0.05 ms and a handful of workers keeps every GPU busy.

The cache is written as flat memory-mapped blocks so DataLoader workers share one
copy through the page table instead of each holding their own:

    <out>/<split>/
        meta.json          feature flags + row/node/edge totals (the reader
                           refuses a cache whose flags disagree with its config)
        node_offsets.npy   int64 [rows+1]   cumulative node counts
        edge_offsets.npy   int64 [rows+1]   cumulative edge counts
        lap_pe.f16         [total_nodes, lap_pe_k]
        rwse.f16           [total_nodes, rwse_k]
        geom.f16           [total_nodes, 5]
        energ.f16          [total_nodes, 16]
        paired.u8          [total_nodes]
        edge_index.i16     [total_edges, 2]    node ids fit int16 (length <= 512)
        bp_layer.u8        [total_edges]       0 = not a pair, else bracket layer
        topo.f16           [total_edges, 5]
        shards/<start>.done

Writing is sharded and resumable: a shard that already has its marker is skipped,
so an interrupted build continues where it stopped rather than starting over.

usage:
    python scripts/data_preparation/precompute_graph_cache.py \
        --dataset-dir data/rnacentral-826 \
        --out /dev/shm/$USER/knitnet-cache/rnacentral-826 \
        --splits train val test --workers 64
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Keep every worker single-threaded: the parallelism is across structures, and
# an uncapped BLAS pool inside 64 workers thrashes rather than helps.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import torch  # noqa: E402

torch.set_num_threads(1)

from src.utils.rna_utils import (  # noqa: E402
    ENERGETIC_SIZE_FEATURE_DIM,
    GEOMETRIC_SCALAR_FEATURE_DIM,
    TOPO_EDGE_FEATURE_DIM,
    compute_laplacian_pe,
    compute_rwse,
    energetic_size_node_features,
    geometric_scalar_node_features,
    parse_dbn_multi,
    structure_to_adjacency_v2,
    topological_edge_features,
)

# Set by the parent before forking; workers inherit them copy-on-write.
_STRUCTURES: "PackedStructures | None" = None
_PATHS: dict | None = None
_META: dict | None = None


class PackedStructures:
    """Dot-bracket strings in one contiguous uint8 buffer.

    A Python list of 21.6M strings is ~2 GB of objects whose refcounts every
    forked worker would dirty, breaking copy-on-write. One buffer plus offsets
    stays shared.
    """

    def __init__(self, values: List[str]) -> None:
        encoded = [v.encode() for v in values]
        self.offsets = np.zeros(len(encoded) + 1, dtype=np.int64)
        np.cumsum([len(e) for e in encoded], out=self.offsets[1:])
        self.buffer = np.frombuffer(b"".join(encoded), dtype=np.uint8)

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, i: int) -> str:
        return self.buffer[self.offsets[i] : self.offsets[i + 1]].tobytes().decode()


def _open_blocks(paths: dict, meta: dict, mode: str) -> dict:
    """Open every block as a memmap. ``mode='r+'`` for writing, ``'r'`` to read."""
    nodes, edges = meta["total_nodes"], meta["total_edges"]
    spec = {
        "lap_pe": (np.float16, (nodes, meta["lap_pe_k"])),
        "rwse": (np.float16, (nodes, meta["rwse_k"])),
        "geom": (np.float16, (nodes, GEOMETRIC_SCALAR_FEATURE_DIM)),
        "energ": (np.float16, (nodes, ENERGETIC_SIZE_FEATURE_DIM)),
        "paired": (np.uint8, (nodes,)),
        "edge_index": (np.int16, (edges, 2)),
        "bp_layer": (np.uint8, (edges,)),
        "topo": (np.float16, (edges, TOPO_EDGE_FEATURE_DIM)),
    }
    return {
        name: np.memmap(paths[name], dtype=dtype, mode=mode, shape=shape)
        for name, (dtype, shape) in spec.items()
    }


def _init_worker(structures: PackedStructures, paths: dict, meta: dict) -> None:
    global _STRUCTURES, _PATHS, _META
    _STRUCTURES, _PATHS, _META = structures, paths, meta


def _row_sizes(structure: str) -> Tuple[int, int]:
    """(nodes, edges) for one structure, without building the graph.

    ``structure_to_adjacency_v2`` emits both directions of every backbone step
    and every base pair, so the count is exact rather than an estimate.
    """
    length = len(structure)
    _, pairs, _ = parse_dbn_multi(structure)
    return length, 2 * max(length - 1, 0) + 2 * len(pairs)


def _size_chunk(bounds: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    start, stop = bounds
    n = np.empty(stop - start, dtype=np.int64)
    e = np.empty(stop - start, dtype=np.int64)
    for k, i in enumerate(range(start, stop)):
        n[k], e[k] = _row_sizes(_STRUCTURES[i])
    return n, e


def _build_shard(bounds: Tuple[int, int]) -> Tuple[int, int, float]:
    """Compute and write every block for rows [start, stop). Returns (start, rows, seconds)."""
    start, stop = bounds
    marker = Path(_PATHS["shards"]) / f"{start:012d}.done"
    if marker.exists():
        return start, 0, 0.0

    began = time.time()
    node_off = np.load(_PATHS["node_offsets"], mmap_mode="r")
    edge_off = np.load(_PATHS["edge_offsets"], mmap_mode="r")
    blocks = _open_blocks(_PATHS, _META, "r+")
    lap_pe_k, rwse_k = _META["lap_pe_k"], _META["rwse_k"]

    for i in range(start, stop):
        structure = _STRUCTURES[i]
        length = len(structure)
        a, b = int(node_off[i]), int(node_off[i + 1])
        ea, eb = int(edge_off[i]), int(edge_off[i + 1])

        edge_index, pairs = structure_to_adjacency_v2(structure)
        _, _, paired = parse_dbn_multi(structure)

        blocks["lap_pe"][a:b] = compute_laplacian_pe(edge_index, length, k=lap_pe_k).numpy()
        blocks["rwse"][a:b] = compute_rwse(edge_index, length, k=rwse_k).numpy()
        blocks["geom"][a:b] = geometric_scalar_node_features(structure).numpy()
        blocks["energ"][a:b] = energetic_size_node_features(structure).numpy()
        blocks["paired"][a:b] = np.asarray(paired, dtype=np.uint8)

        if eb > ea:
            blocks["edge_index"][ea:eb] = edge_index.numpy().T.astype(np.int16)
            # A base pair's bracket layer is 1..4, so a single byte carries both
            # "is this a pair" and which layer it came from; 0 means backbone.
            layer = np.zeros(eb - ea, dtype=np.uint8)
            if pairs:
                lookup = {(min(i_, j_), max(i_, j_)): lay for i_, j_, lay in pairs}
                src = edge_index[0].numpy()
                dst = edge_index[1].numpy()
                lo = np.minimum(src, dst)
                hi = np.maximum(src, dst)
                for k in range(len(layer)):
                    hit = lookup.get((int(lo[k]), int(hi[k])))
                    if hit is not None:
                        layer[k] = hit
            blocks["bp_layer"][ea:eb] = layer
            blocks["topo"][ea:eb] = topological_edge_features(edge_index, pairs, structure).numpy()

    for block in blocks.values():
        block.flush()
    del blocks
    marker.write_text("")
    return start, stop - start, time.time() - began


def _split_paths(root: Path) -> dict:
    return {
        "root": root,
        "meta": root / "meta.json",
        "node_offsets": root / "node_offsets.npy",
        "edge_offsets": root / "edge_offsets.npy",
        "lap_pe": root / "lap_pe.f16",
        "rwse": root / "rwse.f16",
        "geom": root / "geom.f16",
        "energ": root / "energ.f16",
        "paired": root / "paired.u8",
        "edge_index": root / "edge_index.i16",
        "bp_layer": root / "bp_layer.u8",
        "topo": root / "topo.f16",
        "shards": root / "shards",
    }


def _allocate(path: Path, nbytes: int) -> None:
    """Create a sparse file of the right size, so tmpfs allocates pages only when written."""
    if path.exists() and path.stat().st_size == nbytes:
        return
    with open(path, "wb") as handle:
        handle.truncate(nbytes)


def build_split(
    dataset_dir: Path,
    out_root: Path,
    split: str,
    lap_pe_k: int,
    rwse_k: int,
    workers: int,
    shard_rows: int,
    max_rows: int | None,
) -> None:
    """Build the on-disk graph cache for one split.

    Computes exact node/edge offsets in a first pass, allocates the memory-mapped
    output blocks, then fills them shard by shard, skipping shards already marked done.
    """
    source = dataset_dir / f"{split}.csv"
    if not source.exists():
        print(f"[{split}] no {source}, skipping")
        return

    import pandas as pd

    root = out_root / split
    root.mkdir(parents=True, exist_ok=True)
    paths = _split_paths(root)
    paths["shards"].mkdir(exist_ok=True)

    print(f"[{split}] reading {source} ...", flush=True)
    began = time.time()
    frame = pd.read_csv(source, usecols=["structure"])
    if max_rows is not None:
        frame = frame.iloc[:max_rows]
    structures = PackedStructures(frame["structure"].astype(str).tolist())
    del frame
    rows = len(structures)
    print(f"[{split}] {rows:,} structures read in {time.time() - began:.0f}s", flush=True)

    context = mp.get_context("fork")

    # --- pass 1: exact node/edge counts -> offsets --------------------------
    if paths["meta"].exists():
        meta = json.loads(paths["meta"].read_text())
        if meta.get("rows") != rows:
            raise RuntimeError(
                f"[{split}] existing cache holds {meta.get('rows'):,} rows but the CSV has "
                f"{rows:,}; delete {root} to rebuild rather than mixing two corpora"
            )
        print(f"[{split}] reusing offsets from a previous run", flush=True)
    else:
        began = time.time()
        chunks = [(i, min(i + 200_000, rows)) for i in range(0, rows, 200_000)]
        with context.Pool(
            workers, initializer=_init_worker, initargs=(structures, paths, None)
        ) as pool:
            sizes = pool.map(_size_chunk, chunks)
        node_counts = np.concatenate([s[0] for s in sizes])
        edge_counts = np.concatenate([s[1] for s in sizes])
        node_off = np.zeros(rows + 1, dtype=np.int64)
        edge_off = np.zeros(rows + 1, dtype=np.int64)
        np.cumsum(node_counts, out=node_off[1:])
        np.cumsum(edge_counts, out=edge_off[1:])
        np.save(paths["node_offsets"], node_off)
        np.save(paths["edge_offsets"], edge_off)
        meta = {
            "split": split,
            "rows": rows,
            "total_nodes": int(node_off[-1]),
            "total_edges": int(edge_off[-1]),
            "lap_pe_k": lap_pe_k,
            "rwse_k": rwse_k,
            "geom_dim": GEOMETRIC_SCALAR_FEATURE_DIM,
            "energ_dim": ENERGETIC_SIZE_FEATURE_DIM,
            "topo_dim": TOPO_EDGE_FEATURE_DIM,
            "source": str(source),
            "shard_rows": shard_rows,
        }
        paths["meta"].write_text(json.dumps(meta, indent=2))
        print(
            f"[{split}] sizes in {time.time() - began:.0f}s: "
            f"{meta['total_nodes']:,} nodes, {meta['total_edges']:,} edges",
            flush=True,
        )

    nodes, edges = meta["total_nodes"], meta["total_edges"]
    byte_plan = {
        "lap_pe": nodes * lap_pe_k * 2,
        "rwse": nodes * rwse_k * 2,
        "geom": nodes * GEOMETRIC_SCALAR_FEATURE_DIM * 2,
        "energ": nodes * ENERGETIC_SIZE_FEATURE_DIM * 2,
        "paired": nodes,
        "edge_index": edges * 2 * 2,
        "bp_layer": edges,
        "topo": edges * TOPO_EDGE_FEATURE_DIM * 2,
    }
    total_bytes = sum(byte_plan.values())
    print(f"[{split}] cache size {total_bytes / 1e9:.0f} GB", flush=True)
    for name, nbytes in byte_plan.items():
        _allocate(paths[name], nbytes)

    # --- pass 2: features, sharded and resumable ---------------------------
    shards = [(i, min(i + shard_rows, rows)) for i in range(0, rows, shard_rows)]
    done = {int(p.stem) for p in paths["shards"].glob("*.done")}
    todo = [s for s in shards if s[0] not in done]
    print(
        f"[{split}] {len(shards) - len(todo)}/{len(shards)} shards already built; "
        f"{len(todo)} to go on {workers} workers",
        flush=True,
    )
    if not todo:
        return

    began = time.time()
    written = 0
    with context.Pool(
        workers, initializer=_init_worker, initargs=(structures, paths, meta)
    ) as pool:
        for _start, n, _dt in pool.imap_unordered(_build_shard, todo):
            written += n
            elapsed = time.time() - began
            rate = written / elapsed if elapsed else 0.0
            remaining = sum(s[1] - s[0] for s in todo) - written
            eta = remaining / rate / 60 if rate else float("nan")
            print(
                f"[{split}] {written:,} rows  {rate:,.0f} struct/s  ETA {eta:.0f} min",
                flush=True,
            )
    print(f"[{split}] done in {(time.time() - began) / 60:.1f} min", flush=True)


def main() -> None:
    """Build the graph cache for every requested split."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["val", "test", "train"])
    parser.add_argument("--lap-pe-k", type=int, default=8)
    parser.add_argument("--rwse-k", type=int, default=16)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--shard-rows", type=int, default=50_000)
    parser.add_argument("--max-rows", type=int, default=None, help="smoke builds only")
    args = parser.parse_args()

    for split in args.splits:
        build_split(
            dataset_dir=args.dataset_dir,
            out_root=args.out,
            split=split,
            lap_pe_k=args.lap_pe_k,
            rwse_k=args.rwse_k,
            workers=args.workers,
            shard_rows=args.shard_rows,
            max_rows=args.max_rows,
        )


if __name__ == "__main__":
    main()
