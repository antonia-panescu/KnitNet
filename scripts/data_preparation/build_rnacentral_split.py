"""Cluster-aware train/val/test split for RNAcentral oracle-folded data.

Inputs (from data/training/source/):
  - folded/chunk_*.csv          : 551 chunks of (name, sequence, structure)
                                   with RibonanzaNet-folded pseudoknot-aware dot-bracket
  - mmseqs_rep80/rep80_cluster.tsv : tab-separated (rep_id, member_id) pairs
                                      from MMseqs2 easy-linclust at 80% identity

Output (to data/bpRNA-rnacentral_oracle/):
  - train.csv, val.csv, test.csv : cluster-aware 80/10/10 split
  - split_stats.json             : counts and provenance

Split strategy:
  1. Sample cluster REPRESENTATIVES 80/10/10 with fixed seed
  2. Assign every member of a cluster to its representative's split
  3. Keeps assigned MMseqs clusters disjoint across splits.
"""

import argparse
import glob
import json
import random
from pathlib import Path

import pandas as pd


def parse_args():
    """Parse command-line arguments for the split builder."""
    p = argparse.ArgumentParser()
    p.add_argument(
        "--source-dir",
        default="data/training/source",
        help="Root of RNAcentral oracle artifacts (folded/ + mmseqs_rep80/).",
    )
    p.add_argument(
        "--output-dir",
        default="data/training/rnacentral-826",
        help="Target dataset directory (will create train/val/test.csv here).",
    )
    p.add_argument(
        "--length-min", type=int, default=20, help="Minimum sequence length (inclusive)."
    )
    p.add_argument(
        "--length-max",
        type=int,
        default=512,
        help="Maximum sequence length (inclusive). Match the model's length cap.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-frac", type=float, default=0.80, help="Fraction of clusters for train.")
    p.add_argument("--val-frac", type=float, default=0.10, help="Fraction of clusters for val.")
    p.add_argument(
        "--subsample",
        type=int,
        default=0,
        help="If >0, keep only this many sequences per split (for a smoke-test build).",
    )
    return p.parse_args()


def main():
    """Build the cluster-aware train/val/test split and write it to disk."""
    args = parse_args()
    root = Path(__file__).resolve().parents[2]
    src = root / args.source_dir
    out = root / args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    cluster_tsv = src / "mmseqs_rep80" / "rep80_cluster.tsv"
    chunks_glob = str(src / "folded" / "chunk_*.csv")

    assert cluster_tsv.exists(), f"missing: {cluster_tsv}"
    chunk_files = sorted(glob.glob(chunks_glob))
    assert chunk_files, f"no chunks found matching: {chunks_glob}"
    print(f"[setup] {len(chunk_files)} chunks, cluster_tsv={cluster_tsv}")

    # Load cluster mapping: member_id → rep_id.
    print("[1/4] loading cluster map ...")
    cluster_df = pd.read_csv(cluster_tsv, sep="\t", header=None, names=["rep_id", "member_id"])
    member_to_rep = dict(zip(cluster_df["member_id"], cluster_df["rep_id"]))
    unique_reps = cluster_df["rep_id"].unique()
    print(f"       {len(cluster_df):,} member rows, " f"{len(unique_reps):,} unique cluster reps")

    # Split cluster REPS 80/10/10 with fixed seed.
    print(
        f"[2/4] splitting {len(unique_reps):,} reps "
        f"{args.train_frac}/{args.val_frac}/{1-args.train_frac-args.val_frac} ..."
    )
    rng = random.Random(args.seed)
    reps_shuffled = list(unique_reps)
    rng.shuffle(reps_shuffled)
    n_reps = len(reps_shuffled)
    n_train = int(args.train_frac * n_reps)
    n_val = int(args.val_frac * n_reps)
    train_reps = set(reps_shuffled[:n_train])
    val_reps = set(reps_shuffled[n_train : n_train + n_val])
    test_reps = set(reps_shuffled[n_train + n_val :])
    print(f"       train={len(train_reps):,}  val={len(val_reps):,}  test={len(test_reps):,}")

    def split_for_rep(rep):
        if rep in train_reps:
            return "train"
        if rep in val_reps:
            return "val"
        return "test"

    # Stream chunks, route each row to its split.
    print("[3/4] routing chunks ...")
    buckets = {"train": [], "val": [], "test": []}
    orphans = 0
    kept = 0
    too_short = 0
    too_long = 0
    for i, f in enumerate(chunk_files):
        df = pd.read_csv(f).dropna(subset=["sequence", "structure"])
        lens = df["sequence"].str.len()
        keep_mask = (lens >= args.length_min) & (lens <= args.length_max)
        too_short += int((lens < args.length_min).sum())
        too_long += int((lens > args.length_max).sum())
        df = df.loc[keep_mask]

        # Route each row by cluster rep. Rows without a cluster entry → 'test'
        # (defensive; rare — shouldn't happen if mmseqs input matched folded input).
        def route(name):
            nonlocal orphans
            rep = member_to_rep.get(name)
            if rep is None:
                orphans += 1
                return "test"
            return split_for_rep(rep)

        df = df.assign(__split=df["name"].map(route))
        for s in ("train", "val", "test"):
            sub = df.loc[df["__split"] == s, ["name", "sequence", "structure"]]
            if len(sub):
                buckets[s].append(sub)
        kept += len(df)
        if (i + 1) % 50 == 0 or i + 1 == len(chunk_files):
            print(
                f"       chunk {i+1}/{len(chunk_files)}  "
                f"kept={kept:,}  short={too_short:,}  long={too_long:,}  orphans={orphans:,}"
            )

    # Concatenate, optionally subsample, write.
    print("[4/4] concatenating + writing ...")
    stats = {
        "source_dir": str(src),
        "output_dir": str(out),
        "seed": args.seed,
        "length_min": args.length_min,
        "length_max": args.length_max,
        "n_chunks": len(chunk_files),
        "n_clusters_total": len(unique_reps),
        "n_clusters_train": len(train_reps),
        "n_clusters_val": len(val_reps),
        "n_clusters_test": len(test_reps),
        "n_kept_total": kept,
        "n_too_short": too_short,
        "n_too_long": too_long,
        "n_orphans_routed_to_test": orphans,
        "split_counts": {},
    }
    for s, parts in buckets.items():
        if not parts:
            df = pd.DataFrame(columns=["name", "sequence", "structure"])
        else:
            df = pd.concat(parts, ignore_index=True)
        if args.subsample and len(df) > args.subsample:
            df = df.sample(n=args.subsample, random_state=args.seed).reset_index(drop=True)
        df.to_csv(out / f"{s}.csv", index=False)
        stats["split_counts"][s] = len(df)
        print(f"       {s}: {len(df):,} rows → {out}/{s}.csv")

    with open(out / "split_stats.json", "w") as fh:
        json.dump(stats, fh, indent=2)
    print(f"[done] stats → {out}/split_stats.json")


if __name__ == "__main__":
    main()
