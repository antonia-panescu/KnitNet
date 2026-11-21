"""Fold candidate slots, score their structures and report target-weighted means."""

from __future__ import annotations

from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
import statistics

from .common import atomic_json, file_hash, fingerprint, validate_sequence, write_csv, write_jsonl
from .metrics import PRIMARY, RMSD, GDT, read_c3, score_coordinates


def fold_candidates(records, settings, output, resume=False, predictor_factory=None):
    """Fold each generated candidate through RhoFold+, caching results by sequence.

    Candidates whose upstream generation did not succeed are marked ``fold_skipped``
    without folding. A cached fold is reused when its sequence and fold-settings
    fingerprint match a previous run under the same output directory.
    """
    from .folding import RhoFoldPredictor, validate_predictions

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    identity = fingerprint(
        {
            "checkpoint": file_hash(Path(settings["checkpoint"])),
            "torch": importlib.metadata.version("torch"),
            "mode": "single_sequence",
            "relax": False,
        }
    )
    predictor = None
    results = []
    for source in records:
        row = {**source, "generation_status": source["status"], "status": "fold_skipped"}
        if source["status"] == "generated":
            sequence = validate_sequence(source["sequence"])
            digest = hashlib.sha256(sequence.encode()).hexdigest()
            directory = output / "cache" / digest
            saved = directory / "result.json"
            # The cache is shared between native and search arms within this run.
            if saved.exists():
                result = json.loads(saved.read_text())
                if result.get("identity") != identity or result.get("sequence") != sequence:
                    raise ValueError("Cached fold settings changed. Use a new output directory")
                validate_predictions(Path(result["refolded_pdb"]), sequence)
                if file_hash(Path(result["refolded_pdb"])) != result["prediction_sha256"]:
                    raise ValueError("Cached fold was modified")
            else:
                if predictor is None:
                    predictor = (predictor_factory or RhoFoldPredictor)(settings)
                seed = int(digest[:8], 16) % (2**31)
                result = {
                    **predictor.predict(sequence, directory, seed),
                    "identity": identity,
                    "sequence": sequence,
                    "fold_seed": seed,
                }
                atomic_json(saved, result)
            row.update(result, status="folded", error=None)
        results.append(row)
    return results


def score_candidates(targets, records, output, usalign, n_samples=96):
    """Score each candidate against its target's reference structure and aggregate results.

    Validates that ``records`` covers exactly one row per (method, target, sample) slot
    within ``n_samples``, scores every successfully folded candidate against the target's
    scoring C3' positions with US-align, and writes per-sample and per-method summaries.

    Returns:
        Per-method summary rows, as also written under ``output``.
    """
    output = Path(output)
    indexed = {}
    target_ids = {t["target_id"] for t in targets}
    methods = sorted({r["method"] for r in records})
    if not methods:
        raise ValueError("No candidate records supplied")
    for row in records:
        key = row["method"], row["target_id"], row["sample_id"]
        if (
            row["target_id"] not in target_ids
            or type(row["sample_id"]) is not int
            or not 0 <= row["sample_id"] < n_samples
            or key in indexed
        ):
            raise ValueError("Duplicate, foreign or out-of-budget candidate slot")
        indexed[key] = row
    samples = []
    for target in targets:
        reference = read_c3(Path(target["reference_pdb"]))
        length = len(target["sequence"])
        positions = [
            i for i in target["scoring_c3_positions_1based"] if target["sequence"][i - 1] in "ACGU"
        ]
        if any(i not in reference for i in positions):
            raise ValueError("Reference C3 positions do not match the residue mapping")
        for method in methods:
            cache = {}
            for index in range(n_samples):
                source = indexed.get((method, target["target_id"], index))
                row = {
                    **(source or {}),
                    "target_id": target["target_id"],
                    "method": method,
                    "sample_id": index,
                    "status": "upstream_failed" if source else "missing_slot",
                    PRIMARY: None,
                    RMSD: None,
                    GDT: None,
                }
                if source and source["status"] == "folded":
                    sequence = validate_sequence(source["sequence"], length)
                    pdb = Path(source["refolded_pdb"])
                    predicted = read_c3(pdb)
                    if (
                        set(predicted) != set(range(1, length + 1))
                        or "".join(predicted[i]["base"] for i in sorted(predicted)) != sequence
                    ):
                        raise ValueError("Folded sequence does not match its candidate")
                    key = sequence, file_hash(pdb)
                    if key not in cache:
                        cache[key] = score_coordinates(
                            [predicted[i]["xyz"] for i in positions],
                            [reference[i]["xyz"] for i in positions],
                            "".join(sequence[i - 1] for i in positions),
                            "".join(target["sequence"][i - 1] for i in positions),
                            length,
                            output / "alignments" / method / target["target_id"] / f"{index:03d}",
                            Path(usalign),
                        )
                    row.update(cache[key], status="scored")
                samples.append(row)
    write_jsonl(output / "samples.jsonl", samples)
    return aggregate(samples, [t["target_id"] for t in targets], methods, output, n_samples)


def aggregate(samples, target_ids, methods, output, n_samples=96):
    """Best scTM per target. GDT/RMSD describe that same winning sequence."""
    output = Path(output)
    targets, rows = [], []
    for method in methods:
        for target_id in target_ids:
            group = [r for r in samples if r["method"] == method and r["target_id"] == target_id]
            scored = [r for r in group if r["status"] == "scored"]
            winner = max(scored, key=lambda r: (r[PRIMARY], -r["sample_id"])) if scored else None
            targets.append(
                {
                    "target_id": target_id,
                    "method": method,
                    "best_sc_tm": winner[PRIMARY] if winner else 0.0,
                    "gdt_ts_at_sctm_winner": winner[GDT] if winner else None,
                    "rmsd_at_sctm_winner": winner[RMSD] if winner else None,
                    "winner_sample_id": winner["sample_id"] if winner else None,
                    "winner_sequence": winner["sequence"] if winner else None,
                    "scored_slots": len(scored),
                    "missing_slots": sum(r["status"] == "missing_slot" for r in group),
                }
            )
        group = [r for r in targets if r["method"] == method]
        counts = Counter(r["status"] for r in samples if r["method"] == method)
        row = {
            "method": method,
            "status": "incomplete" if counts["missing_slot"] else "complete",
            "targets": len(group),
            "scored_slots": counts["scored"],
            "failed_slots": counts["upstream_failed"],
            "missing_slots": counts["missing_slot"],
            "all_failed_targets": sum(r["winner_sample_id"] is None for r in group),
        }
        for source, dest in (
            ("best_sc_tm", f"best_of_{n_samples}_sctm_mean"),
            ("gdt_ts_at_sctm_winner", "gdt_ts_at_sctm_winner_mean"),
            ("rmsd_at_sctm_winner", "rmsd_at_sctm_winner_mean"),
        ):
            values = [r[source] for r in group if r[source] is not None]
            row[dest] = statistics.fmean(values) if values else None
        rows.append(row)
    write_jsonl(output / "targets.jsonl", targets)
    write_csv(output / "methods.csv", rows, list(rows[0]))
    atomic_json(
        output / "summary.json",
        {
            "methods": rows,
            "status": "complete" if all(r["status"] == "complete" for r in rows) else "incomplete",
        },
    )
    return rows
