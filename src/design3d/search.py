"""Apply the existing KnitNet search engine to a prepared 3D target."""

from __future__ import annotations
from pathlib import Path
import json
import time
from .common import atomic_json, write_jsonl, read_jsonl, fingerprint, validate_sequence
from .oracle import RibonanzaSSScorer, RewardMeritScorer
from .oracle import RhoFoldRewardOracle


def search_target(target, records, config, output, resume=False, scorer=None):
    """Run the repair search on one target's initial candidates and export terminal sequences.

    Validates that ``records`` supplies exactly the configured number of successfully
    generated candidate slots, builds root nodes from them, then runs
    ``JointCounterexampleEngine`` up to the configured budget or until every active
    candidate is exact. A previous run can be resumed when its inputs match.

    Returns:
        One exported candidate record per slot, each carrying its searched sequence
        or a failure reason.
    """
    from src.search.joint_counterexample_engine import JointCounterexampleEngine
    from src.search.structures import canonical_pair_set

    output = Path(output)
    target_id = target["target_id"]
    length = len(target["sequence"])
    slots = config.get("n_samples", 96)
    if len(records) != slots or {r["sample_id"] for r in records} != set(range(slots)):
        raise ValueError(f"Search requires the same {slots} initial candidate slots")
    if any(r["target_id"] != target_id or r["status"] != "generated" for r in records):
        raise ValueError(f"Search requires {slots} successful candidates for this target")
    for row in records:
        validate_sequence(row["sequence"], length)
    records = sorted(records, key=lambda r: r["sample_id"])
    structure = target["dssr_structure"]
    pairs = canonical_pair_set(structure)
    if not pairs:
        raise ValueError("KnitNet repair requires at least one target base pair")
    settings = json.loads(Path(config["search"]["config"]).read_text())["search"]
    settings = {
        **settings,
        "joint_mode": "full",
        "id": "knitnet_3d",
        "budget": config["search"]["budget"],
        "time_limit": config["search"].get("time_limit"),
        "seed": config["seed"],
        "registered_seed_protocol": "design3d_three_seed_v1",
    }
    if settings.get("surrogate_targets") == "with_merit":
        raise ValueError("The released 3D protocol uses the structural-error surrogate")
    signature = fingerprint(
        {
            "target": target,
            "roots": [r["sequence"] for r in records],
            "settings": settings,
            "rhofold": config["rhofold"],
            "ribonanza": config["ribonanza"],
        }
    )
    summary_path = output / "summary.json"
    if summary_path.exists():
        previous = json.loads(summary_path.read_text())
        if not resume or previous.get("signature") != signature:
            raise ValueError("Existing search requires --resume and matching inputs")
        if previous.get("status") not in ("complete", "all_active_exact"):
            raise ValueError(
                "Partial search cannot resume. Use a fresh output directory for a fixed-seed replay"
            )
        exported = read_jsonl(output / "candidates.jsonl")
        if len(exported) != slots:
            raise ValueError("Incomplete terminal candidate export")
        return exported
    if output.exists() and any(output.iterdir()):
        raise ValueError("Partial search output exists. Use a fresh output directory")
    output.mkdir(parents=True, exist_ok=True)
    if scorer is None:
        base = RibonanzaSSScorer(
            pairs,
            length,
            device=config["ribonanza"]["device"],
            fold_batch_size=config["ribonanza"].get("batch_size", 32),
        )
        oracle = RhoFoldRewardOracle(target, config["rhofold"], output / "oracle")
        scorer = RewardMeritScorer(base, oracle)
    roots = build_roots(records, structure, scorer, target_id)
    population = [n.id for n in sorted(roots, key=lambda n: n.priority, reverse=True)[:32]]
    engine = JointCounterexampleEngine(
        settings, target_id, structure, roots, population, scorer, output, settings["budget"]
    )
    started = time.monotonic()
    status = "complete"
    try:
        while engine.memory.calls < settings["budget"]:
            if settings["time_limit"] is not None and time.monotonic() - started >= settings["time_limit"]:
                status = "time_limit"
                break
            before = engine.memory.calls
            engine.step()
            if engine.exhausted:
                status = "all_active_exact"
                break
            if engine.memory.calls == before:
                raise RuntimeError("Search made no progress before exhausting its budget")
        ranked = terminal_candidates(engine, "reward3d", 0, slots)
        exported = []
        for i in range(slots):
            item = ranked[i] if i < len(ranked) else None
            exported.append(
                {
                    "target_id": target_id,
                    "method": "knitnet_pat4",
                    "sample_id": i,
                    "sequence": item["sequence"] if item else None,
                    "status": "generated" if item else "generation_failed",
                    "error": (
                        None if item else f"Search produced only {len(ranked)} distinct sequences"
                    ),
                    "seed": config["seed"],
                    "search_candidate": item,
                }
            )
        write_jsonl(output / "terminal_candidates.jsonl", ranked)
        write_jsonl(output / "candidates.jsonl", exported)
        atomic_json(
            summary_path,
            {
                **engine.summary(status),
                "signature": signature,
                "merit": "reward3d",
                "reserved_roots": 0,
                "elapsed_seconds": time.monotonic() - started,
                "terminal_sequences": len(ranked),
            },
        )
        return exported
    finally:
        engine.journal.close()


def build_roots(records, structure: str, scorer: RibonanzaSSScorer, target_id: str):
    """Score each initial candidate and package it as a root ``Candidate`` for the search."""
    from src.search.structures import canonical_pair_set
    from src.search.trajectory_memory import Candidate

    sequences = [row["sequence"] for row in records]
    target_pairs = canonical_pair_set(structure)
    evaluations, _ = scorer.score(sequences)
    roots = []
    for row, sequence, evaluation in zip(records, sequences, evaluations, strict=True):
        predicted = canonical_pair_set(evaluation.predicted_structure)
        residual = tuple(sorted(target_pairs ^ predicted))
        identifier = f"root_{int(row['sample_id']):03d}"
        roots.append(
            Candidate(
                identifier,
                sequence,
                evaluation.predicted_structure,
                residual,
                len(residual),
                len(target_pairs & predicted) / max(1, len(target_pairs | predicted)),
                float(evaluation.min_constraint_margin),
                tuple(evaluation.constraint_margins),
                identifier,
                "s0",
                "",
                "root",
                0,
                0,
                0,
                target_id=target_id,
            )
        )
    return roots


def slot_rank_key(node, merit: str = "rnss_margin"):
    """Rank terminal candidates by reward, then structural agreement."""
    if merit != "rnss_margin":
        return (node.margin, node.score, -node.residual_size, -node.depth, node.id)
    return (node.residual_size == 0, *node.priority)


def terminal_candidates(
    engine, merit: str = "rnss_margin", reserved_roots: int = 0, slots: int = 96
) -> list[dict]:
    """Keep each distinct sequence once, ordered by its best evaluation."""
    key = lambda node: slot_rank_key(node, merit)
    best: dict[str, object] = {}
    for node in engine.memory.nodes.values():
        current = best.get(node.sequence)
        if current is None or key(node) > key(current):
            best[node.sequence] = node
    pool = sorted(best.values(), key=key, reverse=True)
    if reserved_roots > 0:
        roots = [n for n in pool if n.operator == "root"][:reserved_roots]
        held = {n.id for n in roots}
        searched = [n for n in pool if n.id not in held]
        ordered = roots + searched[: max(0, slots - len(roots))]
        ordered += [n for n in searched[max(0, slots - len(roots)) :]]
    else:
        ordered = pool
    return [
        {
            "candidate_id": node.id,
            "sequence": node.sequence,
            "predicted_structure": node.predicted_structure,
            "residual_size": int(node.residual_size),
            "exact": node.residual_size == 0,
            "merit": float(node.margin),
            "pair_jaccard": float(node.score),
            "min_constraint_margin": float(node.margin),
            "operator": node.operator,
            "depth": int(node.depth),
            "call": int(node.call),
            "from_root": node.operator == "root",
        }
        for node in ordered
    ]
