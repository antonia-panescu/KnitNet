"""Registered 500-target ablation using frozen initial candidates."""

from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any
import pandas as pd
import torch
from src.evaluation.metrics import metrics as fold_metrics
from src.oracles.ribonanza import AutomaticMarginFoldEvaluator, CompactFold, _search_candidate
from src.search.rewrite_actions import candidate_from_fold
from src.search.constraint_margins import (
    build_automatic_descriptor,
    scalar_population,
    target_constraints,
)
from src.search.ablations import Pat4AblationEngine

from src.search.trajectory_engine import from_native, write_json
from src.utils.reproducibility import set_deterministic_mode
from src.evaluation.cli import ROOT, project_path, read_panel

ENTRY_DATE = date.today().isoformat()


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file's contents."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def arm_record(protocol: dict[str, Any], arm_id: str) -> dict[str, Any]:
    """Return the arm definition with id ``arm_id`` from the protocol's arm list."""
    matches = [arm for arm in protocol["arms"] if arm["id"] == arm_id]
    if len(matches) != 1:
        raise RuntimeError(f"Unknown or duplicate arm: {arm_id}")
    return matches[0]


def load_target(protocol: dict[str, Any], index: int) -> dict[str, Any]:
    """Load the target row at ``index``, remapping through a registered source-index split if set."""
    row = pd.read_csv(project_path(protocol["dataset"]["path"])).iloc[index]
    source_index = index
    split = protocol["dataset"].get("source_index_split")
    if split is not None:
        manifest_path = Path(split["manifest"])
        if sha256(manifest_path) != split["manifest_sha256"]:
            raise RuntimeError("Frozen source-index split manifest changed")
        manifest = json.loads(manifest_path.read_text())
        indices = manifest["halves"][split["half"]]["source_row_indices_zero_based"]
        if len(indices) != int(protocol["dataset"]["rows"]):
            raise RuntimeError("Source-index split has the wrong row count")
        source_index = int(indices[index])
    return {
        "index": index,
        "source_index": source_index,
        "id": f"target_{index}",
        "name": str(row["name"]),
        "sequence": str(row["sequence"]),
        "structure": str(row["structure"]),
        "panel": str(row["panel"]),
    }


def load_scored_roots(path: Path, target: dict[str, Any]) -> pd.DataFrame:
    """Load and validate the 96 frozen scored initial candidates for ``target``."""
    frame = pd.read_csv(path)
    required = {
        "target_id",
        "sample_idx",
        "target_structure",
        "generated_sequence",
        "predicted_structure",
        "rnss_exact",
        "pair_jaccard",
    }
    if not required <= set(frame.columns):
        raise RuntimeError(f"Scored root pool is missing {sorted(required - set(frame.columns))}")
    group = frame[frame.target_id.astype(str) == target["name"]].copy()
    if group.empty:
        group = frame[frame.target_id.astype(str) == target["id"]].copy()
    if len(group) != 96 or group.sample_idx.nunique() != 96:
        raise RuntimeError("Cell requires exactly 96 uniquely indexed generator starting sequences")
    group = group.sort_values("sample_idx", kind="stable")
    if group.sample_idx.astype(int).tolist() != list(range(96)):
        raise RuntimeError("Root sample indices must be the ordered range 0..95")
    if set(group.target_structure.astype(str)) != {target["structure"]}:
        raise RuntimeError("Scored root target differs from the frozen panel")
    if group.generated_sequence.astype(str).str.len().ne(len(target["structure"])).any():
        raise RuntimeError("Root sequence length differs from target length")
    return group


def random_root_frame(protocol: dict[str, Any], target: dict[str, Any]) -> pd.DataFrame:
    """Build a random-root control frame of 96 aRNAque-compatible sequences for ``target``."""
    from src.search.repair_units import arnaque_compatible_sequences
    from src.search.randomness import stable_search_seed

    random_protocol = protocol["random_roots"]
    if random_protocol["construction"] != "arnaque_compatible_sequences":
        raise RuntimeError("Random-root construction changed")
    if int(random_protocol["count"]) != 96:
        raise RuntimeError("Random-root count changed")
    # Reuse the registered aRNAque-compatible random-root stream rather than
    # silently defining a new random-root control.
    namespace = str(random_protocol["seed_namespace"])
    seed = stable_search_seed(int(protocol["sampling"]["seed"]), namespace, target["name"])
    sequences = list(arnaque_compatible_sequences(target["structure"], count=96, seed=seed))
    if len(sequences) != 96 or any(
        len(sequence) != len(target["structure"]) for sequence in sequences
    ):
        raise RuntimeError("Random-root construction violated count or length")
    return pd.DataFrame(
        {
            "target_id": target["id"],
            "sample_idx": range(96),
            "target_structure": target["structure"],
            "generated_sequence": sequences,
            "predicted_structure": [None] * 96,
            "rnss_exact": [None] * 96,
            "pair_jaccard": [None] * 96,
            "initialization_seed": seed,
            "root_namespace": namespace,
        }
    )


def initialize_search(
    *,
    protocol: dict[str, Any],
    arm: dict[str, Any],
    group: pd.DataFrame,
    target: dict[str, Any],
    device: str,
    fold_batch_size: int,
    output_dir: Path,
) -> dict[str, Any]:
    """Rescore the candidate roots for one target and build the initial repair-search state."""
    set_deterministic_mode(seed=int(protocol["sampling"]["seed"]), warn_only=False)
    constraints = target_constraints(target["structure"])
    scorer = AutomaticMarginFoldEvaluator(
        device=device,
        fold_batch_size=fold_batch_size,
        target_structure=target["structure"],
        constraints=constraints,
    )
    sequences = group.generated_sequence.astype(str).tolist()
    structures, evaluations = scorer.score_roots(sequences)
    candidates = [
        candidate_from_fold(
            candidate_id=f"root_{int(row.sample_idx):03d}",
            sequence=str(row.generated_sequence),
            predicted_structure=predicted,
            target_structure=target["structure"],
            root_id=f"root_{int(row.sample_idx):03d}",
        )
        for row, predicted in zip(group.itertuples(index=False), structures, strict=True)
    ]
    descriptor_protocol = json.loads((ROOT / protocol["descriptor"]["config"]).read_text())
    descriptor = build_automatic_descriptor(
        constraints,
        evaluations,
        active_count=int(descriptor_protocol["automatic_descriptor"]["active_count"]),
        competitor_fraction=float(
            descriptor_protocol["automatic_descriptor"]["competitor_fraction"]
        ),
    )
    scorer.bind_descriptor(descriptor)
    compact = [
        CompactFold(
            candidate.predicted_structure,
            min(evaluation.margins),
            tuple(evaluation.margins[index] for index in descriptor.active_indices),
            evaluation.margins,
        )
        for candidate, evaluation in zip(candidates, evaluations, strict=True)
    ]
    roots = [
        _search_candidate(
            candidate=candidate,
            fold=fold,
            guidance="scalar_margin",
            descriptor=descriptor,
            constraints=constraints,
            archive_config=descriptor_protocol["archive"],
        )
        for candidate, fold in zip(candidates, compact, strict=True)
    ]
    scorer.prime(roots)
    expected = group.predicted_structure.astype(str).tolist()
    compare_expected = arm["root_source"] == "duplex6_b96"
    mismatch_count = (
        sum(a != b for a, b in zip(expected, structures, strict=True)) if compare_expected else 0
    )
    if compare_expected and mismatch_count:
        raise RuntimeError(
            f"Current RNSS disagrees with frozen root archive on {mismatch_count} roots"
        )
    metadata = {
        "entry_date": ENTRY_DATE,
        "target_index": target["index"],
        "target_name": target["name"],
        "root_source": arm["root_source"],
        "root_count": 96,
        "rescored_exact_root_count": sum(item.candidate.exact for item in roots),
        "root_fold_mismatch_count": mismatch_count,
        "root_logical_calls_excluded": 96,
        "root_physical_calls_excluded": scorer.physical_calls,
        "root_model_forwards_excluded": scorer.batch_forwards,
        "descriptor": descriptor.to_dict(constraints),
    }
    write_json(output_dir / "initialization" / "root_rescore.json", metadata)
    if arm["root_source"] == "random_compatible96":
        group.to_csv(output_dir / "initialization" / "random_roots.csv", index=False)
    return {
        "roots": roots,
        "population": [
            item.candidate.candidate_id for item in scalar_population(roots, population_size=32)
        ],
        "scorer": scorer,
        "metadata": metadata,
    }


def node_jaccard(node: Any) -> float:
    """Return the search node's stored pair-Jaccard score."""
    return float(node.score)


def search_snapshot(
    engine: Pat4AblationEngine, elapsed: float, solve_seconds: float | None
) -> dict[str, Any]:
    """Return one repair-search history snapshot for ``engine`` at ``elapsed`` seconds."""
    nodes = list(engine.memory.nodes.values())
    representative = max(
        nodes, key=lambda node: (node_jaccard(node), -int(node.call), str(node.id))
    )
    return {
        "completion_seconds": float(elapsed),
        "rnss_exact": int(engine.first_exact_call is not None),
        "best_pair_jaccard": node_jaccard(representative),
        "representative_candidate_id": representative.id,
        "representative_sequence": representative.sequence,
        "representative_predicted_structure": representative.predicted_structure,
        "logical_rnss_calls": int(engine.memory.calls),
        "physical_rnss_calls": int(engine.scorer.physical_calls - engine.initial_physical),
        "rnss_batch_forwards": int(engine.scorer.batch_forwards - engine.initial_forwards),
        "denoiser_batch_forwards": 0,
        "denoiser_sample_forwards": 0,
        "first_exact_call": engine.first_exact_call,
        "first_exact_candidate_id": engine.first_exact_id,
        "first_exact_seconds": solve_seconds,
    }


def checkpoint_rows(
    history: list[dict[str, Any]],
    checkpoint_minutes: list[int],
    horizon_seconds: float,
) -> list[dict[str, Any]]:
    """Select each checkpoint's most recent history entry at or before its time boundary."""
    rows = []
    for minutes in checkpoint_minutes:
        boundary = min(float(minutes * 60), horizon_seconds)
        eligible = [item for item in history if item["completion_seconds"] <= boundary + 1e-9]
        selected = eligible[-1] if eligible else history[0]
        rows.append({"checkpoint_minutes": minutes, **selected})
    return rows


def run_pat4(
    *,
    protocol: dict[str, Any],
    arm: dict[str, Any],
    target: dict[str, Any],
    group: pd.DataFrame,
    output_dir: Path,
    device: str,
    fold_batch_size: int,
    horizon_seconds: float,
) -> dict[str, Any]:
    """Run the repair search for one target within a horizon and return its final checkpoint."""
    bundle = initialize_search(
        protocol=protocol,
        arm=arm,
        group=group,
        target=target,
        device=device,
        fold_batch_size=fold_batch_size,
        output_dir=output_dir,
    )
    roots = [from_native(item, target["structure"]) for item in bundle["roots"]]
    search_config = {
        **protocol["search"],
        "id": arm["id"],
        "experiment_id": protocol["experiment_id"],
        "seed": int(protocol["sampling"]["seed"]),
        "registered_seed_protocol": "paper_ablation_rc2k_seed42_v1",
        "joint_mode": "full",
        "pat4_ablation": arm["pat4_ablation"],
        "pat4_surrogate": arm["pat4_surrogate"],
    }
    engine = Pat4AblationEngine(
        search_config,
        target["name"],
        target["structure"],
        roots,
        bundle["population"],
        bundle["scorer"],
        output_dir,
        int(protocol["search"]["wallclock_safety_logical_ceiling"]),
    )
    exact_roots = [item.id for item in roots if item.residual_size == 0]
    solve_seconds = 0.0 if exact_roots else None
    if exact_roots:
        engine.first_exact_call = 0
        engine.first_exact_id = exact_roots[0]
        engine.check_progress("exact_rescored_root", rescored_exact_root_count=len(exact_roots))
    engine.started = time.perf_counter()
    history = [search_snapshot(engine, 0.0, solve_seconds)]
    last_batch_seconds = None
    minimum_launch_seconds = 0.0 if horizon_seconds <= 120 else 1.0
    while engine.first_exact_call is None:
        remaining = horizon_seconds - (time.perf_counter() - engine.started)
        if remaining <= minimum_launch_seconds:
            break
        count = 32
        if last_batch_seconds is not None and horizon_seconds > 120:
            safety = max(1.0, 1.25 * last_batch_seconds)
            if remaining <= safety:
                break
            count = max(1, min(32, int(32 * remaining / safety)))
        before = time.perf_counter()
        engine.step(count)
        completed = time.perf_counter() - engine.started
        last_batch_seconds = time.perf_counter() - before
        if completed > horizon_seconds + 1e-9:
            break
        if engine.first_exact_call is not None and solve_seconds is None:
            solve_seconds = completed
        history.append(search_snapshot(engine, completed, solve_seconds))
    rows = checkpoint_rows(history, protocol["timing"]["checkpoints_minutes"], horizon_seconds)
    pd.DataFrame(rows).to_csv(output_dir / "checkpoints.csv", index=False, lineterminator="\n")
    engine.journal.close()
    final = rows[-1]
    return {
        **final,
        "last_admissible_completion_seconds": history[-1]["completion_seconds"],
        "root_logical_calls_excluded": 96,
        "root_physical_calls_excluded": bundle["metadata"]["root_physical_calls_excluded"],
        "root_model_forwards_excluded": bundle["metadata"]["root_model_forwards_excluded"],
        "root_fold_mismatch_count": bundle["metadata"]["root_fold_mismatch_count"],
    }


def sampling_snapshot(
    *,
    elapsed: float,
    exact: bool,
    best_jaccard: float,
    logical_calls: int,
    rnss_forwards: int,
    denoiser_forwards: int,
    denoiser_sample_forwards: int,
    solve_seconds: float | None,
    representative_sequence: str,
    representative_structure: str,
    representative_candidate_id: str = "continued_sampling_best",
) -> dict[str, Any]:
    """Return one continued-sampling history snapshot for the best candidate found so far."""
    return {
        "completion_seconds": float(elapsed),
        "rnss_exact": int(exact),
        "best_pair_jaccard": float(best_jaccard),
        "representative_candidate_id": representative_candidate_id,
        "representative_sequence": representative_sequence,
        "representative_predicted_structure": representative_structure,
        "logical_rnss_calls": int(logical_calls),
        "physical_rnss_calls": int(logical_calls),
        "rnss_batch_forwards": int(rnss_forwards),
        "denoiser_batch_forwards": int(denoiser_forwards),
        "denoiser_sample_forwards": int(denoiser_sample_forwards),
        "first_exact_call": (
            logical_calls if exact and solve_seconds not in (None, 0.0) else (0 if exact else None)
        ),
        "first_exact_candidate_id": "continued_sampling_exact" if exact else None,
        "first_exact_seconds": solve_seconds,
    }


def replay_mismatch_count(replay: list[str], expected: list[str]) -> int:
    """Measure non-bitwise replay drift against the frozen 96 initial candidates.

    The atomic sampler consumes fixed-shape single- and pair-action Gumbel
    tensors at every reverse step, independent of the sampled actions. A
    replay therefore advances the registered target/strategy RNG stream by
    exactly 96 draws even if GPU floating-point ties make an output token differ.
    The actual initial candidates and their metrics always come from the
    frozen, independently rescored archive.
    """

    if len(replay) != len(expected):
        raise RuntimeError(
            f"Continued-sampling replay returned {len(replay)} initial candidates, "
            f"expected {len(expected)}"
        )
    return sum(a != b for a, b in zip(replay, expected, strict=True))


def run_continued_sampling(
    *,
    protocol: dict[str, Any],
    target: dict[str, Any],
    group: pd.DataFrame,
    output_dir: Path,
    device: str,
    fold_batch_size: int,
    horizon_seconds: float,
) -> dict[str, Any]:
    """Run the continued-sampling baseline for one target and return the final checkpoint."""
    from src.inference.sampling import (
        derive_sampling_seed,
        generate_samples_batch,
        seed_sampling_rngs,
    )
    from src.utils.rna_utils import predict_structures_batch

    set_deterministic_mode(seed=int(protocol["sampling"]["seed"]), warn_only=False)
    model, batch = prepare_generator(protocol, target, device)
    sampling = protocol["sampling"]
    stream_seed = derive_sampling_seed(
        int(sampling["seed"]),
        sampling.get("stream_namespace", "paper_ablation_rc2k"),
        target["source_index"],
        sampling["strategy_name"],
    )
    seed_sampling_rngs(stream_seed)
    replay = generate_samples_batch(
        model,
        batch,
        0,
        n_samples=96,
        temperature=float(sampling["temperature"]),
        top_k=int(sampling["top_k"]),
        num_steps=int(sampling["num_steps"]),
        max_batch_size=int(sampling["max_generation_batch_size"]),
        rollout_mode=sampling["rollout_mode"],
        commit_order=sampling["commit_order"],
        final_step_policy=sampling["final_step_policy"],
    )
    expected = group.generated_sequence.astype(str).tolist()
    replay_mismatches = replay_mismatch_count(replay, expected)
    best_row = group.sort_values(["pair_jaccard", "sample_idx"], ascending=[False, True]).iloc[0]
    exact = bool(group.rnss_exact.astype(int).max())
    solve_seconds = 0.0 if exact else None
    best_jaccard = float(best_row.pair_jaccard)
    representative_sequence = str(best_row.generated_sequence)
    representative_structure = str(best_row.predicted_structure)
    logical_calls = rnss_forwards = denoiser_forwards = denoiser_sample_forwards = 0
    started = time.perf_counter()
    history = [
        sampling_snapshot(
            elapsed=0.0,
            exact=exact,
            best_jaccard=best_jaccard,
            logical_calls=0,
            rnss_forwards=0,
            denoiser_forwards=0,
            denoiser_sample_forwards=0,
            solve_seconds=solve_seconds,
            representative_sequence=representative_sequence,
            representative_structure=representative_structure,
        )
    ]
    last_batch_seconds = None
    while not exact:
        remaining = horizon_seconds - (time.perf_counter() - started)
        if remaining <= (0.0 if horizon_seconds <= 120 else 1.0):
            break
        count = int(sampling["max_generation_batch_size"])
        if last_batch_seconds is not None and horizon_seconds > 120:
            safety = max(1.0, 1.25 * last_batch_seconds)
            if remaining <= safety:
                break
            count = max(1, min(count, int(count * remaining / safety)))
        before = time.perf_counter()
        sequences = generate_samples_batch(
            model,
            batch,
            0,
            n_samples=count,
            temperature=float(sampling["temperature"]),
            top_k=int(sampling["top_k"]),
            num_steps=int(sampling["num_steps"]),
            max_batch_size=int(sampling["max_generation_batch_size"]),
            rollout_mode=sampling["rollout_mode"],
            commit_order=sampling["commit_order"],
            final_step_policy=sampling["final_step_policy"],
        )
        structures = predict_structures_batch(
            sequences, device=device, fold_batch_size=fold_batch_size, allow_fallback=False
        )
        completed = time.perf_counter() - started
        last_batch_seconds = time.perf_counter() - before
        if completed > horizon_seconds + 1e-9:
            break
        logical_calls += len(sequences)
        rnss_forwards += math.ceil(len(sequences) / fold_batch_size)
        # The frozen evaluator records num_steps + 1 physical denoiser
        # forwards for this sampler; retain that accounting here.
        denoiser_forwards += (int(sampling["num_steps"]) + 1) * math.ceil(
            len(sequences) / int(sampling["max_generation_batch_size"])
        )
        denoiser_sample_forwards += (int(sampling["num_steps"]) + 1) * len(sequences)
        for sequence, structure in zip(sequences, structures, strict=True):
            candidate_exact, jaccard, _mcc = fold_metrics(target["structure"], structure)
            if jaccard > best_jaccard:
                best_jaccard = jaccard
                representative_sequence = sequence
                representative_structure = structure
            if candidate_exact:
                exact = True
                solve_seconds = completed
                break
        history.append(
            sampling_snapshot(
                elapsed=completed,
                exact=exact,
                best_jaccard=best_jaccard,
                logical_calls=logical_calls,
                rnss_forwards=rnss_forwards,
                denoiser_forwards=denoiser_forwards,
                denoiser_sample_forwards=denoiser_sample_forwards,
                solve_seconds=solve_seconds,
                representative_sequence=representative_sequence,
                representative_structure=representative_structure,
            )
        )
    rows = checkpoint_rows(history, protocol["timing"]["checkpoints_minutes"], horizon_seconds)
    pd.DataFrame(rows).to_csv(output_dir / "checkpoints.csv", index=False, lineterminator="\n")
    final = rows[-1]
    return {
        **final,
        "last_admissible_completion_seconds": history[-1]["completion_seconds"],
        "root_logical_calls_excluded": 96,
        "root_generator_replay_mismatch_count": replay_mismatches,
        "root_physical_calls_excluded": 12,
        "root_model_forwards_excluded": (int(sampling["num_steps"]) + 1) * 3,
        "root_denoiser_sample_forwards_excluded": ((int(sampling["num_steps"]) + 1) * 96),
        "root_fold_mismatch_count": 0,
        "continued_sampling_stream_seed": stream_seed,
    }


def prepare_generator(protocol, target, device):
    """Load the generator checkpoint and build a single-item batch for ``target``."""
    from src.inference.checkpoint import load_checkpoint
    from src.data.rna_datamodule_diffusion import RNAInverseDesignDataset, collate_rna_batch

    model, spec = load_checkpoint(project_path(protocol["checkpoint"]["path"]), device)
    dataset = RNAInverseDesignDataset(
        [(target["structure"], target["sequence"], target["name"])],
        max_length=None,
        training=False,
        **spec.dataset_kwargs,
    )
    batch = collate_rna_batch([dataset[0]])
    return model, {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def load_protocol(path):
    """Load the ablation protocol JSON and verify its dataset, sampling, and asset checksums."""
    protocol = json.loads(project_path(path).read_text())
    panel, _ = read_panel("ablation500")
    if protocol["dataset"]["sha256"] != panel["sha256"] or protocol["dataset"]["rows"] != 500:
        raise ValueError("500-target ablation registration differs from the bundled panel")
    if protocol["sampling"]["seed"] != 42 or protocol["timing"]["horizon_seconds"] != 3600:
        raise ValueError("The 500-target ablation requires seed 42 and a 3,600-second horizon")
    for asset in (protocol["checkpoint"], protocol["source_roots"]):
        if sha256(project_path(asset["path"])) != asset["sha256"]:
            raise ValueError(f"Asset checksum differs: {asset['path']}")
    descriptor = protocol["descriptor"]
    if sha256(project_path(descriptor["config"])) != descriptor["config_sha256"]:
        raise ValueError("Repair descriptor differs from the registration")
    return protocol


def main():
    """Run one ablation cell for a target/arm pair and write its configuration and summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/ablation500_protocol.json")
    parser.add_argument("--arm", default="full_pat4")
    parser.add_argument("--target-index", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output", default="outputs/ablation500")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    protocol = load_protocol(args.config)
    if not 0 <= args.target_index < 500:
        raise ValueError("Target index must be in 0..499")
    arm = arm_record(protocol, args.arm)
    target = load_target(protocol, args.target_index)
    roots_path = project_path(protocol["source_roots"]["path"])
    group = load_scored_roots(roots_path, target)
    horizon = 30.0 if args.smoke else 3600.0
    if args.dry_run:
        print(
            json.dumps(
                {
                    "target": target["name"],
                    "arm": args.arm,
                    "root_count": len(group),
                    "search_seconds": horizon,
                },
                indent=2,
            )
        )
        return
    output = (
        project_path(args.output)
        / ("smoke" if args.smoke else "production")
        / args.arm
        / f"{args.target_index:04d}"
    )
    if output.exists():
        raise FileExistsError(output)
    oracle = protocol["oracle"]
    for key, checksum in (("weights", "weights_sha256"), ("config", "config_sha256")):
        if sha256(project_path(oracle[key])) != oracle[checksum]:
            raise ValueError(f"Verifier asset checksum differs: {key}")
    output.mkdir(parents=True)
    write_json(
        output / "configuration.json",
        {
            "entry_date": ENTRY_DATE,
            "arm": arm,
            "target_name": target["name"],
            "seed": 42,
            "horizon_seconds": horizon,
            "qualification_only": args.smoke,
            "protocol": protocol,
        },
    )
    try:
        if arm["root_source"] == "random_compatible96":
            group = random_root_frame(protocol, target)
        if arm["kind"] == "static":
            best = group.sort_values(["pair_jaccard", "sample_idx"], ascending=[False, True]).iloc[
                0
            ]
            exact = bool(group.rnss_exact.astype(int).max())
            result = sampling_snapshot(
                elapsed=0,
                exact=exact,
                best_jaccard=float(best.pair_jaccard),
                logical_calls=0,
                rnss_forwards=0,
                denoiser_forwards=0,
                denoiser_sample_forwards=0,
                solve_seconds=0.0 if exact else None,
                representative_sequence=str(best.generated_sequence),
                representative_structure=str(best.predicted_structure),
                representative_candidate_id=f"root_{int(best.sample_idx):03d}",
            )
            pd.DataFrame(
                checkpoint_rows([result], protocol["timing"]["checkpoints_minutes"], horizon)
            ).to_csv(output / "checkpoints.csv", index=False)
        else:
            run = run_pat4 if arm["kind"] == "pat4" else run_continued_sampling
            result = (
                run(
                    protocol=protocol,
                    arm=arm,
                    target=target,
                    group=group,
                    output_dir=output,
                    device=args.device,
                    fold_batch_size=8,
                    horizon_seconds=horizon,
                )
                if arm["kind"] == "pat4"
                else run(
                    protocol=protocol,
                    target=target,
                    group=group,
                    output_dir=output,
                    device=args.device,
                    fold_batch_size=8,
                    horizon_seconds=horizon,
                )
            )
        summary = {
            "entry_date": ENTRY_DATE,
            "status": "complete",
            "arm": args.arm,
            "target_index": args.target_index,
            "target_name": target["name"],
            "seed": 42,
            "search_horizon_seconds": horizon,
            "qualification_only": args.smoke,
            **result,
        }
        write_json(output / "summary.json", summary)
        (output / "COMPLETE").touch()
        print(json.dumps(summary, indent=2))
    except Exception as error:
        write_json(
            output / "failure.json",
            {"entry_date": ENTRY_DATE, "status": "failed", "error": str(error)},
        )
        raise


if __name__ == "__main__":
    main()
