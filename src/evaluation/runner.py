"""Initialization and timed evaluation of frozen-generator joint repair."""

from __future__ import annotations
from datetime import date
from functools import lru_cache
import json
import os
import resource
import time
from src.search.cumulative_compute import CumulativeClock, atomic_json, slurm_terminal_end
from src.search.evaluation_state import (
    DeadlineReached,
    TimedScorer,
    VerifiedEvents,
    cell_metrics,
    checkpoint_state,
    load_pickle,
    restore_state,
    root_candidates,
    root_population,
    save_pickle,
    sha256,
)

STOP = False


def entry_date():
    """Return today's date as an ISO-8601 string."""
    return date.today().isoformat()


@lru_cache(maxsize=2)
def generator(checkpoint, expected_hash, device):
    """Load and cache the generator checkpoint, verifying its checksum against ``expected_hash``."""
    from src.inference.checkpoint import load_checkpoint

    if sha256(checkpoint) != expected_hash:
        raise ValueError("Inference checkpoint checksum differs from the release manifest.")
    return load_checkpoint(checkpoint, device)


def native_scorer(cfg, structure, device, descriptor=None):
    """Build the oracle scorer for ``structure``, selected by ``cfg['oracle']['engine']``."""
    if cfg["oracle"]["engine"] == "vienna":
        from src.oracles.vienna import ViennaRepairScorer

        return ViennaRepairScorer(structure)
    from src.oracles.ribonanza import AutomaticMarginFoldEvaluator
    from src.search.constraint_margins import target_constraints

    return AutomaticMarginFoldEvaluator(
        device=device,
        fold_batch_size=8,
        target_structure=structure,
        constraints=target_constraints(structure),
        descriptor=descriptor,
    )


def graph_item(row, spec):
    """Build the graph dataset item for one target row's structure."""
    from src.data.rna_datamodule_diffusion import RNAInverseDesignDataset

    # Native reference sequence is not an input to inverse design.
    dataset = RNAInverseDesignDataset(
        [(row["structure"], "A" * len(row["structure"]), row["name"])],
        max_length=512,
        training=False,
        **spec.dataset_kwargs,
    )
    return dataset[0]


def root_sampling_seed(cfg):
    """Return the paper's per-target/strategy seed for registered panels."""
    from src.inference.sampling import derive_sampling_seed

    datasets = cfg["generation"].get("target_strategy_datasets", {})
    dataset = datasets.get(cfg["experiment_id"])
    if dataset is None:
        return None
    return derive_sampling_seed(
        cfg["seed"], dataset, cfg["global_target_index"], cfg["generation"]["strategy_name"]
    )


def sample_block(model, item, cfg, target_name, cursor, *, n_samples=None, sampling_seed=None):
    """Generate candidates in bounded batches, optionally from one explicit RNG seed."""
    import torch
    from src.data.rna_datamodule_diffusion import collate_rna_batch
    from src.search.randomness import stable_search_seed
    from src.inference.sampling import generate_samples_batch, seed_sampling_rngs

    size = cfg["generation"]["batch_size"]
    if cursor % size:
        raise ValueError("Saved sample cursor must be a registered batch boundary")
    count = size if n_samples is None else n_samples
    seed_sampling_rngs(
        stable_search_seed(cfg["seed"], "rc2k_duplex6_atomic", target_name, cursor)
        if sampling_seed is None else sampling_seed
    )
    batch = collate_rna_batch([item])
    device = next(model.parameters()).device
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    forward_count = [0]
    hook = model.net.denoiser.register_forward_hook(
        lambda *_: forward_count.__setitem__(0, forward_count[0] + 1)
    )
    try:
        g = cfg["generation"]
        sequences = generate_samples_batch(
            model,
            batch,
            0,
            n_samples=count,
            temperature=g["temperature"],
            top_k=g["top_k"],
            num_steps=g["num_steps"],
            max_batch_size=size,
            rollout_mode=g["rollout_mode"],
            commit_order=g["commit_order"],
            final_step_policy=g["final_step_policy"],
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    finally:
        hook.remove()
    length = len(batch["structures"][0])
    if len(sequences) != count or any(len(s) != length or set(s) - set("ACGU") for s in sequences):
        raise RuntimeError("Invalid generated terminal sequence")
    if not forward_count[0]:
        raise RuntimeError("No generator forward work observed")
    return sequences, forward_count[0]


def make_roots(cfg, row, directory, source, device):
    """Generate and score the 96 initial candidate roots for one target, then persist them."""
    from src.search.randomness import stable_search_seed
    from src.search.repair_units import arnaque_compatible_sequences
    from src.search.constraint_margins import build_automatic_descriptor
    from src.oracles.ribonanza import CompactFold

    if directory.exists():
        raise RuntimeError("Root artifact already exists; no regeneration or automatic retry")
    directory.mkdir(parents=True)
    started = time.monotonic()
    item = None
    from src.utils.reproducibility import set_deterministic_mode

    set_deterministic_mode(seed=cfg["seed"], warn_only=False)
    scorer = native_scorer(cfg, row["structure"], device)
    model = spec = None
    if source == "learned":
        model, spec = generator(cfg["checkpoint"], cfg["checkpoint_sha256"], device)
    load_seconds = time.monotonic() - started
    started = time.monotonic()
    forwards = 0
    if source == "random":
        sequences = list(
            arnaque_compatible_sequences(
                row["structure"],
                count=96,
                seed=stable_search_seed(cfg["seed"], "h042_carrier_random_roots", row["name"]),
            )
        )
    else:
        item = graph_item(row, spec)
        sequences = []
        sampling_seed = root_sampling_seed(cfg)
        # The paper seeds once, then generates all 96 samples with an unbroken
        # RNG stream across three internal batches of 32.
        cursors = [0] if sampling_seed is not None else range(0, 96, 32)
        for cursor in cursors:
            generated, count = sample_block(
                model, item, cfg, row["name"], cursor,
                n_samples=96 if sampling_seed is not None else None,
                sampling_seed=sampling_seed,
            )
            sequences.extend(generated)
            forwards += count
            atomic_json(
                directory / "progress.json",
                dict(
                    event="generated_root_batch",
                    generated_samples=len(sequences),
                    generator_forwards=forwards,
                    completed_work_units=len(sequences),
                ),
            )
    generation_seconds = time.monotonic() - started
    if cfg["oracle"]["engine"] == "vienna":
        folds, _ = scorer.score(sequences)
        descriptor = None
    else:
        structures, evaluations = [], []
        for offset in range(0, 96, 8):
            folded, margins = scorer.score_roots(sequences[offset : offset + 8])
            structures.extend(folded)
            evaluations.extend(margins)
            atomic_json(
                directory / "progress.json",
                dict(
                    event="verified_root_batch",
                    completed_work_units=len(structures),
                    physical_calls=scorer.physical_calls,
                    model_forwards=scorer.batch_forwards,
                    generator_forwards=forwards,
                ),
            )
        descriptor = build_automatic_descriptor(
            scorer.constraints, evaluations, active_count=8, competitor_fraction=0.1
        )
        folds = [
            CompactFold(
                structure,
                min(e.margins),
                tuple(e.margins[i] for i in descriptor.active_indices),
                tuple(e.margins),
            )
            for structure, e in zip(structures, evaluations, strict=True)
        ]
    roots = root_candidates(row["structure"], sequences, folds)
    metadata = dict(
        entry_date=entry_date(),
        status="complete",
        target_id=row["name"],
        target_structure=row["structure"],
        source=source,
        seed=cfg["seed"],
        roots=96,
        checkpoint_sha256=cfg["checkpoint_sha256"] if source == "learned" else None,
        generation=cfg["generation"],
        sampling_seed=root_sampling_seed(cfg) if source == "learned" else None,
        global_target_index=cfg.get("global_target_index"),
        initialization_seconds=time.monotonic() - started,
        generation_seconds=generation_seconds,
        model_loading_seconds=load_seconds,
        physical_calls=scorer.physical_calls,
        model_forwards=scorer.batch_forwards,
        generator_forwards=forwards,
        exact=any(r.residual_size == 0 for r in roots),
        best_jaccard=max(r.score for r in roots),
        cpu_peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    save_pickle(
        directory / "roots.pkl",
        dict(
            metadata=metadata,
            roots=roots,
            cache=dict(zip(sequences, folds)),
            descriptor=descriptor,
            graph_item=item,
        ),
    )
    atomic_json(directory / "summary.json", metadata)
    return metadata


def run_cell(
    cfg,
    row,
    variant,
    root_dir,
    directory,
    device,
    *,
    resume=False,
    qualification=False,
    qualification_seconds=None,
    pause_after_batches=None,
):
    """Run one evaluation cell to completion, a pause, or its time limit.

    Advances the repair search or continued-sampling baseline from the cell's initial roots,
    persisting progress and checkpoints, and returns the final result summary.
    """
    import torch
    from src.search.ablations import Pat4AblationEngine

    roots = load_pickle(root_dir / "roots.pkl")
    meta = roots["metadata"]
    if (
        meta["status"] != "complete"
        or meta["roots"] != 96
        or meta["seed"] != cfg["seed"]
        or len(roots["roots"]) != 96
        or len({r.id for r in roots["roots"]}) != 96
        or meta["target_id"] != row["name"]
        or meta["target_structure"] != row["structure"]
        or meta["source"] != variant.get("root_source", "learned")
        or (
            meta["source"] == "learned"
            and (
                meta["checkpoint_sha256"] != cfg["checkpoint_sha256"]
                or meta["generation"] != cfg["generation"]
                or meta.get("sampling_seed") != root_sampling_seed(cfg)
            )
        )
    ):
        raise RuntimeError("Root archive does not match the registered target/arm")
    if directory.exists() and not resume:
        raise RuntimeError("Cell already exists; no automatic scientific retry")
    directory.mkdir(parents=True, exist_ok=True)
    if resume and (directory / "summary.json").exists():
        previous = json.loads((directory / "summary.json").read_text())
        if previous["status"] == "complete":
            raise RuntimeError("Completed cells must not be resumed")
    limit = max(cfg["horizons_seconds"])
    if qualification:
        limit = qualification_seconds or 60
    elif qualification_seconds is not None or pause_after_batches is not None:
        raise ValueError("Qualification controls cannot change production budgets")
    binding = dict(
        config_sha256=sha256_bytes(cfg),
        target_id=row["name"],
        variant=variant["id"],
        root_sha256=sha256(root_dir / "roots.pkl"),
        limit_seconds=limit,
        qualification=qualification,
    )
    configuration = directory / "configuration.json"
    if resume:
        if json.loads(configuration.read_text())["binding"] != binding:
            raise RuntimeError("Cell registration changed on resume")
    else:
        atomic_json(
            configuration,
            dict(binding=binding, config=cfg, variant=variant, entry_date=entry_date()),
        )
    clock_path = directory / "clock.json"
    terminal_end = slurm_terminal_end(clock_path) if resume else None
    clock = CumulativeClock(clock_path, resume=resume, terminal_end=terminal_end)
    events = VerifiedEvents(directory / "verified.jsonl", row["structure"], clock)
    if not events.events:
        events.record(
            [r.sequence for r in roots["roots"]],
            [roots["cache"][r.sequence] for r in roots["roots"]],
            elapsed=0,
            logical_calls=0,
            physical_calls=0,
            model_forwards=0,
            generator_forwards=0,
            generated_samples=96,
        )
    kind = variant.get("kind", "search")
    status, engine, scorer, sample_cursor = "complete", None, None, 96
    resume_info = None
    segment_initial_forwards = segment_initial_physical = 0
    horizons = [limit] if qualification else cfg["horizons_seconds"]
    known = cell_metrics(events.events, limit)
    try:
        if kind == "static" or known["solved"] or clock.elapsed() >= limit:
            pass
        else:
            # Model loading is reported separately; restoration/reconstruction of
            # the scientific state starts after the resumed cumulative clock starts.
            loading = time.monotonic()
            native = native_scorer(cfg, row["structure"], device, roots["descriptor"])
            model = (
                generator(cfg["checkpoint"], cfg["checkpoint_sha256"], device)[0]
                if kind == "sampling"
                else None
            )
            atomic_json(
                directory / "startup.json", dict(model_loading_seconds=time.monotonic() - loading)
            )
            native.cache = roots["cache"].copy()
            scorer = TimedScorer(native, clock, events, limit)
            item = roots["graph_item"]
            if not resume and kind == "search":
                settings = {**cfg["search"], **variant}
                engine = Pat4AblationEngine(
                    settings,
                    row["name"],
                    row["structure"],
                    roots["roots"],
                    root_population(roots["roots"]),
                    scorer,
                    directory / "trace_segment_001",
                    budget=2**63 - 1,
                )
            job_id = (
                f"{os.environ['SLURM_ARRAY_JOB_ID']}_{os.environ['SLURM_ARRAY_TASK_ID']}"
                if "SLURM_ARRAY_JOB_ID" in os.environ
                else os.environ.get("SLURM_JOB_ID")
            )
            clock.start(job_id, cfg["heartbeat_seconds"])
            if resume:
                saved = load_pickle(directory / "state.pkl")
                engine = restore_state(saved, scorer, directory, binding)
                sample_cursor, item = saved["sample_cursor"], saved["graph_item"]
                resume_info = dict(
                    checkpoint_elapsed_seconds=saved["elapsed_seconds"],
                    resumed_elapsed_seconds=clock.elapsed(),
                    sample_cursor=sample_cursor,
                    search_calls=engine.memory.calls if engine else None,
                    first_post_resume_sample_cursor=None,
                    first_post_resume_search_call=None,
                )
            if engine:
                engine.started = time.perf_counter() - clock.elapsed()
            segment_initial_forwards = scorer.batch_forwards
            segment_initial_physical = scorer.physical_calls
            batches = 0
            last_checkpoint = clock.elapsed()

            def checkpoint():
                save_pickle(
                    directory / "state.pkl",
                    checkpoint_state(
                        engine,
                        scorer,
                        sample_cursor=sample_cursor,
                        binding=binding,
                        graph_item=item,
                    ),
                )
                clock.flush()

            checkpoint()
            while clock.elapsed() < limit and not cell_metrics(events.events, limit)["solved"]:
                if STOP or (pause_after_batches is not None and batches >= pause_after_batches):
                    checkpoint()
                    status = "paused"
                    break
                if kind == "sampling":
                    if (
                        resume_info is not None
                        and resume_info["first_post_resume_sample_cursor"] is None
                    ):
                        resume_info["first_post_resume_sample_cursor"] = sample_cursor
                    generated, forwards = sample_block(model, item, cfg, row["name"], sample_cursor)
                    scorer.generator_forwards += forwards
                    scorer.generated_samples += len(generated)
                    scorer.score(generated)
                    sample_cursor += len(generated)
                else:
                    old_calls = engine.memory.calls
                    engine.step()
                    if (
                        resume_info is not None
                        and resume_info["first_post_resume_search_call"] is None
                    ):
                        next_id = f"cand_{old_calls:07d}"
                        if next_id not in engine.memory.nodes:
                            raise RuntimeError("First post-resume search state ID is missing")
                        resume_info["first_post_resume_search_call"] = engine.memory.nodes[
                            next_id
                        ].call
                batches += 1
                clock.flush()
                atomic_json(
                    directory / "progress.json",
                    dict(
                        event="verified_batch",
                        elapsed_seconds=clock.elapsed(),
                        completed_work_units=scorer.physical_calls,
                        logical_calls=scorer.logical_calls,
                        model_forwards=scorer.batch_forwards,
                        segment_model_forwards=scorer.batch_forwards - segment_initial_forwards,
                        segment_physical_calls=scorer.physical_calls - segment_initial_physical,
                        generator_forwards=scorer.generator_forwards,
                        batches=batches,
                    ),
                )
                if clock.elapsed() - last_checkpoint >= cfg["checkpoint_interval_seconds"]:
                    checkpoint()
                    last_checkpoint = clock.elapsed()
            # Only checkpoint fully applied batches. DeadlineReached during scoring
            # leaves an incomplete outer step; it is terminal, never resumed.
            checkpoint()
    except DeadlineReached:
        status = "complete"
    except Exception as error:
        status = "failed"
        atomic_json(directory / "failure.json", dict(entry_date=entry_date(), error=repr(error)))
        raise
    finally:
        clock.close()
        values = [dict(horizon_seconds=h, **cell_metrics(events.events, h)) for h in horizons]
        result = dict(
            entry_date=entry_date(),
            experiment_id=cfg["experiment_id"],
            target_id=row["name"],
            variant=variant["id"],
            seed=cfg["seed"],
            status=status,
            qualification=qualification,
            static=kind == "static",
            elapsed_seconds=clock.elapsed(),
            limit_seconds=limit,
            resume_info=resume_info,
            horizons=values,
            initialization=meta,
            segment_count=len(clock.data["segments"]),
            cpu_peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            gpu_peak_memory_mb=(
                torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_initialized() else None
            ),
        )
        if scorer:
            result.update(
                logical_calls=scorer.logical_calls,
                physical_calls=scorer.physical_calls,
                model_forwards=scorer.batch_forwards,
                generator_forwards=scorer.generator_forwards,
                generated_samples=scorer.generated_samples,
                next_sample_cursor=sample_cursor,
            )
            result.update(
                segment_model_forwards=scorer.batch_forwards - segment_initial_forwards,
                segment_physical_calls=scorer.physical_calls - segment_initial_physical,
            )
        atomic_json(directory / "summary.json", result)
        if engine:
            engine.journal.close()
        events.close()
    return result


def sha256_bytes(value):
    """Return the SHA-256 hex digest of ``value`` serialized as sorted-key JSON."""
    import hashlib

    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
