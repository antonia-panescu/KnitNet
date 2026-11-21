"""Configuration-driven search over one shared verifier and a fixed call budget."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import json
import math
from pathlib import Path
import resource
import time

from zoneinfo import ZoneInfo

import numpy as np

from src.search.trajectory_memory import (
    Candidate,
    SearchMemory,
    Stream,
)
from src.search.trajectory_policies import MutationOperator, OperatorPolicy


def json_safe(value):
    """Recursively convert ``value`` into JSON-safe types, mapping non-finite floats to None."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(x) for x in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, value):
    """Write ``value`` to ``path`` as indented JSON, atomically via a temporary file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(json_safe(value), indent=2) + "\n")
    tmp.replace(path)


class Journal:
    """Append-only JSON-lines event log, split across named files under one directory."""

    def __init__(self, directory: Path | None):
        """Prepare the journal to write into ``directory``, or discard events when None."""
        self.directory = directory
        self.handles = {}
        if directory:
            directory.mkdir(parents=True, exist_ok=True)

    def append(self, name: str, value: dict):
        """Append ``value`` as one JSON line to the file named ``name``."""
        if self.directory is None:
            return
        if name not in self.handles:
            self.handles[name] = (self.directory / name).open("a", buffering=1)
        self.handles[name].write(json.dumps(json_safe(value), separators=(",", ":")) + "\n")

    def close(self):
        """Close all open file handles."""
        for h in self.handles.values():
            h.close()
        self.handles.clear()


def from_native(item, target_structure: str, *, stream="s0", call=0, **kw):
    """Convert a native scored result into a ``Candidate`` with residual against the target."""
    from src.search.structures import canonical_pair_set

    c = item.candidate
    residual = tuple(
        sorted(canonical_pair_set(target_structure) ^ canonical_pair_set(c.predicted_structure))
    )
    return Candidate(
        id=c.candidate_id,
        sequence=c.sequence,
        predicted_structure=c.predicted_structure,
        residual=residual,
        residual_size=len(residual),
        score=float(c.score),
        margin=float(item.min_constraint_margin),
        margins=tuple(item.constraint_margins),
        lineage=c.root_id or c.candidate_id,
        stream=stream,
        parent_id=c.parent_id,
        operator=c.action_family,
        extent=0 if not c.parent_id else len(c.action_positions),
        call=call,
        depth=c.depth,
        **kw,
    )


class SurvivalPolicy:
    """Priority-ranked survival selection with optional grace-period protection for children."""

    def __init__(self, config):
        """Store the survival-selection configuration."""
        self.config = config

    def select(self, memory, current, children, capacity=32):
        """Return up to ``capacity`` survivor IDs from ``current`` and ``children``, ranked by priority.

        When configured, exploratory or newly protected children keep a limited number of
        further descendants ("protection") even when they would otherwise be dropped.
        """
        ranked = memory.ranked([*current, *children])
        mode = self.config.get("survival")
        if not mode:
            if self.config.get("novelty_tie"):
                # Only exact ties on scientific ordering receive novelty credit.
                ranked.sort(
                    key=lambda i: (
                        memory.nodes[i].priority[:3],
                        memory.nodes[i].residual_novelty,
                        memory.nodes[i].sequence_novelty,
                        memory.nodes[i].priority[3:],
                    ),
                    reverse=True,
                )
            return ranked[:capacity]
        grace = int(self.config.get("grace", 4))
        protected = {}
        for cid in children:
            child = memory.nodes[cid]
            parent = memory.nodes.get(child.parent_id)
            if parent and parent.protection_remaining > 1:
                child.protection_chain = parent.protection_chain
                child.protection_remaining = parent.protection_remaining - 1
                child.protection_anchor = parent.protection_anchor
                child.degradation = parent.degradation + max(0.0, parent.margin - child.margin)
            elif child.exploratory or self.config.get("protect_local"):
                if mode != "adaptive" or child.action.get("protection_trigger"):
                    child.protection_chain = child.id
                    child.protection_remaining = grace
                    child.protection_anchor = parent.margin if parent else child.margin
                    child.degradation = max(0.0, child.protection_anchor - child.margin)
            if child.protection_remaining:
                if mode == "degradation" and child.degradation > float(
                    self.config.get("degradation_budget", 1.0)
                ):
                    child.protection_remaining = 0
                else:
                    previous = protected.get(child.protection_chain)
                    if previous is None or child.priority > memory.nodes[previous].priority:
                        protected[child.protection_chain] = child.id
        # Give a protected chain a descendant, even when that child is worse.
        # Parent anchors are not repeatedly chosen in place of their children.
        continuations = [i for i in protected.values() if memory.nodes[i].protection_chain != i]
        new = [i for i in protected.values() if i not in continuations]
        if mode == "descendants":
            protected_ids = sorted(
                protected.values(), key=lambda i: memory.nodes[i].priority, reverse=True
            )
        else:
            protected_ids = sorted(
                continuations, key=lambda i: memory.nodes[i].priority, reverse=True
            ) + memory.ranked(new)
        quota = min(int(self.config.get("protected_slots", 4)), max(1, capacity // 4))
        chosen = protected_ids[:quota]
        selected = chosen + [i for i in ranked if i not in chosen][: capacity - len(chosen)]
        return memory.ranked(selected)


class StreamAllocator:
    """Distribute a fixed per-batch call budget across the active search streams."""

    def __init__(self, config):
        """Read the stream-allocation mode from ``config``."""
        self.mode = config.get("streams", "single")

    def allocate(self, streams, memory, count, generation):
        """Split ``count`` calls among ``streams`` for this ``generation``, per the configured mode."""
        names = sorted(streams)
        if self.mode in {"single", "MS1", "MS3", "MS4"}:
            allocations = {name: count // len(names) for name in names}
            for k in range(count % len(names)):
                allocations[names[(generation + k) % len(names)]] += 1
        else:
            # MS2 gives every persistent stream a floor; MS5 rotates occasional
            # wakeups while saving every paused stream's population and state.
            floor = 1 if self.mode == "MS2" else 0
            allocations = {name: int(floor and i < count) for i, name in enumerate(names)}
            if self.mode == "MS5" and generation % 8 == 0:
                allocations = {name: int(i < count) for i, name in enumerate(names)}
            while sum(allocations.values()) < count:

                def utility(name):
                    s = streams[name]
                    best = memory.nodes[s.best_id or memory.ranked(s.active)[0]]
                    recent = s.history[-64:]
                    rate = sum(memory.nodes[i].improved_lineage for i in recent) / max(
                        1, len(recent)
                    )
                    exploration = math.sqrt(math.log(2 + memory.calls) / (1 + s.calls))
                    return (rate + 0.1 * exploration + 0.05 / (1 + best.residual_size)) / (
                        1 + allocations[name]
                    )

                chosen = max(names, key=lambda n: (utility(n), n))
                allocations[chosen] += 1
        for name, n in allocations.items():
            streams[name].paused = n == 0
            streams[name].last_allocation = n
        assert sum(allocations.values()) == count
        return allocations


REGISTERED_MULTI_SEED_PROTOCOLS = frozenset(
    {
        "design3d_three_seed_v1",
        "h130_three_seed_v1",
        "h131_three_seed_v1",
        "h135_three_seed_v1",
    }
)


class SearchEngine:
    """Configurable search engine over one candidate archive, verifier, and set of streams."""

    # A subclass can supply a structural-action executor. Existing experiments
    # retain exactly the original executor and proposal behavior.
    mutation_operator = MutationOperator

    def __init__(
        self,
        config,
        target_id,
        target_structure,
        roots,
        population,
        scorer,
        output_dir: Path | None,
        budget=15000,
    ):
        """Initialize memory and streams from ``config``, seeding with ``roots`` and ``population``."""
        self.seed = int(config.get("seed", 42))
        if not 0 <= self.seed < 2**32:
            raise ValueError("Search seed must be an integer in [0, 2**32)")
        if (
            self.seed != 42
            and config.get("registered_seed_protocol") not in REGISTERED_MULTI_SEED_PROTOCOLS
        ):
            raise ValueError("Non-42 search seeds require a registered multi-seed protocol")
        self.config = config
        self.target_id = target_id
        self.target_structure = target_structure
        self.budget = budget
        self.scorer = scorer
        self.memory = SearchMemory(target_structure, target_id)
        self.policy = OperatorPolicy(config)
        self.survival = SurvivalPolicy(config)
        self.allocator = StreamAllocator(config)
        self.journal = Journal(output_dir)
        self.output_dir = output_dir
        self.started = time.perf_counter()
        self.verifier_seconds = 0.0
        self.proposal_seconds = 0.0
        self.memory_seconds = 0.0
        self.generation = 0
        self.first_exact_call = None
        self.first_exact_id = None
        self.initial_physical = scorer.physical_calls
        self.initial_forwards = scorer.batch_forwards
        self.diagnostic_physical = 0
        self.diagnostic_forwards = 0
        self.diagnostic_calls = 0
        self.resurrection_events = []
        self.retained_archive = []
        self.forked = set()
        self.last_archive_call = -int(config.get("archive_interval", 128))
        self.learned = None
        for item in roots:
            self.memory.add(item)
        n_streams = int(config.get("stream_count", 4)) if config.get("streams") else 1
        self.streams = {}
        strategies = ["LOCAL", "MEDIUM", "BROAD", "CLOSURE", "NOVELTY"]
        for i in range(n_streams):
            active = population[i::n_streams]
            stream = Stream(
                f"s{i}",
                active,
                strategy=(
                    strategies[i % len(strategies)]
                    if config.get("streams") == "MS3"
                    else config.get("policy", "C1")
                ),
            )
            stream.best_id = self.memory.ranked(active)[0]
            self.streams[stream.id] = stream
            for cid in active:
                self.memory.nodes[cid].stream = stream.id
        for item in self.memory.nodes.values():
            item.accepted = item.id in population
            self.journal.append("trajectory.jsonl", item.to_dict())
        self.check_progress("initialized", initialization_physical_calls=self.initial_physical)

    def active(self):
        """Return the active candidate IDs across all streams, in first-seen order."""
        return list(dict.fromkeys(i for s in self.streams.values() for i in s.active))

    def check_progress(self, event, **extra):
        """Write a progress snapshot to ``progress.json`` when an output directory is configured."""
        if self.output_dir:
            write_json(
                self.output_dir / "progress.json",
                dict(
                    event=event,
                    target_id=self.target_id,
                    logical_calls=self.memory.calls,
                    physical_calls=self.scorer.physical_calls,
                    model_forwards=self.scorer.batch_forwards,
                    completed_work_units=self.scorer.physical_calls,
                    first_exact_call=self.first_exact_call,
                    **extra,
                ),
            )

    def active_local(self, parent, active, seen, rng):
        """Return an unseen local proposal for ``parent`` or another active candidate, or a replay."""
        original = parent.id
        for cid in [original, *(i for i in active if i != original)]:
            candidate = self.memory.nodes[cid]
            try:
                sequence, metadata = self.unseen_local(candidate, seen, rng)
            except RuntimeError as error:
                if str(error) != "Single-unit proposal neighborhood exhausted":
                    raise
                continue
            if cid != original:
                metadata.update(exhausted_parent_id=original, active_parent_fallback=True)
            return candidate, sequence, metadata
        # The finite K1 neighborhood can be completely paid for even while
        # broader actions still have support. Keep the registered local floor
        # by replaying a cached K1 neighbor: one logical request, no new RNSS
        # work. This is explicit in the trace, not an unrecorded restart,
        # archive-parent resurrection, early stop, or change in mutation size.
        sequence, metadata = self.mutation_operator.apply(
            parent.sequence,
            self.target_structure,
            parent.residual,
            {"operator": "local", "extent": 1},
            rng,
        )
        if sequence not in seen:
            raise AssertionError("Complete local support exhaustion contradicted")
        metadata.update(
            local_support_exhausted=True,
            cache_revisit=True,
            reason="all active single-unit neighbors already paid; cache-only local replay",
        )
        return parent, sequence, metadata

    def unseen_local(self, parent, seen, rng):
        """Return an unseen single-unit variant of ``parent``'s sequence, or raise if none remain."""
        pairs = sorted(self.memory.target_pairs)
        paired = {p for pair in pairs for p in pair}
        units = [*pairs, *((p,) for p in range(len(self.target_structure)) if p not in paired)]
        for i in rng.permutation(len(units)):
            unit = units[int(i)]
            values = ["AU", "UA", "GC", "CG", "GU", "UG"] if len(unit) == 2 else list("ACGU")
            current = "".join(parent.sequence[p] for p in unit)
            values = [v for v in values if v != current]
            rng.shuffle(values)
            for v in values:
                chars = list(parent.sequence)
                for pos, base in zip(unit, v):
                    chars[pos] = base
                seq = "".join(chars)
                if seq not in seen:
                    return seq, {"positions": list(unit), "actual_extent": 1}
        raise RuntimeError("Single-unit proposal neighborhood exhausted")

    def summary(self, status="complete"):
        """Return a summary dictionary of this run's call counts, timings, and search state."""
        physical = self.scorer.physical_calls - self.initial_physical - self.diagnostic_physical
        forwards = self.scorer.batch_forwards - self.initial_forwards - self.diagnostic_forwards
        gpu_memory = None
        try:
            import torch

            if torch.cuda.is_initialized():
                gpu_memory = torch.cuda.max_memory_allocated() / 2**20
        except ImportError:
            pass
        return dict(
            entry_date=datetime.now(ZoneInfo("America/Chicago")).date().isoformat(),
            experiment_id="H-126",
            variant=self.config.get("id"),
            call_semantics="search_calls_excluding_roots",
            target_id=self.target_id,
            seed=self.seed,
            status=status,
            verifier_budget=self.budget,
            root_logical_calls=96,
            logical_calls=self.memory.calls,
            total_logical_calls=96 + self.memory.calls,
            first_exact_call=self.first_exact_call,
            first_exact_id=self.first_exact_id,
            best_residual=self.memory.best_residual,
            physical_calls=physical,
            model_forwards=forwards,
            cached_logical_calls=self.memory.calls - physical,
            initialization_physical_calls=self.initial_physical,
            initialization_model_forwards=self.initial_forwards,
            diagnostic_logical_calls=self.diagnostic_calls,
            diagnostic_physical_calls=self.diagnostic_physical,
            diagnostic_model_forwards=self.diagnostic_forwards,
            wall_seconds=time.perf_counter() - self.started,
            verifier_seconds=self.verifier_seconds,
            proposal_seconds=self.proposal_seconds,
            memory_seconds=self.memory_seconds,
            cpu_peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            gpu_peak_memory_mb=gpu_memory,
            operator_usage=self.policy.decisions,
            stream_calls={s.id: s.calls for s in self.streams.values()},
            archive_resurrections=len(self.resurrection_events),
            state_count=len(self.memory.nodes),
            retained_archive_size=len(self.retained_archive),
            unique_sequences=len(self.memory.sequence_index),
            residual_states=len(self.memory.residual_index),
        )

    def run(self):
        """Run the search to completion: budget exhausted or an exact structure found."""
        while self.memory.calls < self.budget and self.first_exact_call is None:
            self.step()
        result = self.summary()
        if self.output_dir:
            write_json(self.output_dir / "summary.json", result)
            write_json(
                self.output_dir / "streams_final.json",
                {k: asdict(s) for k, s in self.streams.items()},
            )
        self.journal.close()
        return result
