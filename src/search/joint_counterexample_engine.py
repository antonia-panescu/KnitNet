"""Run the complete joint-repair loop inside the search engine's ordinary fixed call budget."""

from __future__ import annotations

from collections import Counter
import resource
import time

import numpy as np

from src.search.joint_counterexample_repair import JointRepair
from src.search.randomness import stable_search_seed
from src.search.structures import canonical_pair_set
from src.search.trajectory_engine import SearchEngine
from src.search.trajectory_memory import Candidate, compact_context, diversity, increment_operator


class JointCounterexampleEngine(SearchEngine):
    """Search engine that interleaves joint counterexample-repair episodes with local mutation.

    Each generation anchors a repair episode on a repairable candidate from the single
    population stream, proposes joint-repair and local-mutation candidates, folds and
    scores them, and updates the shared population and journal accordingly.
    """

    def __init__(self, config, *args, **kwargs):
        """Initialize the engine with policy fixed to ``C1`` and counterfactual scoring off.

        Raises:
            ValueError: If ``config`` requests multiple streams, survival, or an
                archive, none of which this engine supports.
        """

        config = {**config, "policy": "C1", "counterfactual": False}
        if config.get("streams") or config.get("survival") or config.get("archive"):
            raise ValueError("Joint experiment keeps the ordinary one-stream global population")
        super().__init__(config, *args, **kwargs)
        self.episode = None
        self.episodes = 0
        self.exhausted = False
        self.joint_stats = Counter()
        self.joint_seconds = 0.0

    def flush_episode(self):
        """Drain pending events from the current episode into the journal and stat counters."""

        if self.episode:
            for event in self.episode.drain_events():
                self.journal.append(
                    "joint_refinement.jsonl",
                    {**event, "target_id": self.target_id, "seed": self.seed},
                )
                self.joint_stats[event["type"]] += 1
                self.joint_stats["surrogate_assignments_predicted"] += event.get(
                    "predicted_assignments", 0
                )

    def new_episode(self, rng):
        """Start a new repair episode anchored on the next repairable candidate.

        Anchors are chosen round robin over candidates with a non-empty residual. If no
        repairable candidate remains, sets ``exhausted`` and leaves the episode unset.
        """

        active = self.memory.ranked(self.active())
        # An episode exists to repair a residual, so an exact candidate cannot
        # anchor one: _diagnose takes max() over the anchor's residual and an
        # empty sequence raises. Round-robin over the repairable candidates
        # only; when none remain the target is solved and there is nothing left
        # to diagnose.
        repairable = [i for i in active if self.memory.nodes[i].residual_size]
        self.exhausted = not repairable
        if self.exhausted:
            return
        # Round-robin anchors provide multiple outside contexts; internal beam
        # states survive independently of global margin competition.
        anchor = self.memory.nodes[repairable[self.episodes % len(repairable)]]
        self.episodes += 1
        self.episode = JointRepair(
            anchor, self.memory, self.config, f"joint_{self.episodes:05d}", rng
        )
        self.flush_episode()

    def step(self, count=None):
        """Run one generation of joint-repair and local-mutation proposals.

        Proposes candidates from the active repair episode and from local mutation of the
        current population, folds and scores all of them, updates the population and
        episode state, and appends the resulting records to the journal.
        """

        count = min(32 if count is None else count, self.budget - self.memory.calls)
        if count <= 0:
            return
        begin = time.perf_counter()
        rng = np.random.default_rng(
            stable_search_seed(self.seed, "h126_joint", self.target_id, self.generation)
        )
        stream = self.streams["s0"]
        if self.episode is None or self.episode.closed:
            self.new_episode(rng)
            if self.exhausted:
                return
        joint_quota = min(
            count - max(1, count // 4),
            int(self.config.get("joint_episode_calls", 512)) - self.episode.calls,
        )
        joint = self.episode.propose(max(0, joint_quota), rng)
        if not joint and joint_quota:
            self.episode.observe([], rng)
        self.flush_episode()
        proposals = []
        population = self.active()
        for seq, action in joint:
            parent = self.episode.anchor
            action["beam_source_ids"] = [n.id for n in self.episode.beam]
            context = compact_context(
                self.memory.context(parent, population, self.budget, len(proposals))
            )
            proposals.append((parent, seq, action, context))
        seen = set(self.memory.sequence_index) | {p[1] for p in proposals}
        for slot in range(count - len(proposals)):
            parent = self.memory.nodes[stream.active[slot % len(stream.active)]]
            mutation_rng = np.random.default_rng(
                stable_search_seed(
                    self.seed,
                    "h082_generic_point_pair",
                    self.target_id,
                    self.generation,
                    len(proposals),
                )
            )
            parent, sequence, metadata = self.active_local(
                parent, stream.active, seen, mutation_rng
            )
            seen.add(sequence)
            action = {
                "operator": "local",
                "extent": 1,
                "actual_extent": 1,
                "controller_state": "NATIVE_LOCAL_FLOOR",
                **metadata,
            }
            context = compact_context(
                self.memory.context(parent, population, self.budget, len(proposals))
            )
            proposals.append((parent, sequence, action, context))
        self.proposal_seconds += time.perf_counter() - begin
        physical, forwards = self.scorer.physical_calls, self.scorer.batch_forwards
        start_fold = time.perf_counter()
        folds, flags = self.scorer.score([p[1] for p in proposals])
        self.verifier_seconds += time.perf_counter() - start_fold
        start_update = time.perf_counter()
        children, joint_children = [], []
        initial_call = self.memory.calls
        for j, ((parent, seq, action, context), fold) in enumerate(
            zip(proposals, folds, strict=True)
        ):
            pred = canonical_pair_set(fold.predicted_structure)
            residual = tuple(sorted(self.memory.target_pairs ^ pred))
            node = Candidate(
                f"cand_{initial_call+j:07d}",
                seq,
                fold.predicted_structure,
                residual,
                len(residual),
                len(self.memory.target_pairs & pred) / max(1, len(self.memory.target_pairs | pred)),
                float(fold.min_constraint_margin),
                tuple(fold.constraint_margins),
                parent.lineage,
                "s0",
                parent.id,
                action["operator"],
                int(action["actual_extent"]),
                initial_call + j + 1,
                parent.depth + 1,
                exploratory=action["operator"] == "joint_repair",
                action=action,
                context=context,
            )
            node.action.update(
                physical_verifier_evaluation=bool(flags[j]), fold_cache_reused=not bool(flags[j])
            )
            fresh = seq not in self.memory.sequence_index
            self.memory.add(node)
            children.append(node.id)
            if node.operator == "joint_repair":
                joint_children.append(node)
            stream.calls += 1
            stream.history.append(node.id)
            self.policy.decisions[node.operator] += 1
            increment_operator(
                stream.operator_stats,
                node.operator,
                max(0, parent.residual_size - node.residual_size) if fresh else 0,
                node.residual_size == 0 and fresh,
                node.call,
            )
            if node.priority > self.memory.nodes[stream.best_id].priority:
                stream.best_id = node.id
            if not residual and self.first_exact_call is None:
                self.first_exact_call, self.first_exact_id = node.call, node.id
        joint_start = time.perf_counter()
        if joint_children:
            self.episode.observe(joint_children, rng)
        if self.first_exact_call is not None and not self.episode.closed:
            self.episode.close("global_exact")
        self.flush_episode()
        self.joint_seconds += time.perf_counter() - joint_start
        stream.active = self.survival.select(self.memory, stream.active, children, 32)
        survivors = set(stream.active)
        for cid in children:
            node = self.memory.nodes[cid]
            node.accepted = cid in survivors
            self.journal.append("trajectory.jsonl", node.to_dict())
            if node.operator == "joint_repair":
                self.joint_stats["joint_calls"] += 1
                self.joint_stats["conflict_resolved_candidates"] += int(
                    node.action["diagnosed_conflict_resolved"]
                )
                self.joint_stats["surrogate_false_feasible"] += int(
                    node.action["surrogate_false_feasible"]
                )
        self.generation += 1
        seqdiv, resdiv = diversity([self.memory.nodes[i] for i in stream.active])
        self.memory_seconds += time.perf_counter() - start_update
        self.journal.append(
            "batches.jsonl",
            dict(
                target_id=self.target_id,
                call=self.memory.calls,
                generation=self.generation,
                sequence_diversity=seqdiv,
                residual_diversity=resdiv,
                population_size=len(stream.active),
                residual_states=len(self.memory.residual_index),
                stream_allocations={"s0": count},
                operator_usage=dict(Counter(self.memory.nodes[i].operator for i in children)),
                cached_evaluations=sum(not bool(flag) for flag in flags),
                physical_calls=self.scorer.physical_calls - physical,
                model_forwards=self.scorer.batch_forwards - forwards,
                proposal_seconds=self.proposal_seconds,
                memory_seconds=self.memory_seconds,
                verifier_seconds=self.verifier_seconds,
                wall_seconds=time.perf_counter() - self.started,
                cpu_peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                joint_episode=self.episode.id,
                joint_scope_size=len(self.episode.scope),
                joint_stats=dict(self.joint_stats),
            ),
        )
        self.check_progress(
            "joint_synthesize_verify_refine_batch_complete",
            joint_calls=self.joint_stats["joint_calls"],
            joint_stats=dict(self.joint_stats),
        )

    def summary(self, status="complete"):
        """Return the base engine summary augmented with joint-repair statistics."""

        result = super().summary(status)
        result.update(
            joint_mode=self.config.get("joint_mode"),
            joint_stats=dict(self.joint_stats),
            joint_episodes=self.episodes,
            joint_update_seconds=self.joint_seconds,
            joint_algorithm="context_scoped_joint_synthesis_full_fold_counterexample_refinement",
        )
        return result
