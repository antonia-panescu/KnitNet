"""Ablation-configurable variant of the repair search, derived from ``JointRepair``.

This implementation is used only for ablation studies. Other code continues to
import and use ``JointRepair`` directly. It performs context-scoped
counterexample synthesis over joint nucleotide assignments: the restricted
subproblem remembers error predicates and verified assignments, its solver
enumerates small domains, and otherwise optimizes a nonlinear assignment
surrogate over beam neighborhoods and crossovers with exploration. Every
proposed solution is checked by the full folding oracle. Counterexamples
extend the predicates and, when needed, the variable scope. No inferred local
failure is treated as a sound global forbidden assignment.
"""

from __future__ import annotations

from collections import Counter
from itertools import product
import math

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge

from src.search.repair_units import structural_units

PAIR_VALUES = ("AU", "UA", "GC", "CG", "GU", "UG")
BASE_VALUES = tuple("ACGU")


class Pat4Repair:
    """One ablation-configurable episode of the repair search, anchored at one candidate."""

    def __init__(self, anchor, memory, config, episode_id, rng):
        """Set up the episode and diagnose its initial scope and constraints."""
        self.anchor = anchor
        self.memory = memory
        self.config = config
        self.id = episode_id
        self.mode = config.get("joint_mode", "full")
        self.ablation = config.get("pat4_ablation", "none")
        if self.ablation not in {
            "none",
            "scope_random",
            "no_surrogate",
            "fixed_problem",
            "no_protected_beam",
        }:
            raise ValueError("Unregistered search ablation")
        self.surrogate = config.get("pat4_surrogate", config.get("joint_surrogate", "extra_trees"))
        if self.surrogate not in {"extra_trees", "ridge"}:
            raise ValueError("Unregistered search surrogate")
        self.calls_at_improvement = 0
        if self.mode not in {"full", "group_only", "unguided"}:
            raise ValueError("Unregistered joint-repair mode")
        self.units = structural_units(memory.target_structure)
        self.owner = {p: i for i, unit in enumerate(self.units) for p in unit}
        self.alphabets = [PAIR_VALUES if len(unit) == 2 else BASE_VALUES for unit in self.units]
        self.observations = {anchor.sequence: anchor}
        self.calls = 0
        self.round = 0
        self.version = 0
        self.stall = 0
        self.events = []
        self.closed = False
        self.close_reason = None
        self.start_call = memory.calls
        self.constraints = set()
        self.initial_conflict = set()
        self.refinements = 0
        self.joint_model_fits = 0
        self.last_proposal_info = {}
        self._diagnose(rng)
        self.best_loss = self.loss(anchor)
        self.beam = [anchor]

    def _emit(self, kind, **data):
        self.events.append(
            dict(
                type=kind, episode_id=self.id, version=self.version, call=self.memory.calls, **data
            )
        )

    def _diagnose(self, rng):
        """Compute the initial variable scope and constraint set from the anchor's error history."""
        # Only actual ancestors: sibling evaluation order is not an A/B/A cycle.
        errors = Counter(self.anchor.residual)
        cursor = self.anchor
        ancestor_ids = []
        for _ in range(16):
            ancestor_ids.append(cursor.id)
            errors.update(cursor.residual)
            if cursor.parent_id not in self.memory.nodes:
                break
            cursor = self.memory.nodes[cursor.parent_id]
        adjacency = {i: set() for i in range(len(self.units))}
        for a, b in errors:
            u, v = self.owner[a], self.owner[b]
            adjacency[u].add(v)
            adjacency[v].add(u)
        current = set(self.anchor.residual)
        edge = max(current, key=lambda e: (errors[e], -e[0], -e[1]))
        scope = {self.owner[p] for p in edge}
        frontier = list(sorted(scope))
        while frontier:
            u = frontier.pop()
            for v in sorted(adjacency[u] - scope):
                scope.add(v)
                frontier.append(v)
        # A single missing target pair needs a neighboring degree of freedom.
        if len(scope) == 1 and len(self.units) > 1:
            near = sorted(
                set(range(len(self.units))) - scope,
                key=lambda v: (
                    min(abs(p - q) for u in scope for p in self.units[u] for q in self.units[v]),
                    v,
                ),
            )
            scope.add(near[0])
        self.initial_conflict = {e for e in current if any(self.owner[p] in scope for p in e)}
        self.constraints = set(self.initial_conflict)
        guided_scope = tuple(sorted(scope))
        if self.mode == "unguided" or self.ablation == "scope_random":
            scope = self.random_scope(scope, rng)
        self.scope = tuple(sorted(scope))
        self._emit(
            "diagnose",
            anchor_id=self.anchor.id,
            scope=self.scope,
            initial_conflict=sorted(self.initial_conflict),
            ancestors=ancestor_ids,
            mode=self.mode,
            guided_scope=guided_scope,
            outside_context=self.outside_context(),
        )

    def random_scope(self, shape, rng, existing=()):
        """Return a random scope with the same per-size unit counts as ``shape``."""
        chosen = set(existing)
        counts = Counter(len(self.units[u]) for u in shape)
        present = Counter(len(self.units[u]) for u in chosen)
        for size, count in sorted(counts.items()):
            pool = [
                u for u in range(len(self.units)) if len(self.units[u]) == size and u not in chosen
            ]
            take = max(0, count - present[size])
            chosen.update(map(int, rng.choice(pool, size=min(take, len(pool)), replace=False)))
        return chosen

    def outside_context(self):
        """Return the (position, base) pairs held fixed outside the current scope."""
        inside = {p for u in self.scope for p in self.units[u]}
        return [(p, nt) for p, nt in enumerate(self.anchor.sequence) if p not in inside]

    def assignment(self, sequence):
        """Return the substring assigned to each scope unit in ``sequence``."""
        return tuple("".join(sequence[p] for p in self.units[u]) for u in self.scope)

    def sequence(self, assignment):
        """Build a full sequence by applying ``assignment`` to the anchor's scope units."""
        chars = list(self.anchor.sequence)
        for u, value in zip(self.scope, assignment, strict=True):
            for p, nt in zip(self.units[u], value, strict=True):
                chars[p] = nt
        return "".join(chars)

    def loss(self, node):
        """Return the ranking key for ``node``: constraint violations, residual size, and margin."""
        residual = set(node.residual)
        violations = len(residual & self.constraints) if self.mode != "unguided" else len(residual)
        return (violations, len(residual), -node.margin)

    def features(self, sequences):
        """Build a one-hot feature matrix over scope-unit values for ``sequences``."""
        # One-hot categories avoid imposing a fictitious nucleotide ordering.
        out = np.zeros(
            (len(sequences), sum(len(self.alphabets[u]) + 1 for u in self.scope)), dtype=np.float32
        )
        encoded = np.frombuffer("".join(sequences).encode("ascii"), dtype=np.uint8).reshape(
            len(sequences), -1
        )
        offset = 0
        for u in self.scope:
            values = encoded[:, self.units[u]]
            for i, value in enumerate(self.alphabets[u]):
                out[:, offset + i] = np.all(
                    values == np.frombuffer(value.encode("ascii"), dtype=np.uint8), axis=1
                )
            n = len(self.alphabets[u])
            out[:, offset + n] = out[:, offset : offset + n].sum(axis=1) == 0
            offset += n + 1
        return out

    def _pool(self, rng):
        """Generate candidates: exhaustive enumeration when small, else beam-based search."""
        domains = [self.alphabets[u] for u in self.scope]
        domain_size = math.prod(map(len, domains))
        limit = int(self.config.get("joint_pool_size", 1024))
        exhaustive = domain_size <= int(self.config.get("joint_enumeration_limit", 4096))
        candidates = {}
        if exhaustive:
            for values in product(*domains):
                candidates[self.sequence(values)] = "enumeration"
        else:
            # Systematic one-coordinate neighborhoods retain all other values
            # of a verified joint assignment; crossover transfers whole blocks.
            beam_assignments = [self.assignment(node.sequence) for node in self.beam]
            for values in beam_assignments:
                base = list(values)
                for j, domain in enumerate(domains):
                    for value in domain:
                        child = base.copy()
                        child[j] = value
                        candidates[self.sequence(child)] = "beam_coordinate"
            for _ in range(limit):
                a = list(beam_assignments[int(rng.integers(len(self.beam)))])
                b = beam_assignments[int(rng.integers(len(self.beam)))]
                mask = rng.random(len(a)) < 0.5
                child = [b[j] if mask[j] else a[j] for j in range(len(a))]
                # Coupled moves can cross a valley even when each single edit is bad.
                for j in rng.choice(len(a), size=min(2, len(a)), replace=False):
                    child[j] = domains[j][int(rng.integers(len(domains[j])))]
                candidates[self.sequence(child)] = "joint_crossover"
            for _ in range(max(64, limit // 4)):
                values = [d[int(rng.integers(len(d)))] for d in domains]
                candidates[self.sequence(values)] = "joint_exploration"
        # Exact full-sequence memoization is sound only in this fixed context.
        candidates = {s: origin for s, origin in candidates.items() if s not in self.observations}
        return candidates, exhaustive, domain_size

    def propose(self, count, rng):
        """Propose up to ``count`` joint-assignment candidates, optionally ranked by a surrogate."""
        # Enforce the fixed subproblem budget here as well as in the outer
        # engine. A final one-call outer batch reserves its only slot for
        # local search and therefore legitimately requests zero joint work.
        count = min(int(count), int(self.config.get("joint_episode_calls", 512)) - self.calls)
        if self.closed or count <= 0:
            return []
        begin_constraints = sorted(self.constraints)
        if self.mode == "group_only":
            candidates = {}
            for _ in range(max(128, count * 32)):
                values = [
                    self.alphabets[u][int(rng.integers(len(self.alphabets[u])))] for u in self.scope
                ]
                seq = self.sequence(values)
                if seq not in self.observations:
                    candidates[seq] = "independent_group_sample"
            exhaustive, domain_size = False, math.prod(len(self.alphabets[u]) for u in self.scope)
        else:
            candidates, exhaustive, domain_size = self._pool(rng)
        sequences = sorted(candidates)
        predicted = {}
        selection_roles = {}
        if (
            len(self.observations) >= 8
            and self.mode != "group_only"
            and self.ablation != "no_surrogate"
            and sequences
        ):
            nodes = list(self.observations.values())
            # Two outputs distinguish satisfying remembered predicates from
            # the complete fold's remaining defects. Every output is observed.
            if self.surrogate == "extra_trees":
                model = ExtraTreesRegressor(
                    n_estimators=16,
                    max_depth=10,
                    n_jobs=1,
                    random_state=42,
                    min_samples_leaf=1,
                    max_features=1.0,
                )
                model_name = "extra_trees_nonlinear_categorical_16_depth10"
            else:
                model = Ridge(alpha=1.0, fit_intercept=True)
                model_name = "ridge_additive_categorical_alpha1_intercept"
            y = np.asarray([self.loss(n)[:2] for n in nodes], dtype=np.float32)
            model.fit(self.features([n.sequence for n in nodes]), y)
            values = model.predict(self.features(sequences))
            predicted = {s: list(map(float, v)) for s, v in zip(sequences, values, strict=True)}
            order = sorted(sequences, key=lambda s: (*predicted[s], s))
            self.joint_model_fits += 1
            self._emit(
                "fit_joint_assignment_model",
                observations=len(nodes),
                variables=len(self.scope),
                active_constraints=len(self.constraints),
                predicted_assignments=len(sequences),
                model=model_name,
            )
            exploit = min(len(order), count - max(1, count // 4))
            selected = order[:exploit]
            selection_roles = {s: "surrogate_ranked" for s in selected}
            remaining = [s for s in sequences if s not in set(selected)]
            if remaining:
                selected += [
                    remaining[int(i)]
                    for i in rng.choice(
                        len(remaining),
                        size=min(count - len(selected), len(remaining)),
                        replace=False,
                    )
                ]
        else:
            selected = (
                [
                    sequences[int(i)]
                    for i in rng.choice(
                        len(sequences), size=min(count, len(sequences)), replace=False
                    )
                ]
                if sequences
                else []
            )
        self.last_proposal_info = dict(
            exhaustive_domain=exhaustive,
            domain_size=domain_size,
            pool_size=len(sequences),
            predicates=begin_constraints,
        )
        proposals = []
        for seq in selected:
            changed = [
                u
                for u in self.scope
                if any(seq[p] != self.anchor.sequence[p] for p in self.units[u])
            ]
            if not changed:
                continue
            action = dict(
                operator="joint_repair",
                episode_id=self.id,
                scope=list(self.scope),
                representation_version=self.version,
                selected_units=changed,
                changed_units=changed,
                extent=len(changed),
                actual_extent=len(changed),
                joint_assignment=list(self.assignment(seq)),
                proposal_origin=candidates[seq],
                predicted_violations=predicted.get(seq),
                constraint_pairs=begin_constraints,
                selection_role=selection_roles.get(
                    seq, "random_exploration" if predicted else "uniform"
                ),
                pat4_ablation=self.ablation,
                pat4_surrogate=self.surrogate,
                pair_unit_count=sum(len(self.units[u]) == 2 for u in changed),
                singleton_unit_count=sum(len(self.units[u]) == 1 for u in changed),
                refinement_mode=self.mode,
                controller_state="JOINT_SYNTHESIZE_VERIFY_REFINE",
            )
            proposals.append((seq, action))
        return proposals

    def observe(self, children, rng):
        """Update state from evaluated children, expanding constraints or scope as needed."""
        if not children:
            self.refine_scope(
                rng,
                (
                    "restricted_domain_exhausted"
                    if self.last_proposal_info.get("exhaustive_domain")
                    else "proposal_pool_exhausted"
                ),
            )
            return
        old_constraints = set(self.constraints)
        prior_best = min(self.loss(n) for n in self.observations.values())
        best = min(children, key=self.loss)
        new_best = self.loss(best)
        self.stall = 0 if new_best < prior_best else self.stall + 1
        self.calls += len(children)
        self.round += 1
        if new_best < prior_best:
            self.calls_at_improvement = self.calls
        for child in children:
            self.observations.setdefault(child.sequence, child)
            remaining = set(child.residual)
            prior = set(map(tuple, child.action["constraint_pairs"]))
            child.action.update(
                diagnosed_conflict_resolved=not bool(remaining & self.initial_conflict),
                active_constraints_satisfied=not bool(remaining & prior),
                remaining_diagnosed_errors=len(remaining & self.initial_conflict),
                new_counterexample_pairs=sorted(remaining - prior),
                exact_full_verifier=not remaining,
                surrogate_false_feasible=bool(
                    child.action.get("predicted_violations") is not None
                    and child.action["predicted_violations"][0] <= 0.25
                    and remaining & prior
                ),
            )
        # Only the best proposed restricted solution introduces new predicates.
        # A random bad exploration must not expand the abstraction indiscriminately.
        if self.mode != "unguided" and self.ablation != "fixed_problem":
            new_errors = set(best.residual) - self.constraints
            if new_errors:
                self.constraints |= new_errors
                self.version += 1
                self.refinements += 1
                self._emit(
                    "add_counterexample_predicates",
                    witness=best.id,
                    old_constraints=sorted(old_constraints),
                    introduced=sorted(new_errors),
                    removed=sorted(old_constraints - set(best.residual)),
                    outside_error_units=sorted(
                        {self.owner[p] for e in new_errors for p in e} - set(self.scope)
                    ),
                )
        self.select_beam(self.observations.values())
        self._emit(
            "verify_restricted_solutions",
            evaluated=len(children),
            witness=best.id,
            active_constraints_before=sorted(old_constraints),
            best_remaining_errors=sorted(best.residual),
            diagnosed_conflict_resolved=not bool(set(best.residual) & self.initial_conflict),
            exact=best.residual_size == 0,
            beam_ids=[n.id for n in self.beam],
            evidence_count=len(self.observations),
            joint_calls_since_improvement=self.calls - self.calls_at_improvement,
            stalled_rounds=self.stall,
            **self.last_proposal_info,
        )
        if best.residual_size == 0:
            self.close("exact")
        elif self.calls >= int(self.config.get("joint_episode_calls", 512)):
            self.close("episode_budget")
        elif self.stall >= int(self.config.get("joint_refine_stall_rounds", 2)):
            self.refine_scope(rng, "verified_assignment_search_stalled")
        elif not set(best.residual) & old_constraints and set(best.residual):
            self.refine_scope(rng, "restricted_solution_has_external_counterexample")

    def select_beam(self, nodes):
        """Select the beam of best-ranked and diverse assignments from ``nodes``."""
        ranked = sorted(nodes, key=lambda n: (self.loss(n), n.id))
        width = int(self.config.get("joint_beam_width", 8))
        chosen = ranked[: max(1, width - 2)]
        # Keep alternative verified whole assignments, including worsening paths.
        rest = [n for n in ranked if n.id not in {x.id for x in chosen}]
        assignments = {n.id: np.asarray(self.assignment(n.sequence)) for n in ranked}
        while rest and len(chosen) < width:
            matrix = np.asarray([assignments[n.id] for n in rest])
            distances = np.min(
                np.asarray([np.count_nonzero(matrix != assignments[x.id], axis=1) for x in chosen]),
                axis=0,
            )
            index = max(
                range(len(rest)),
                key=lambda i: (int(distances[i]), -rest[i].residual_size, rest[i].id),
            )
            node = rest[index]
            chosen.append(node)
            rest.remove(node)
        self.beam = chosen

    def restrict_beam_to_survivors(self, survivors):
        """Reselect the beam using only observations whose IDs are in ``survivors``."""
        # All observations still train the surrogate and prevent duplicate
        # calls. Only future proposal parents are censored by outer selection.
        eligible = [n for n in self.observations.values() if n.id in survivors]
        fallback = not eligible
        self.select_beam(eligible or [self.anchor])
        self._emit(
            "outer_selection_beam_filter",
            survivors=sorted(survivors),
            beam_ids=[n.id for n in self.beam],
            anchor_fallback=fallback,
            observations_retained=len(self.observations),
        )

    def refine_scope(self, rng, reason):
        """Expand the variable scope with new units, or close the episode when none remain."""
        if self.ablation == "fixed_problem":
            self._emit("fixed_problem_refinement_suppressed", reason=reason, scope=self.scope)
            if reason in {"restricted_domain_exhausted", "proposal_pool_exhausted"}:
                self.close("fixed_problem_" + reason)
            self.stall = 0
            return
        old = set(self.scope)
        remaining = set(range(len(self.units))) - old
        if not remaining:
            if reason in {"restricted_domain_exhausted", "proposal_pool_exhausted"}:
                self.close(
                    "full_scope_domain_exhausted"
                    if reason == "restricted_domain_exhausted"
                    else "proposal_pool_exhausted"
                )
            self.stall = 0
            return
        desired = min(len(remaining), max(2, len(old)))
        guided_added = None
        if self.mode == "unguided":
            added = set(map(int, rng.choice(sorted(remaining), size=desired, replace=False)))
        else:
            evidence = Counter()
            for n in self.beam:
                for e in n.residual:
                    for p in e:
                        evidence[self.owner[p]] += 1
            ordered = sorted(
                remaining,
                key=lambda u: (
                    -evidence[u],
                    min(abs(p - q) for v in old for p in self.units[u] for q in self.units[v]),
                    u,
                ),
            )
            added = set(ordered[:desired])
            guided_added = sorted(added)
            if self.ablation == "scope_random":
                added = self.random_scope(old | added, rng, existing=old) - old
        self.scope = tuple(sorted(old | added))
        self.version += 1
        self.refinements += 1
        self.stall = 0
        self._emit(
            "expand_joint_problem",
            reason=reason,
            old_scope=sorted(old),
            scope=self.scope,
            added_units=sorted(added),
            guided_added_units=guided_added,
            retained_verified_assignments=len(self.observations),
            outside_context=self.outside_context(),
        )
        # Scope only grows within an episode: every old observation remains valid
        # for the new (less restrictive) fixed outside context.

    def close(self, reason):
        """Mark the episode closed with ``reason`` and emit a closing event."""
        self.closed = True
        self.close_reason = reason
        self._emit(
            "close_joint_problem",
            reason=reason,
            calls=self.calls,
            observations=len(self.observations),
            model_fits=self.joint_model_fits,
            refinements=self.refinements,
            final_scope=self.scope,
        )

    def drain_events(self):
        """Return and clear the buffered events."""
        events, self.events = self.events, []
        return events


from src.search.joint_counterexample_engine import JointCounterexampleEngine


class Pat4AblationEngine(JointCounterexampleEngine):
    """Search engine that drives ``Pat4Repair`` ablation episodes over the candidate archive."""

    def new_episode(self, rng):
        """Start a new ablation episode anchored at the next candidate in ranked order."""
        active = self.memory.ranked(self.active())
        anchor = self.memory.nodes[active[self.episodes % len(active)]]
        self.episodes += 1
        self.episode = Pat4Repair(
            anchor, self.memory, self.config, f"joint_{self.episodes:05d}", rng
        )
        self.flush_episode()

    def step(self, count=None):
        """Advance the episode, restricting its beam to survivors under ``no_protected_beam``."""
        super().step(count)
        if (
            self.episode is not None
            and not self.episode.closed
            and self.config.get("pat4_ablation") == "no_protected_beam"
        ):
            self.episode.restrict_beam_to_survivors(set(self.active()))
            self.flush_episode()
