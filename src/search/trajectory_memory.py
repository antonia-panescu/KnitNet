"""Complete evaluated search history, lineage statistics and persistent streams.

Only predecision information is exposed to policies. Descendant labels belong
to post-run diagnostics. This module has no dependency on the folding model.
"""

from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict, deque
import copy
from dataclasses import dataclass, field, asdict
from typing import Any


from src.search.structures import canonical_pair_set


def residual_distance(a, b) -> float:
    """Return the Jaccard distance between residual edge sets ``a`` and ``b``."""
    a, b = set(map(tuple, a)), set(map(tuple, b))
    return len(a ^ b) / max(1, len(a | b))


def sequence_distance(a: str, b: str) -> float:
    """Return the normalized Hamming distance between sequences ``a`` and ``b``."""
    return sum(x != y for x, y in zip(a, b)) / max(1, len(a))


@dataclass
class Candidate:
    """One evaluated search state: a candidate sequence, its residual, and search metadata."""

    id: str
    sequence: str
    predicted_structure: str
    residual: tuple[tuple[int, int], ...]
    residual_size: int
    score: float
    margin: float
    margins: tuple[float, ...]
    lineage: str
    stream: str
    parent_id: str
    operator: str
    extent: int
    call: int
    depth: int
    target_id: str = ""
    improved_lineage: bool = False
    improved_global: bool = False
    parent_sequence_distance: int = 0
    parent_residual_distance: int = 0
    recurrence: int = 0
    similar_residual_visits: int = 0
    sequence_novelty: float = 0.0
    residual_novelty: float = 0.0
    sequence_novelty_scope: str = "exact_duplicates_plus_recent_64"
    residual_novelty_scope: str = "approximate_recent_edge_neighbors_128"
    similar_residual_visits_scope: str = "approximate_neighbor_count_lower_bound"
    lineage_call: int = 0
    lineage_best_residual: int = 0
    calls_since_lineage_improvement: int = 0
    calls_since_global_improvement: int = 0
    recent_improvement_rate: float = 0.0
    exploratory: bool = False
    action: dict[str, Any] = field(default_factory=dict)
    context: dict[str, Any] = field(default_factory=dict)
    accepted: bool = False
    protection_chain: str = ""
    protection_remaining: int = 0
    protection_anchor: float = 0.0
    degradation: float = 0.0

    @property
    def priority(self):
        """Return the scalar tuple used to rank candidates, including an ID tie break."""
        # The exact scalar_population ordering of the base search, including ID tie break.
        return self.margin, self.score, -self.residual_size, -self.depth, self.id

    @property
    def objective(self):
        """Scientific progress excludes survivor depth/identity tie breakers."""
        return self.margin, self.score, -self.residual_size

    def to_dict(self):
        """Return the candidate as a plain dict, adding ``exact`` and ``phi`` convenience fields."""
        d = asdict(self)
        d["exact"] = self.residual_size == 0
        d["phi"] = self.margin
        return d


@dataclass
class Lineage:
    """Aggregate statistics for one lineage of descendant candidates."""

    id: str
    ids: list[str] = field(default_factory=list)
    calls: int = 0
    last_improvement: int = 0
    best_id: str = ""
    best_residual: int = 1 << 30
    last_residual_improvement: int = 0
    operator_stats: dict[str, dict] = field(default_factory=dict)


@dataclass
class Stream:
    """One persistent population of active candidates driven by a shared strategy."""

    id: str
    active: list[str]
    strategy: str = "C1"
    best_id: str = ""
    history: list[str] = field(default_factory=list)
    calls: int = 0
    last_improvement: int = 0
    exploration_state: str = "LOCAL"
    operator_stats: dict[str, dict] = field(default_factory=dict)
    paused: bool = False
    last_allocation: int = 0
    creation_call: int = 0


def increment_operator(stats: dict, op: str, gain: float, exact: bool, call: int):
    """Update ``stats`` in place with one more use of operator ``op``, its gain, and outcome."""
    s = stats.setdefault(
        op,
        {
            "uses": 0,
            "pulls": 0,
            "successes": 0,
            "improvements": 0,
            "reward": 0.0,
            "solves": 0,
            "recent": [],
        },
    )
    s["uses"] += 1
    s["pulls"] += 1
    s["successes"] += int(gain > 0 or exact)
    s["improvements"] += int(gain > 0)
    s["reward"] += max(0.0, gain) + float(exact)
    s["solves"] += int(exact)
    s["recent"].append(
        {"reward": max(0.0, gain) + float(exact), "improved": gain > 0, "call": call}
    )
    s["recent"] = s["recent"][-64:]


def operator_snapshot(stats: dict, *, recent: bool = False) -> dict:
    """Copy numeric credits, excluding mutable per-operator event arrays."""
    result = {}
    for operator, stat in stats.items():
        if recent:
            rows = stat.get("recent", ())[-64:]
            result[operator] = {
                "count": len(rows),
                "uses": len(rows),
                "reward": sum(float(row.get("reward", 0)) for row in rows),
                "improvements": sum(bool(row.get("improved", False)) for row in rows),
            }
        else:
            result[operator] = {
                key: value for key, value in stat.items() if isinstance(value, (int, float, bool))
            }
    return result


class SearchMemory:
    """Full archive with exact indexes and bounded similar-residual queries."""

    def __init__(self, target_structure: str, target_id: str = ""):
        """Initialize empty indexes, statistics, and caches for ``target_structure``."""
        self.target_structure = target_structure
        self.target_id = target_id
        self.target_pairs = canonical_pair_set(target_structure)
        self.nodes: dict[str, Candidate] = {}
        self.sequence_index: dict[str, str] = {}
        self.residual_index: dict[tuple, list[str]] = defaultdict(list)
        self.edge_index: dict[tuple, set[tuple]] = defaultdict(set)
        self.children: dict[str, list[str]] = defaultdict(list)
        self.lineages: dict[str, Lineage] = {}
        self.operator_stats: dict[str, dict] = {}
        self.edge_counts: Counter = Counter()
        self.interactions: Counter = Counter()
        self.best_id = ""
        self.best_residual = 1 << 30
        self.last_global_improvement = 0
        self.last_residual_improvement = 0
        self.calls = 0
        self.resurrections: Counter = Counter()
        self._recent_nodes: deque[Candidate] = deque(maxlen=64)
        self._edge_recent: dict[tuple, OrderedDict] = defaultdict(OrderedDict)
        self._population_cache: OrderedDict[tuple[str, ...], tuple[float, float]] = OrderedDict()
        self._history_cache: dict[tuple, dict[str, Any]] = {}
        self._history_cache_call = -1

    def similar(self, residual, limit: int = 128, *, exact: bool = False):
        """Return residuals similar to ``residual``, from a bounded recent index or the full index.

        Default queries inspect at most 128 recently visited distinct residual
        sets per incident edge, then rank at most ``limit`` overlap candidates.
        Consequently novelty is an approximate upper bound and visit counts
        are lower bounds. ``exact=True`` searches the complete residual index.
        Exact sequence/residual recurrence always uses the complete indexes.
        """
        if limit <= 0:
            return []
        key = tuple(sorted(map(tuple, residual)))
        keys: set[tuple] = {key} if key in self.residual_index else set()
        hits: Counter = Counter()
        for edge in key:
            hits.update(
                iter(self.edge_index.get(edge, ()) if exact else self._edge_recent.get(edge, ()))
            )
        if exact:
            keys.update(self.residual_index)
        else:
            keys.update(k for k, _ in hits.most_common(limit))
        return sorted(
            ((residual_distance(key, k), k, len(self.residual_index[k])) for k in keys),
            key=lambda x: (x[0], x[1]),
        )[:limit]

    def add(self, node: Candidate) -> Candidate:
        """Insert ``node`` into the archive, updating indexes, lineage, and best-so-far records."""
        if node.id in self.nodes:
            raise ValueError(f"duplicate state ID {node.id}")
        # Caller-owned dictionaries must not change an already observed node.
        node.action = copy.deepcopy(node.action)
        node.context = compact_context(node.context)
        node.residual = tuple(sorted(map(tuple, node.residual)))
        new_sequence = node.sequence not in self.sequence_index
        node.action["operator_credit_eligible"] = new_sequence
        node.target_id = self.target_id
        parent = self.nodes.get(node.parent_id)
        lineage = self.lineages.setdefault(node.lineage, Lineage(node.lineage))
        node.recurrence = len(self.residual_index.get(node.residual, ()))
        neighbors = self.similar(node.residual)
        node.similar_residual_visits = sum(n for d, _, n in neighbors if d <= 0.2)
        node.residual_novelty = min((d for d, _, _ in neighbors), default=1.0)
        # Sequence novelty is explicitly relative to a bounded recent archive;
        # exact duplicate detection always uses the complete sequence index.
        node.sequence_novelty = (
            0.0
            if not new_sequence
            else min(
                (sequence_distance(node.sequence, x.sequence) for x in self._recent_nodes),
                default=1.0,
            )
        )
        if parent:
            lineage.calls += 1
            self.calls = max(self.calls, node.call)
            node.parent_sequence_distance = sum(
                a != b for a, b in zip(node.sequence, parent.sequence)
            )
            node.parent_residual_distance = len(set(node.residual) ^ set(parent.residual))
            self.children[parent.id].append(node.id)
            removed = set(parent.residual) - set(node.residual)
            introduced = set(node.residual) - set(parent.residual)
            for a in removed:
                for b in introduced:
                    self.interactions[(a, b)] += 1
            # A replay consumes a logical attempt but supplies no new operator
            # outcome evidence. A sequence first seen by this search remains
            # eligible even when an external shared verifier cache supplies it.
            gain = (
                max(0.0, float(parent.residual_size - node.residual_size)) if new_sequence else 0.0
            )
            exact_credit = node.residual_size == 0 and new_sequence
            increment_operator(self.operator_stats, node.operator, gain, exact_credit, node.call)
            increment_operator(lineage.operator_stats, node.operator, gain, exact_credit, node.call)
        node.improved_lineage = (
            not lineage.best_id or node.objective > self.nodes[lineage.best_id].objective
        )
        node.improved_global = (
            not self.best_id or node.objective > self.nodes[self.best_id].objective
        )
        if node.improved_lineage:
            lineage.last_improvement = lineage.calls
        if node.improved_global:
            self.last_global_improvement = node.call
        # Preserve the base search's deterministic best representative and survivor ordering
        # without falsely treating a depth/ID tie break as useful progress.
        if not lineage.best_id or node.priority > self.nodes[lineage.best_id].priority:
            lineage.best_id = node.id
        if not self.best_id or node.priority > self.nodes[self.best_id].priority:
            self.best_id = node.id
        if node.residual_size < lineage.best_residual:
            lineage.best_residual = node.residual_size
            lineage.last_residual_improvement = lineage.calls
        if node.residual_size < self.best_residual:
            self.best_residual = node.residual_size
            self.last_residual_improvement = node.call
        node.calls_since_lineage_improvement = lineage.calls - lineage.last_improvement
        node.calls_since_global_improvement = self.calls - self.last_global_improvement
        node.lineage_call = lineage.calls
        node.lineage_best_residual = lineage.best_residual
        node.recent_improvement_rate = (
            int(node.improved_lineage)
            + sum(self.nodes[x].improved_lineage for x in lineage.ids[-63:])
        ) / min(64, len(lineage.ids) + 1)
        self.nodes[node.id] = node
        self.sequence_index.setdefault(node.sequence, node.id)
        self.residual_index[node.residual].append(node.id)
        for edge in node.residual:
            self.edge_index[edge].add(node.residual)
            self.edge_counts[edge] += 1
            recent = self._edge_recent[edge]
            recent[node.residual] = None
            recent.move_to_end(node.residual)
            if len(recent) > 128:
                recent.popitem(last=False)
        lineage.ids.append(node.id)
        self._recent_nodes.append(node)
        return node

    def ranked(self, ids):
        """Return ``ids`` deduplicated by sequence and sorted by descending priority."""
        unique = {}
        for i in ids:
            x = self.nodes[i]
            if x.sequence not in unique or x.priority > self.nodes[unique[x.sequence]].priority:
                unique[x.sequence] = i
        return sorted(unique.values(), key=lambda i: self.nodes[i].priority, reverse=True)

    def context(
        self,
        parent: Candidate,
        population: list[str],
        budget: int,
        batch_slot: int = 0,
        history_window: int | None = 64,
        *,
        population_diversity: tuple[float, float] | None = None,
    ) -> dict:
        """Return frozen predecision features for ``parent``, using the full lineage when unwindowed.

        Population geometry is cached by immutable state IDs. The complete
        archive remains queryable, but unused full visit-count maps and repeated
        pairwise diversity calculations are not materialized per proposal.
        """
        if history_window is not None and history_window < 1:
            raise ValueError("history_window must be positive or None")
        lineage = self.lineages[parent.lineage]
        population_key = tuple(population)
        if population_diversity is not None:
            div_seq, div_res = map(float, population_diversity)
        elif population_key in self._population_cache:
            div_seq, div_res = self._population_cache[population_key]
            self._population_cache.move_to_end(population_key)
        else:
            div_seq, div_res = diversity([self.nodes[x] for x in population])
            self._population_cache[population_key] = (div_seq, div_res)
            if len(self._population_cache) > 16:
                self._population_cache.popitem(last=False)
        if self._history_cache_call != self.calls:
            self._history_cache.clear()
            self._history_cache_call = self.calls
        history_key = (parent.lineage, len(lineage.ids), history_window)
        core = self._history_cache.get(history_key)
        if core is None:
            ids = lineage.ids if history_window is None else lineage.ids[-history_window:]
            history = [self.nodes[x] for x in ids]
            residual_history = [x.residual for x in history]
            velocity = (
                (
                    max(0, history[0].lineage_best_residual - history[-1].lineage_best_residual)
                    / max(1, history[-1].lineage_call - history[0].lineage_call)
                )
                if history
                else 0.0
            )
            counters = Counter(e for x in history for e in x.residual)
            interaction = Counter()
            exchanges = []
            for x in history:
                p = self.nodes.get(x.parent_id)
                if p:
                    interaction.update(
                        (a, b)
                        for a in set(p.residual) - set(x.residual)
                        for b in set(x.residual) - set(p.residual)
                    )
                    if x.operator in {"local", "residual"}:
                        exchanges.append(
                            bool(set(p.residual) - set(x.residual))
                            and bool(set(x.residual) - set(p.residual))
                        )
            exchange_rate = sum(exchanges) / len(exchanges) if exchanges else 0.0
            history_rows = [
                {
                    "id": x.id,
                    "parent_id": x.parent_id,
                    "call": x.call,
                    "lineage_call": x.lineage_call,
                    "residual": x.residual,
                    "residual_size": x.residual_size,
                    "best_residual": x.lineage_best_residual,
                    "score": x.score,
                    "margin": x.margin,
                    "improved": x.improved_lineage,
                    "operator": x.operator,
                    "operator_credit_eligible": x.action.get("operator_credit_eligible", True),
                }
                for x in history
            ]
            core = {
                "residual_history": residual_history,
                "exchange_rate": exchange_rate,
                "residual_counts": Counter(residual_history),
                "progress_rate": velocity,
                "edge_counts": dict(counters),
                "interaction_edges": dict(interaction),
                "history_rows": history_rows,
                "lineage_operator_stats": operator_snapshot(lineage.operator_stats),
            }
            self._history_cache[history_key] = core
        residual_history = core["residual_history"]
        recurrence = sum(
            count
            for item, count in core["residual_counts"].items()
            if residual_distance(parent.residual, item) <= 0.2
        )
        # Chronological siblings are not ancestry edges. Detect cycles only
        # on the selected parent's real chain; retain separate evidence that
        # actual local parent-child repairs repeatedly trade one error for one.
        ancestry = []
        cursor = parent
        while cursor is not None and (history_window is None or len(ancestry) < history_window):
            ancestry.append(cursor.residual)
            cursor = self.nodes.get(cursor.parent_id)
        ancestry.reverse()
        cycle = 0.0
        if len(ancestry) >= 4:
            a, b, c, d = ancestry[-4:]
            if a != b:
                cycle = max(0.0, 1.0 - (residual_distance(a, c) + residual_distance(b, d)) / 2)
        oscillation = max(cycle, core["exchange_rate"])
        observed_residuals = {self.nodes[x].residual for x in population} | {parent.residual}
        visit_counts = {key: len(self.residual_index.get(key, ())) for key in observed_residuals}
        # Everything a caller can retain is independent of subsequently updated
        # counters. History row dictionaries contain immutable scalar/tuple data.
        history_rows = [dict(row) for row in core["history_rows"]]
        result = {
            "call": self.calls,
            "budget": budget,
            "lineage_id": parent.lineage,
            "candidate_id": parent.id,
            "_history_cache_token": (
                self.target_id,
                parent.lineage,
                len(lineage.ids),
                lineage.ids[-1],
                history_window,
            ),
            "lineage_calls": lineage.calls,
            "lineage_calls_since_improvement": lineage.calls - lineage.last_improvement,
            "global_calls_since_improvement": self.calls - self.last_global_improvement,
            "residual_calls_since_improvement": lineage.calls - lineage.last_residual_improvement,
            "residual_stagnation": lineage.calls - lineage.last_residual_improvement,
            "residual": parent.residual,
            "residual_size": parent.residual_size,
            "recurrence": recurrence,
            "oscillation": oscillation,
            "residual_ancestry_cycle": cycle,
            "residual_exchange_rate": core["exchange_rate"],
            "progress_rate": core["progress_rate"],
            "sequence_diversity": div_seq,
            "residual_diversity": div_res,
            "margin": parent.margin,
            "depth": parent.depth,
            "operator_stats": operator_snapshot(self.operator_stats),
            "recent_operator_stats": operator_snapshot(self.operator_stats, recent=True),
            "lineage_operator_stats": {
                op: dict(stat) for op, stat in core["lineage_operator_stats"].items()
            },
            "residual_history": list(ancestry),
            "ancestry_residual_history": list(ancestry),
            "improvement_history": history_rows,
            "lineage_history": history_rows,
            "history_horizon": "full" if history_window is None else history_window,
            "memory_observations": len(history_rows),
            "repeated_edges": dict(core["edge_counts"]),
            "edge_counts": dict(core["edge_counts"]),
            "interaction_edges": dict(core["interaction_edges"]),
            "population_residuals": [self.nodes[x].residual for x in population],
            "residual_visit_counts": visit_counts,
            "residual_visit_counts_scope": "current_population_and_parent; complete index in SearchMemory",
            "basin_visits": len(self.residual_index.get(parent.residual, ())),
            "target_units": len(self.target_structure) - len(self.target_pairs),
            "batch_slot": batch_slot,
            "batch_size": 32,
            "ancestry_depth": parent.depth,
            "recent_improvement_rate": core["progress_rate"],
            "residual_recurrence": recurrence,
            "calls_since_lineage_improvement": lineage.calls - lineage.last_improvement,
            "calls_since_global_improvement": self.calls - self.last_global_improvement,
        }
        return result

    def archived(self, kind: str, active: list[str]) -> str | None:
        """Return an archived candidate ID chosen by ``kind``, or None if none qualify."""
        active_set = set(active)
        candidates = [
            x for i, x in self.nodes.items() if i not in active_set and self.resurrections[i] < 2
        ]
        if not candidates:
            return None
        dominant = Counter(self.nodes[i].residual for i in active).most_common(1)[0][0]
        if kind in {"non_dominant", "novelty", "graph", "retention"}:
            candidates = [x for x in candidates if residual_distance(x.residual, dominant) >= 0.3]
        if kind == "near_exact":
            candidates = [x for x in candidates if 0 < x.residual_size <= 2]
        if not candidates:
            return None
        candidates.sort(key=lambda x: x.priority, reverse=True)
        # Quality shortlist retains exact-objective pressure. Novelty is used
        # for archive choice rather than replacing the survivor objective.
        if kind in {"novelty", "underexplored", "graph", "retention"}:
            candidates = candidates[: max(8, len(candidates) // 4)]
        if kind in {"novelty", "retention"}:
            chosen = max(
                candidates,
                key=lambda x: (
                    residual_distance(x.residual, dominant),
                    -len(self.residual_index[x.residual]),
                    x.priority,
                ),
            )
        elif kind == "underexplored":
            chosen = min(
                candidates,
                key=lambda x: (self.lineages[x.lineage].calls, len(self.children[x.id]), -x.margin),
            )
        elif kind == "graph":
            chosen = max(
                candidates,
                key=lambda x: (
                    int(len(self.children[x.id]) == 0),
                    x.depth / (1 + len(self.children[x.id])),
                    -len(self.residual_index[x.residual]),
                    x.priority,
                ),
            )
        else:
            chosen = candidates[0]
        return chosen.id


def diversity(population: list[Candidate]) -> tuple[float, float]:
    """Return the average pairwise sequence and residual distance for ``population``."""
    if len(population) < 2:
        return 0.0, 0.0
    seq, res, n = 0.0, 0.0, 0
    for i, x in enumerate(population):
        for y in population[i + 1 :]:
            seq += sequence_distance(x.sequence, y.sequence)
            res += residual_distance(x.residual, y.residual)
            n += 1
    return seq / n, res / n


def compact_context(context: dict) -> dict:
    """Preserve decision features without duplicating the full archive per row."""
    skip = {
        "residual_history",
        "ancestry_residual_history",
        "improvement_history",
        "lineage_history",
        "population_residuals",
        "_history_cache_token",
        "residual_visit_counts",
        "edge_counts",
        "repeated_edges",
        "interaction_edges",
    }
    result = {}
    for key, value in context.items():
        if key in skip:
            continue
        if key in {"operator_stats", "recent_operator_stats", "lineage_operator_stats"}:
            result[key] = operator_snapshot(value)
        else:
            result[key] = copy.deepcopy(value)
    return result
