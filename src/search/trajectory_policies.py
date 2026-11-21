"""Operator-selection policies and target-pair-closed mutation operators for the repair search.

Policies consume plain dictionaries so that recorded contexts can be replayed
without invoking a verifier. Extent refers to the number of target-pair or
singleton structural units affected by a mutation. No policy evaluates a
sequence or consumes verifier call budget.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Mapping, Sequence

import numpy as np

from .repair_units import (
    ARNAQUE_CANONICAL_PAIRS,
    ARNAQUE_NUCLEOTIDES,
    structural_units,
)

SHARED_OPERATORS = ("local", "residual", "medium", "broad", "closure", "random")
POLICY_REVISION = "h126-trajectory-policies-v1"


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def _edges(value: Any) -> frozenset[tuple[int, int]]:
    """Accept residuals serialized as lists or pair-delimited strings."""
    result = set()
    if value is None:
        return frozenset()
    if isinstance(value, Mapping):
        value = value.keys()
    for edge in value:
        if isinstance(edge, str):
            import re

            numbers = re.findall(r"\d+", edge)
            if len(numbers) != 2:
                continue
            edge = numbers
        try:
            if len(edge) == 2:
                result.add(tuple(sorted((int(edge[0]), int(edge[1])))))
        except (TypeError, ValueError):
            continue
    return frozenset(result)


def residual_distance(first: Any, second: Any) -> float:
    """Return the Jaccard distance between two residual edge sets."""
    a, b = _edges(first), _edges(second)
    return len(a ^ b) / max(1, len(a | b))


def _stat_values(stat: Any) -> tuple[float, float]:
    if not isinstance(stat, Mapping):
        return 0.0, 0.0
    count = _finite(
        stat.get(
            "count", stat.get("attempts", stat.get("calls", stat.get("uses", stat.get("pulls", 0))))
        )
    )
    reward = _finite(
        stat.get(
            "reward", stat.get("reward_sum", stat.get("improvements", stat.get("successes", 0)))
        )
    )
    return max(0.0, count), max(0.0, reward)


def _prepare_history_features(context: Mapping[str, Any], horizon: int | None) -> dict[str, Any]:
    """Compute parent-independent sufficient statistics for one immutable history window."""
    history = list(
        context.get(
            "lineage_history", context.get("improvement_history", context.get("history", ()))
        )
    )
    if horizon is not None:
        history = history[-horizon:]
    if not history:
        residual = _edges(context.get("residual", ()))
        history = [
            {
                "call": context.get("call", 0),
                "residual_size": context.get("residual_size", len(residual)),
                "residual": residual,
            }
        ]
    residuals = [_edges(row.get("residual", row.get("residual_set", ()))) for row in history]
    calls = [_finite(row.get("lineage_call", index)) for index, row in enumerate(history)]
    sizes = [
        _finite(row.get("residual_size", row.get("r", len(residuals[index]))))
        for index, row in enumerate(history)
    ]
    best_index = min(range(len(sizes)), key=lambda index: (sizes[index], index))
    elapsed = max(0.0, calls[-1] - calls[best_index])
    progress = max(0.0, sizes[0] - min(sizes)) / max(1.0, calls[-1] - calls[0])
    by_id = {row["id"]: row for row in history if "id" in row}
    exchanges = []
    for row in history:
        parent = by_id.get(row.get("parent_id"))
        if parent is not None and row.get("operator", "local") in ("local", "residual"):
            before, after = _edges(parent.get("residual", ())), _edges(row.get("residual", ()))
            exchanges.append(bool(before - after) and bool(after - before))
    operator_stats: dict[str, dict[str, float]] = {}
    for row in history[1:]:
        operator = str(row.get("operator", row.get("action", {}).get("operator", "local")))
        stat = operator_stats.setdefault(operator, {"count": 0.0, "reward": 0.0})
        stat["count"] += 1.0
        stat["reward"] += float(
            bool(row.get("improved", row.get("improved_lineage_best", False)))
            and bool(row.get("operator_credit_eligible", True))
        )
    return {
        "prior_residual_counts": Counter(residuals[:-1]),
        "last_residual": residuals[-1],
        "by_id": by_id,
        "last_id": history[-1].get("id"),
        "elapsed": elapsed,
        "progress": progress,
        "exchange_rate": sum(exchanges) / len(exchanges) if exchanges else 0.0,
        "edge_counts": dict(Counter(edge for item in residuals for edge in item)),
        "operator_stats": operator_stats,
        "observations": len(history),
    }


def history_features(
    context: Mapping[str, Any], horizon: int | None, _prepared: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Compute window features for a context, optionally reusing prepared statistics.

    A window of size one cannot capture recurrence, stagnation, velocity,
    operator credit, or ancestral cycles the way a longer window can. Parent
    residual and ancestry information is evaluated separately even when
    sibling decisions share the same window.
    """
    result = dict(context)
    prepared = _prepare_history_features(context, horizon) if _prepared is None else _prepared
    residual = _edges(context.get("residual", prepared["last_residual"]))
    recurrences = sum(
        count
        for item, count in prepared["prior_residual_counts"].items()
        if residual_distance(residual, item) <= 0.2
    )
    ancestry = list(context.get("ancestry_residual_history", ()))
    if horizon is not None:
        ancestry = ancestry[-horizon:]
    by_id = prepared["by_id"]
    if not ancestry and by_id:
        row = by_id.get(context.get("candidate_id", prepared["last_id"]))
        while row is not None:
            ancestry.append(_edges(row.get("residual", ())))
            row = by_id.get(row.get("parent_id"))
        ancestry.reverse()
    oscillation = 0.0
    if len(ancestry) >= 4:
        a, b, c, d = map(_edges, ancestry[-4:])
        if a != b:
            oscillation = max(0.0, 1.0 - (residual_distance(a, c) + residual_distance(b, d)) / 2.0)
    oscillation = max(oscillation, prepared["exchange_rate"])
    stats = {operator: dict(stat) for operator, stat in prepared["operator_stats"].items()}
    result.update(
        recurrence=recurrences,
        oscillation=oscillation,
        lineage_calls_since_improvement=prepared["elapsed"],
        progress_rate=prepared["progress"],
        residual_stagnation=prepared["elapsed"],
        edge_counts=dict(prepared["edge_counts"]),
        operator_stats=stats,
        lineage_operator_stats=stats,
        residual_history=ancestry,
        memory_observations=prepared["observations"],
        history_horizon="full" if horizon is None else horizon,
    )
    return result


@dataclass
class _Controller:
    mode: int = 0
    scale: float = 1.0
    previous_stagnation: float = 0.0
    last_transition_call: int = -1
    last_escape_call: int = -1_000_000
    random_mode: int = 0
    random_until_call: int = -1


class OperatorPolicy:
    """Configuration-selected operator policy with reversible lineage state.

    The required config key is ``policy`` (``variant`` and ``experiment_id``
    are accepted aliases). Call contexts may set ``forced_operator`` for forks
    or heterogeneous streams. The caller controls random seeds, and this class
    never reseeds them.
    """

    def __init__(self, config: Mapping[str, Any]):
        self.config = dict(config)
        name = str(config.get("policy", config.get("variant", config.get("experiment_id", "C1"))))
        self.name = name.upper().removeprefix("H126-").removeprefix("H-126-").replace("_", "-")
        self.controllers: dict[str, _Controller] = defaultdict(_Controller)
        self.local_floor = float(config.get("local_floor", 0.25))
        if not 0 < self.local_floor < 1:
            raise ValueError("Every policy requires a nonzero local floor below one")
        self.window = int(config.get("window", 128))
        self.threshold = int(config.get("stagnation_threshold", 256))
        self.decisions: Counter[str] = Counter()
        self._prepared_histories: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._prepared_history_call: int | None = None

    @staticmethod
    def _unit_count(context: Mapping[str, Any]) -> int:
        value = context.get("target_units", context.get("unit_count", 32))
        return max(1, int(value) if isinstance(value, (int, float)) else len(value))

    def _action(
        self,
        operator: str,
        count: int,
        exploration: float,
        reason: str,
        rng: np.random.Generator,
        **extra: Any,
    ) -> dict[str, Any]:
        if operator in ("local", "residual"):
            extent = 1
        elif operator == "medium":
            extent = min(count, int(rng.integers(2, max(3, min(8, count) + 1))))
        elif operator == "broad":
            low = max(2, int(math.ceil(count * 0.12)))
            high = max(low + 1, int(math.ceil(count * 0.5)) + 1)
            extent = min(count, int(rng.integers(low, high)))
        elif operator == "random":
            extent = min(count, max(2, int(math.ceil(count * rng.uniform(0.3, 0.8)))))
        elif operator == "shake":
            extent = min(count, max(2, int(math.ceil(count * 0.5))))
        elif operator in ("regional_reset", "crossover"):
            extent = min(count, max(2, int(math.ceil(count * 0.2))))
        else:
            extent = min(count, 2)
        action = {
            "operator": operator,
            "extent": extent,
            "exploration": float(np.clip(exploration, 0, 1 - self.local_floor)),
            "closure_depth": 1,
            "location_policy": (
                "residual" if operator in ("residual", "closure", "residual_shake") else "uniform"
            ),
            "reason": reason,
            "protection_trigger": False,
            "policy": self.name,
            "revision": POLICY_REVISION,
        }
        action.update(extra)
        self.decisions[operator] += 1
        return action

    def _mixture(
        self,
        exploration: float,
        count: int,
        reason: str,
        rng: np.random.Generator,
        *,
        focused: bool = False,
        operator: str | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        level = float(np.clip(exploration, 0.0, 1.0 - self.local_floor))
        if rng.random() >= level:
            selected = "residual" if focused else "local"
        else:
            selected = operator or str(rng.choice(("medium", "broad"), p=(0.55, 0.45)))
        return self._action(selected, count, level, reason, rng, **extra)

    def _operator_scores(
        self, context: Mapping[str, Any], *, lineage: bool = False, bandit: bool = False
    ) -> np.ndarray:
        statistics = context.get("lineage_operator_stats" if lineage else "operator_stats", {})
        values = [_stat_values(statistics.get(operator, {})) for operator in SHARED_OPERATORS]
        total = sum(count for count, _ in values)
        if bandit:
            return np.array(
                [
                    (reward + 0.5) / (count + 1) + math.sqrt(2 * math.log(total + 2) / (count + 1))
                    for count, reward in values
                ]
            )
        return np.array([(reward + 0.5) / (count + 2) for count, reward in values])

    def choose(self, context: Mapping[str, Any], rng: np.random.Generator) -> dict[str, Any]:
        """Select and return an operator action for the current context under this policy."""
        context = dict(context)
        name = self.name
        if name.startswith(("MEMORY-", "MEM-", "HISTORY-")):
            suffix = name.rsplit("-", 1)[-1].removeprefix("H")
            horizon = None if suffix in ("FULL", "LINEAGE") else int(suffix)
            # SearchMemory supplies a versioned window token. Ad hoc/replayed
            # contexts without this marker retain the uncached path. Clear at
            # each batch call so retained window rows never grow across time.
            token = context.get("_history_cache_token")
            prepared = None
            if token is not None:
                call = int(context.get("call", 0))
                if call != self._prepared_history_call:
                    self._prepared_histories.clear()
                    self._prepared_history_call = call
                key = (*tuple(token), horizon)
                prepared = self._prepared_histories.get(key)
                if prepared is None:
                    prepared = _prepare_history_features(context, horizon)
                    self._prepared_histories[key] = prepared
            context = history_features(context, horizon, prepared)
            name = "F3"
        count = self._unit_count(context)
        call = int(context.get("call", 0))
        budget = max(1, int(context.get("budget", 20000)))
        stagnation = max(0.0, _finite(context.get("lineage_calls_since_improvement", 0)))
        recurrence = max(0.0, _finite(context.get("recurrence", 0)))
        residual_size = max(0, int(context.get("residual_size", 0)))
        progress = max(0.0, _finite(context.get("progress_rate", 0)))
        oscillation = max(0.0, _finite(context.get("oscillation", 0)))
        seq_div = _finite(context.get("sequence_diversity", 0.5), 0.5)
        res_div = _finite(context.get("residual_diversity", 0.5), 0.5)
        key = str(context.get("lineage_id", context.get("stream_id", "global")))
        state = self.controllers[key]
        renewed_progress = (
            bool(context.get("improved", False)) or stagnation < state.previous_stagnation
        )
        state.previous_stagnation = stagnation
        forced = context.get("forced_operator", self.config.get("forced_operator"))
        if forced is not None:
            return self._action(
                str(forced),
                count,
                0.0 if forced in ("local", "residual") else 0.75,
                "registered fixed operator fork/stream",
                rng,
            )

        if name == "C3-MATCHED":
            supplied = self.config.get("matched_operator_probabilities")
            if supplied is None:
                raise ValueError(
                    "C3-MATCHED requires frozen E2 operator frequencies before execution"
                )
            if isinstance(supplied, Mapping):
                supplied = [supplied.get(operator, 0) for operator in SHARED_OPERATORS]
            weights = np.array(supplied, dtype=float, copy=True)
            if (
                len(weights) != len(SHARED_OPERATORS)
                or np.any(~np.isfinite(weights))
                or np.any(weights < 0)
                or weights.sum() <= 0
            ):
                raise ValueError(
                    "Matched operator frequencies must define six finite nonnegative weights"
                )
            weights /= weights.sum()
            local_mass = float(weights[:2].sum())
            floor_adjusted = local_mass < self.local_floor
            if floor_adjusted:
                # A finite E2 realization may undershoot its theoretical floor.
                # Register this deterministic normalization explicitly instead
                # of silently eliminating local search in the matched control.
                weights[2:] *= (1 - self.local_floor) / max(1e-12, 1 - local_mass)
                if local_mass:
                    weights[:2] *= self.local_floor / local_mass
                else:
                    weights[0], weights[1] = self.local_floor, 0
            return self._action(
                str(rng.choice(SHARED_OPERATORS, p=weights)),
                count,
                1 - weights[:2].sum(),
                "random per-proposal switching at frozen E2 action frequencies",
                rng,
                frequency_match_source=self.config.get("frequency_match_source", "E2"),
                matched_local_floor_adjusted=floor_adjusted,
                matched_operator_probabilities=weights.tolist(),
            )
        if name in ("C1", "C1-EXTENT", "FIXED", "FIXED-MULTISCALE"):
            default_weights = (
                (0.65, 0, 0.1925, 0.1575, 0, 0)
                if name == "C1-EXTENT"
                else (0.5, 0.15, 0.15, 0.1, 0.05, 0.05)
            )
            weights = np.array(
                self.config.get("fixed_operator_probabilities", default_weights),
                dtype=float,
                copy=True,
            )
            if len(weights) != len(SHARED_OPERATORS) or np.any(weights < 0) or not weights.sum():
                raise ValueError("Fixed operator probabilities must define six nonnegative weights")
            weights /= weights.sum()
            if weights[0] + weights[1] < self.local_floor:
                raise ValueError("Fixed mixture violates local floor")
            return self._action(
                str(rng.choice(SHARED_OPERATORS, p=weights)),
                count,
                1 - weights[0] - weights[1],
                "fixed operator mixture",
                rng,
            )
        if name == "C2":
            return self._mixture(
                0.05 + 0.7 * call / budget, count, "elapsed-budget-only expansion", rng
            )
        if name == "C3":
            # Random contiguous phases, with stationary mode frequencies
            # configurable from an adaptive trace; no outcome is consulted.
            if call >= state.random_until_call:
                frequencies = np.asarray(
                    self.config.get("random_mode_probabilities", (0.55, 0.25, 0.2)), dtype=float
                )
                frequencies /= frequencies.sum()
                state.random_mode = int(rng.choice(3, p=frequencies))
                state.random_until_call = call + int(self.config.get("switch_interval", 128))
            return self._mixture(
                (0.05, 0.4, 0.75)[state.random_mode],
                count,
                "random outcome-independent phase",
                rng,
                controller_state=state.random_mode,
            )
        if name.startswith("A1"):
            threshold = int(name.split("-")[1]) if "-" in name else self.threshold
            active = stagnation >= threshold
            return self._mixture(
                0.75 if active else 0.05,
                count,
                f"lineage stagnation >= {threshold}",
                rng,
                protection_trigger=active,
            )
        if name == "A2":
            width = max(1.0, _finite(self.config.get("soft_width", 64)))
            level = 0.05 + 0.7 / (
                1 + math.exp(float(np.clip(-(stagnation - self.threshold) / width, -60, 60)))
            )
            return self._mixture(
                level, count, "continuous lineage stagnation", rng, protection_trigger=level > 0.4
            )
        if name == "A3":
            # A single residual correction / 128 calls is useful progress.
            evidence = min(1.0, stagnation / self.window)
            level = 0.05 + 0.7 * evidence * math.exp(-128 * progress)
            return self._mixture(
                level,
                count,
                "recent residual improvement velocity",
                rng,
                protection_trigger=level > 0.4,
            )
        if name == "B1":
            level = 0.05 + 0.7 * min(1.0, residual_size / max(4, count * 0.2))
            return self._mixture(level, count, "current residual size only", rng, focused=True)
        if name == "B2":
            residual_stall = _finite(
                context.get(
                    "residual_stagnation",
                    context.get("residual_calls_since_improvement", stagnation),
                )
            )
            active = residual_stall >= self.window and progress <= 0
            return self._mixture(
                0.7 if active else 0.05,
                count,
                "residual quality window plateau",
                rng,
                focused=True,
                protection_trigger=active,
            )
        if name == "B3":
            level = 0.05 + 0.7 * min(
                1.0, recurrence / max(1, int(self.config.get("recurrence_threshold", 8)))
            )
            return self._mixture(
                level,
                count,
                "recurrent exact or similar residual sets",
                rng,
                focused=True,
                protection_trigger=level > 0.4,
            )
        if name == "B4":
            active = oscillation >= float(self.config.get("oscillation_threshold", 0.6))
            residual_history = list(context.get("residual_history", ()))
            repair_edges = (
                sorted(set().union(*(_edges(item) for item in residual_history[-4:])))
                if residual_history
                else []
            )
            return self._mixture(
                0.75 if active else 0.05,
                count,
                "alternating residual counterexamples",
                rng,
                focused=True,
                operator="closure",
                closure_depth=2 if active else 1,
                repair_edges=repair_edges,
                protection_trigger=active,
            )
        if name in ("CEX1", "CEX2", "CEX3"):
            edge_counts = context.get("edge_counts", context.get("repeated_edges", {}))
            if isinstance(edge_counts, Mapping):
                repeated = max([_finite(value) for value in edge_counts.values()] or [recurrence])
                ordered = sorted(
                    edge_counts.items(), key=lambda item: (-_finite(item[1]), str(item[0]))
                )
                anchor_edges = list(_edges([item[0] for item in ordered[:1]]))
            else:
                repeated, anchor_edges = recurrence, list(_edges(edge_counts))[:1]
            if name == "CEX1":
                depth = min(5, 1 + int(repeated // 4))
                return self._mixture(
                    0.7,
                    count,
                    "repeated-error neighborhood expansion",
                    rng,
                    focused=True,
                    operator="closure",
                    closure_depth=depth,
                    repair_edges=anchor_edges,
                    radius=max(0, depth - 1),
                    location_policy="repeated_error",
                )
            if name == "CEX2":
                interactions = context.get("interaction_edges", ())
                return self._mixture(
                    0.7,
                    count,
                    "empirical residual error interaction component",
                    rng,
                    focused=True,
                    operator="closure",
                    closure_depth=1,
                    repair_edges=anchor_edges,
                    interaction_edges=interactions,
                    location_policy="interaction",
                )
            # Shallow failures widen; useful progress explicitly contracts.
            if renewed_progress:
                state.mode = max(0, state.mode - 1)
                state.last_transition_call = call
            elif stagnation >= self.window and call - state.last_transition_call >= self.window:
                state.mode = min(5, state.mode + 1)
                state.last_transition_call = call
            return self._mixture(
                0.7,
                count,
                "failure-adaptive reversible closure depth",
                rng,
                focused=True,
                operator="closure",
                closure_depth=1 + state.mode,
            )
        if name in ("E1", "E2", "E3"):
            if renewed_progress:
                state.mode = max(0, state.mode - (2 if name == "E1" else 1))
                state.scale = max(1.0, state.scale / 2)
                state.last_transition_call = call
            elif (
                stagnation >= self.threshold and call - state.last_transition_call >= self.threshold
            ):
                state.mode = min(2, state.mode + (2 if name == "E1" else 1))
                state.scale = min(max(2, count / 2), state.scale * 2)
                state.last_transition_call = call
            if name == "E3":
                level = 0.05 if state.scale == 1 else 0.65
                action = self._mixture(
                    level,
                    count,
                    "multiplicative reversible mutation scale",
                    rng,
                    controller_scale=state.scale,
                    protection_trigger=state.scale > 1,
                )
                if action["operator"] not in ("local", "residual"):
                    action["extent"] = min(count, max(2, int(rng.poisson(state.scale))))
                return action
            operator = "medium" if state.mode == 1 else "broad"
            return self._mixture(
                (0.05, 0.4, 0.75)[state.mode],
                count,
                "reversible expand/contract state machine",
                rng,
                operator=operator,
                controller_state=("LOCAL", "MEDIUM", "BROAD")[state.mode],
                protection_trigger=state.mode > 0,
            )
        if name in ("F1", "F2", "F3", "F4"):
            if name == "F1":
                recent = {}
                for operator, stat in context.get("operator_stats", {}).items():
                    if isinstance(stat, Mapping) and "recent" in stat:
                        rows = list(stat["recent"])[-64:]
                        recent[operator] = {
                            "count": len(rows),
                            "reward": sum(_finite(row.get("reward", 0)) for row in rows),
                        }
                    else:
                        recent[operator] = stat
                context["operator_stats"] = context.get("recent_operator_stats", recent)
            scores = self._operator_scores(context, lineage=name == "F2", bandit=name == "F4")
            if name == "F3":
                # All requested context fields participate; these are fixed
                # interpretable priors plus empirical operator credit.
                trapped = min(1.0, recurrence / 8) + min(1.0, stagnation / 256)
                confidence_defect = max(0.0, -_finite(context.get("margin", 0)))
                depth = min(1.0, _finite(context.get("depth", 0)) / 32)
                scale_state = _finite(context.get("exploration_state", trapped / 2), trapped / 2)
                scores *= np.asarray(
                    [
                        1 + min(3.0, progress * 128),
                        1 + confidence_defect + 1 / max(1, residual_size),
                        1 + trapped + depth,
                        1 + trapped + max(0, 0.2 - seq_div) * 5 + scale_state,
                        1 + recurrence / 4 + oscillation + (1.0 if 0 < residual_size <= 4 else 0),
                        1 + max(0, 0.2 - res_div) * 5,
                    ]
                )
            if rng.random() < self.local_floor:
                operator = "local"
            elif name == "F4":
                best = np.flatnonzero(np.isclose(scores, scores.max()))
                operator = SHARED_OPERATORS[int(rng.choice(best))]
            else:
                # Explicit exploration floor avoids permanently starving an op.
                probabilities = scores / scores.sum()
                probabilities = 0.9 * probabilities + 0.1 / len(scores)
                operator = str(rng.choice(SHARED_OPERATORS, p=probabilities))
            return self._action(
                operator,
                count,
                1 - self.local_floor,
                (
                    "operator outcome credit"
                    if name != "F3"
                    else "context-conditioned operator credit"
                ),
                rng,
                history_horizon=context.get("history_horizon", "full"),
                memory_observations=context.get("memory_observations"),
                operator_scores=dict(zip(SHARED_OPERATORS, scores.tolist())),
            )
        if name in ("G1", "G2", "G3", "G4"):
            trigger = stagnation >= self.threshold or recurrence >= 8
            due = trigger and call - state.last_escape_call >= int(
                self.config.get("escape_cooldown", 128)
            )
            if due and rng.random() >= self.local_floor:
                state.last_escape_call = call
                operator = {
                    "G1": "shake",
                    "G2": "residual_shake",
                    "G3": "regional_reset",
                    "G4": "crossover",
                }[name]
                return self._action(
                    operator,
                    count,
                    0.75,
                    "one escape followed by local recovery",
                    rng,
                    radius=int(self.config.get("escape_radius", 2)),
                    closure_depth=2,
                    protection_trigger=True,
                )
            return self._action("local", count, 0, "local recovery between discrete escapes", rng)
        if name in ("H1", "H2", "H3", "NOVELTY", "NOVELTY-ALLOCATION"):
            if name == "H1":
                level = 0.05 + 0.7 * max(0, 1 - seq_div / 0.15)
                reason = "sequence population diversity collapse"
            elif name == "H2":
                level = 0.05 + 0.7 * max(0, 1 - res_div / 0.2)
                reason = "residual topology population diversity collapse"
            elif name == "H3":
                collapse = max(0, 1 - seq_div / 0.15, 1 - res_div / 0.2)
                plateau = min(1.0, _finite(context.get("global_calls_since_improvement", 0)) / 512)
                level = 0.05 + 0.7 * max(collapse, plateau) * math.exp(-128 * progress)
                reason = "batch exploration quota from collapse and recent progress"
            else:
                visits = max(recurrence, _finite(context.get("basin_visits", 0)))
                level = 0.05 + 0.7 * visits / (visits + 8)
                reason = "residual basin visitation novelty allocation"
            level = float(np.clip(level, 0, 1 - self.local_floor))
            batch_size = max(1, int(context.get("batch_size", 32)))
            batch_slot = int(context.get("batch_slot", 0))
            exploratory_slots = min(
                batch_size - max(1, math.ceil(batch_size * self.local_floor)),
                max(1, round(level * batch_size)),
            )
            # Spread exploration evenly across a batch to avoid ordering bias.
            exploratory = ((batch_slot + 1) * exploratory_slots // batch_size) > (
                batch_slot * exploratory_slots // batch_size
            )
            operator = str(rng.choice(("medium", "broad", "random"))) if exploratory else "local"
            return self._action(
                operator,
                count,
                level,
                reason,
                rng,
                exploratory_quota=exploratory_slots,
                protection_trigger=exploratory and level > 0.4,
            )
        if name.startswith("D"):
            # Survival experiments use the exact fixed proposal mixture, except
            # D4, which isolates protection conditional on the A2 trigger.
            if name == "D4":
                active = stagnation >= self.threshold
                return self._mixture(
                    0.75 if active else 0.05,
                    count,
                    "trajectory-triggered proposal with adaptive protection",
                    rng,
                    protection_trigger=active,
                )
            return self._mixture(
                0.35, count, "fixed multiscale proposal for survival-only ablation", rng
            )
        if name.startswith("MS"):
            return self._mixture(0.35, count, "fixed proposal within persistent stream", rng)
        if name.startswith(("ARCHIVE", "BACKTRACK", "GRAPH", "MEMORY-GRAPH")):
            return self._mixture(
                0.35, count, "fixed proposal isolates memory parent selection", rng
            )
        if name in ("LOCAL", "MEDIUM", "BROAD", "CLOSURE", "RESIDUAL", "RANDOM"):
            return self._action(
                name.lower(),
                count,
                0 if name in ("LOCAL", "RESIDUAL") else 0.75,
                "fixed registered operator",
                rng,
            )
        raise ValueError(f"Unregistered trajectory operator policy: {self.name}")


@lru_cache(maxsize=256)
def _geometry(
    structure: str,
) -> tuple[tuple[tuple[int, ...], ...], tuple[frozenset[int], ...], dict[int, int]]:
    """Return cached structural units, their backbone adjacency, and a position-to-unit map."""
    units = structural_units(structure)
    owner = {position: index for index, unit in enumerate(units) for position in unit}
    neighbors = [set() for _ in units]
    # True structural adjacency: sequence backbone after collapsing target
    # pairs to units. Radius is graph hops, not raw sequence-index distance.
    for position in range(len(structure) - 1):
        left, right = owner[position], owner[position + 1]
        if left != right:
            neighbors[left].add(right)
            neighbors[right].add(left)
    return units, tuple(frozenset(value) for value in neighbors), owner


def _expand(selected: set[int], neighbors: Sequence[frozenset[int]], depth: int) -> set[int]:
    result = set(selected)
    for _ in range(max(0, depth)):
        result |= set().union(*(neighbors[index] for index in result)) if result else set()
    return result


def _interaction_component(
    anchor: set[tuple[int, int]], interactions: Any, minimum_count: float = 2.0
) -> set[tuple[int, int]]:
    """Return connected empirical create/expose-error component around anchor."""
    graph: dict[tuple[int, int], set[tuple[int, int]]] = defaultdict(set)
    if isinstance(interactions, Mapping):
        entries = []
        for key, value in interactions.items():
            if isinstance(value, Mapping):
                entries.extend((key, destination, weight) for destination, weight in value.items())
            elif isinstance(key, (tuple, list)) and len(key) == 2:
                entries.append((key[0], key[1], value))
    else:
        entries = []
        for item in interactions or ():
            if isinstance(item, Mapping):
                entries.append(
                    (
                        item.get("source", item.get("from", ())),
                        item.get("target", item.get("to", ())),
                        item.get("count", 1),
                    )
                )
            elif len(item) >= 2:
                entries.append((item[0], item[1], item[2] if len(item) > 2 else 1))
    for source, destination, weight in entries:
        first, second = _edges([source]), _edges([destination])
        if first and second and _finite(weight) >= minimum_count:
            a, b = next(iter(first)), next(iter(second))
            graph[a].add(b)
            graph[b].add(a)
    result = set(anchor)
    while True:
        expanded = result | set().union(*(graph[value] for value in result)) if result else set()
        if expanded == result:
            return result
        result = expanded


class MutationOperator:
    """Common operator executor that always changes complete target structural units."""

    @staticmethod
    def apply(
        sequence: str,
        target_structure: str,
        residual: Any,
        action: Mapping[str, Any],
        rng: np.random.Generator,
        population: Sequence[Any] = (),
        memory_features: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[str, dict[str, Any]]:
        """Apply an operator action to a sequence and return the mutated sequence with metadata."""
        if not sequence or len(sequence) != len(target_structure):
            raise ValueError("Mutation requires a nonempty sequence matching the target")
        features = dict(memory_features or {})
        if not population:
            population = kwargs.get("population_sequences", ())
        units, neighbors, owner = _geometry(target_structure)
        count = len(units)
        extent = min(count, max(1, int(action.get("extent", 1))))
        operator = str(action.get("operator", "local"))
        residual_edges = _edges(residual)
        repair_edges = _edges(action.get("repair_edges", ())) or residual_edges
        residual_units = {
            owner[position] for edge in repair_edges for position in edge if position in owner
        }
        selected: set[int]
        if operator in ("residual", "closure", "residual_shake"):
            if operator == "residual":
                choices = sorted(residual_units) or list(range(count))
                selected = {int(rng.choice(choices))}
            else:
                if action.get("location_policy") == "interaction":
                    repair_edges = frozenset(
                        _interaction_component(
                            set(repair_edges),
                            action.get("interaction_edges", features.get("interaction_edges", ())),
                        )
                    )
                    residual_units = {
                        owner[position]
                        for edge in repair_edges
                        for position in edge
                        if position in owner
                    }
                seeds = residual_units or {int(rng.integers(count))}
                depth = max(0, int(action.get("closure_depth", 1)) - 1)
                if operator == "residual_shake":
                    depth = max(depth, int(action.get("radius", 2)))
                depth = max(depth, int(action.get("radius", 0)))
                selected = _expand(seeds, neighbors, depth)
        elif operator in ("regional_reset", "crossover"):
            choices = sorted(residual_units) or list(range(count))
            selected = {int(rng.choice(choices))}
            frontier = set(selected)
            while len(selected) < extent and frontier:
                candidates = sorted(
                    set().union(*(neighbors[index] for index in frontier)) - selected
                )
                if not candidates:
                    break
                rng.shuffle(candidates)
                chosen = set(candidates[: extent - len(selected)])
                selected |= chosen
                frontier = chosen
        else:
            weights = np.ones(count, dtype=float)
            if action.get("location_policy") in ("residual", "repeated_error"):
                for index in residual_units:
                    weights[index] += 4
            selected = set(
                map(int, rng.choice(count, size=extent, replace=False, p=weights / weights.sum()))
            )

        chars = list(sequence)
        donor_id: str | None = None
        if operator == "crossover" and population:
            scored_donors = []
            parent_errors = residual_edges
            for index, candidate in enumerate(population):
                if isinstance(candidate, str):
                    donor, errors = candidate, None
                    identifier = str(index)
                elif isinstance(candidate, Mapping):
                    donor = str(candidate.get("sequence", candidate.get("x", "")))
                    errors = _edges(candidate.get("residual", candidate.get("residual_set", ())))
                    identifier = str(candidate.get("candidate_id", candidate.get("id", index)))
                else:
                    donor = str(getattr(candidate, "sequence", ""))
                    errors = _edges(getattr(candidate, "residual", ()))
                    identifier = str(
                        getattr(candidate, "candidate_id", getattr(candidate, "id", index))
                    )
                if donor == sequence or len(donor) != len(sequence):
                    continue
                # Prefer donors correcting current errors without sharing them.
                complement = (
                    0.0
                    if errors is None
                    else len(parent_errors - errors) - 0.5 * len(parent_errors & errors)
                )
                difference = sum(a != b for a, b in zip(sequence, donor)) / len(sequence)
                scored_donors.append((complement, difference, identifier, donor, errors))
            if scored_donors:
                _, _, donor_id, donor, donor_errors = max(scored_donors, key=lambda item: item[:3])
                if donor_errors is not None:
                    complementary = parent_errors - donor_errors
                    donor_bad_positions = {position for edge in donor_errors for position in edge}
                    useful = {
                        owner[position]
                        for edge in complementary
                        for position in edge
                        if position in owner
                    }
                    useful = {
                        index for index in useful if not set(units[index]) & donor_bad_positions
                    }
                    if useful:
                        selected = useful
                for index in selected:
                    unit = units[index]
                    identity = "".join(donor[position] for position in unit)
                    if len(unit) == 1 or identity in ARNAQUE_CANONICAL_PAIRS:
                        for position in unit:
                            chars[position] = donor[position]

        if operator != "crossover" or donor_id is None:
            for index in sorted(selected):
                unit = units[index]
                previous = "".join(chars[position] for position in unit)
                alphabet = ARNAQUE_CANONICAL_PAIRS if len(unit) == 2 else ARNAQUE_NUCLEOTIDES
                alternatives = [identity for identity in alphabet if identity != previous]
                identity = alternatives[int(rng.integers(len(alternatives)))]
                for position, nucleotide in zip(unit, identity, strict=True):
                    chars[position] = nucleotide
        # Crossover can select a region already equal to the donor. Ensure the
        # candidate is changed without silently expanding the selected region.
        fallback = False
        if chars == list(sequence):
            fallback = True
            index = min(selected)
            unit = units[index]
            previous = "".join(chars[position] for position in unit)
            alphabet = ARNAQUE_CANONICAL_PAIRS if len(unit) == 2 else ARNAQUE_NUCLEOTIDES
            alternatives = [identity for identity in alphabet if identity != previous]
            identity = alternatives[int(rng.integers(len(alternatives)))]
            for position, nucleotide in zip(unit, identity, strict=True):
                chars[position] = nucleotide
        mutated = "".join(chars)
        changed = [
            index
            for index, unit in enumerate(units)
            if any(chars[position] != sequence[position] for position in unit)
        ]
        for index in changed:
            unit = units[index]
            if (
                len(unit) == 2
                and "".join(chars[position] for position in unit) not in ARNAQUE_CANONICAL_PAIRS
            ):
                raise AssertionError("Operator produced incompatible target-pair identity")
        metadata = {
            "operator": operator,
            "extent": len(changed),
            "requested_extent": extent,
            "selected_units": sorted(selected),
            "changed_units": changed,
            "positions": sorted(position for index in changed for position in units[index]),
            "sequence_distance": sum(a != b for a, b in zip(sequence, mutated)),
            "closure_depth": int(action.get("closure_depth", 1)),
            "repair_edges": sorted(repair_edges),
            "donor_id": donor_id,
            "crossover_no_change_fallback": fallback,
            "exploratory": operator not in ("local", "residual"),
        }
        return mutated, metadata
