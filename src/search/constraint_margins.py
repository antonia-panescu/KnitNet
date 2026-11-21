"""Automatic verifier-margin descriptors and bounded quality-diversity (QD) archive survival."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Mapping, Sequence

import numpy as np

from .rewrite_actions import Candidate
from .structures import canonical_pair_set


@dataclass(frozen=True)
class ConstraintSpec:
    """A single verifier constraint: a target pair or a target-unpaired position."""

    constraint_id: str
    kind: str
    positions: tuple[int, ...]

    def to_dict(self) -> dict:
        """Return the dataclass fields as a plain dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ConstraintEvaluation:
    """Per-constraint margins and each constraint's strongest competing edge."""

    margins: tuple[float, ...]
    strongest_competitors: tuple[tuple[int, int] | None, ...]


@dataclass(frozen=True)
class AutomaticDescriptor:
    """Selected difficult constraints grouped by topology and empirical competitor overlap."""

    active_indices: tuple[int, ...]
    topology_groups: Mapping[int, tuple[int, ...]]
    summaries: tuple[Mapping[str, object], ...]
    competitor_fraction: float

    def to_dict(self, constraints: Sequence[ConstraintSpec]) -> dict:
        """Return a JSON-serializable dictionary of active constraints and their groups."""
        return {
            "active_constraint_ids": [
                constraints[index].constraint_id for index in self.active_indices
            ],
            "topology_groups": {
                constraints[focal].constraint_id: [
                    constraints[index].constraint_id for index in members
                ]
                for focal, members in sorted(self.topology_groups.items())
            },
            "constraint_summaries": list(self.summaries),
            "competitor_fraction": self.competitor_fraction,
        }


@dataclass(frozen=True)
class SearchCandidate:
    """A search candidate annotated with constraint margins and its QD archive cell."""

    candidate: Candidate
    min_constraint_margin: float
    active_margins: tuple[float, ...]
    weakest_constraint_id: str
    archive_cell: str
    constraint_margins: tuple[float, ...] = ()

    def to_dict(self) -> dict:
        """Return a JSON-serializable dictionary representation of the candidate."""
        return {
            "candidate": self.candidate.to_dict(),
            "min_constraint_margin": self.min_constraint_margin,
            "active_margins": list(self.active_margins),
            "weakest_constraint_id": self.weakest_constraint_id,
            "archive_cell": self.archive_cell,
            "constraint_margins": list(self.constraint_margins),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "SearchCandidate":
        """Build a SearchCandidate from a dictionary produced by to_dict."""
        return cls(
            candidate=Candidate.from_dict(payload["candidate"]),  # type: ignore[arg-type]
            min_constraint_margin=float(payload["min_constraint_margin"]),
            active_margins=tuple(float(value) for value in payload.get("active_margins", ())),  # type: ignore[arg-type]
            weakest_constraint_id=str(payload.get("weakest_constraint_id", "")),
            archive_cell=str(payload.get("archive_cell", "")),
            constraint_margins=tuple(
                float(value) for value in payload.get("constraint_margins", ())  # type: ignore[arg-type]
            ),
        )


def _logit(probability: float, *, epsilon: float = 1e-7) -> float:
    """Return the logit of a probability, clipped away from 0 and 1 to stay finite."""
    value = min(1.0 - epsilon, max(epsilon, float(probability)))
    return math.log(value) - math.log1p(-value)


def target_constraints(target_structure: str) -> tuple[ConstraintSpec, ...]:
    """Represent pair presence and target-unpaired absence as verifier constraints."""

    pairs = sorted(canonical_pair_set(target_structure))
    paired_positions = {position for pair in pairs for position in pair}
    constraints = [
        ConstraintSpec(f"pair:{left}-{right}", "pair", (left, right)) for left, right in pairs
    ]
    constraints.extend(
        ConstraintSpec(f"unpaired:{position}", "unpaired", (position,))
        for position in range(len(target_structure))
        if position not in paired_positions
    )
    if not constraints:
        raise ValueError("A target must define at least one pair or unpaired constraint")
    return tuple(constraints)


def evaluate_constraint_margins(
    pair_probabilities: np.ndarray,
    constraints: Sequence[ConstraintSpec],
    *,
    decoder_threshold: float = 0.5,
) -> ConstraintEvaluation:
    """Score every target constraint against its strongest incident competitor."""

    matrix = np.asarray(pair_probabilities, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("pair_probabilities must be square")
    threshold_logit = _logit(decoder_threshold)
    margins: list[float] = []
    competitors: list[tuple[int, int] | None] = []
    for constraint in constraints:
        if constraint.kind == "pair":
            left, right = constraint.positions
            edge_probability = 0.5 * (float(matrix[left, right]) + float(matrix[right, left]))
            edge_logit = _logit(edge_probability)
            best_value = threshold_logit
            best_edge = None
            for endpoint, partner in ((left, right), (right, left)):
                for other in range(matrix.shape[0]):
                    if other in (endpoint, partner):
                        continue
                    value = _logit(matrix[endpoint, other])
                    if value > best_value:
                        best_value = value
                        best_edge = tuple(sorted((endpoint, other)))
            margins.append(edge_logit - best_value)
            competitors.append(best_edge)
        elif constraint.kind == "unpaired":
            (position,) = constraint.positions
            best_value = float("-inf")
            best_edge = None
            for other in range(matrix.shape[0]):
                if other == position:
                    continue
                value = _logit(matrix[position, other])
                if value > best_value:
                    best_value = value
                    best_edge = tuple(sorted((position, other)))
            margins.append(threshold_logit - best_value)
            competitors.append(best_edge)
        else:
            raise ValueError(f"Unknown constraint kind {constraint.kind!r}")
    return ConstraintEvaluation(tuple(margins), tuple(competitors))


def _crosses(left: tuple[int, int], right: tuple[int, int]) -> bool:
    a, b = left
    c, d = right
    return a < c < b < d or c < a < d < b


def _stacked(left: tuple[int, int], right: tuple[int, int]) -> bool:
    a, b = left
    c, d = right
    return (a + 1, b - 1) == (c, d) or (c + 1, d - 1) == (a, b)


def _immediate_nesting_neighbors(
    pair_indices: Sequence[int], constraints: Sequence[ConstraintSpec]
) -> dict[int, set[int]]:
    """Return each pair constraint's nearest enclosing parent pair as a symmetric neighbor map."""
    neighbors = {index: set() for index in pair_indices}
    for child_index in pair_indices:
        child_left, child_right = constraints[child_index].positions
        parents = []
        for parent_index in pair_indices:
            if parent_index == child_index:
                continue
            parent_left, parent_right = constraints[parent_index].positions
            if parent_left < child_left < child_right < parent_right:
                parents.append((parent_right - parent_left, parent_index))
        if parents:
            parent_index = min(parents)[1]
            neighbors[child_index].add(parent_index)
            neighbors[parent_index].add(child_index)
    return neighbors


def build_automatic_descriptor(
    constraints: Sequence[ConstraintSpec],
    root_evaluations: Sequence[ConstraintEvaluation],
    *,
    active_count: int,
    competitor_fraction: float,
) -> AutomaticDescriptor:
    """Select difficult constraints and freeze local topology/competitor groups."""

    if not root_evaluations:
        raise ValueError("Descriptor construction requires ordinary-root evaluations")
    margin_matrix = np.asarray([evaluation.margins for evaluation in root_evaluations], dtype=float)
    if margin_matrix.shape != (len(root_evaluations), len(constraints)):
        raise ValueError("Root margin matrix does not match the target constraints")
    if active_count <= 0 or not 0.0 <= competitor_fraction <= 1.0:
        raise ValueError("Invalid automatic descriptor configuration")

    summaries = []
    ranking = []
    for index, constraint in enumerate(constraints):
        values = margin_matrix[:, index]
        summary = {
            "constraint_id": constraint.constraint_id,
            "kind": constraint.kind,
            "best_margin": float(np.max(values)),
            "q90_margin": float(np.quantile(values, 0.90)),
            "median_margin": float(np.median(values)),
            "violation_fraction": float(np.mean(values <= 0.0)),
        }
        summaries.append(summary)
        ranking.append(
            (
                float(summary["best_margin"]),
                float(summary["q90_margin"]),
                float(summary["median_margin"]),
                -float(summary["violation_fraction"]),
                constraint.constraint_id,
                index,
            )
        )
    active_indices = tuple(item[-1] for item in sorted(ranking)[: min(active_count, len(ranking))])
    active = set(active_indices)

    pair_indices = [index for index, item in enumerate(constraints) if item.kind == "pair"]
    relation_neighbors = _immediate_nesting_neighbors(pair_indices, constraints)
    for offset, left_index in enumerate(pair_indices):
        left = constraints[left_index].positions
        for right_index in pair_indices[offset + 1 :]:
            right = constraints[right_index].positions
            if _crosses(left, right) or _stacked(left, right):
                relation_neighbors[left_index].add(right_index)
                relation_neighbors[right_index].add(left_index)

    unpaired_positions = {
        constraint.positions[0]: index
        for index, constraint in enumerate(constraints)
        if constraint.kind == "unpaired"
    }
    for position, index in unpaired_positions.items():
        relation_neighbors.setdefault(index, set())
        for neighbor_position in (position - 1, position + 1):
            neighbor = unpaired_positions.get(neighbor_position)
            if neighbor is not None:
                relation_neighbors[index].add(neighbor)

    position_owner = {}
    for index, constraint in enumerate(constraints):
        for position in constraint.positions:
            position_owner[position] = index
    competitor_neighbors = {index: set() for index in active_indices}
    minimum_count = int(math.ceil(competitor_fraction * len(root_evaluations)))
    for focal in active_indices:
        counts: dict[int, int] = {}
        for evaluation in root_evaluations:
            edge = evaluation.strongest_competitors[focal]
            observed = set()
            if edge is not None:
                observed = {
                    position_owner[position] for position in edge if position in position_owner
                }
            for neighbor in observed - {focal}:
                if neighbor in active:
                    counts[neighbor] = counts.get(neighbor, 0) + 1
        competitor_neighbors[focal] = {
            neighbor for neighbor, count in counts.items() if count >= minimum_count
        }

    groups = {}
    for focal in active_indices:
        members = {focal}
        members.update(relation_neighbors.get(focal, set()).intersection(active))
        members.update(competitor_neighbors.get(focal, set()))
        groups[focal] = tuple(sorted(members, key=lambda index: constraints[index].constraint_id))
    active_summaries = tuple(summaries[index] for index in active_indices)
    return AutomaticDescriptor(active_indices, groups, active_summaries, competitor_fraction)


def _margin_bin(value: float, *, minimum: float, maximum: float, width: float) -> int:
    if not minimum < maximum or width <= 0:
        raise ValueError("Invalid margin grid")
    bins = int(math.ceil((maximum - minimum) / width))
    clipped = min(maximum, max(minimum, float(value)))
    return min(bins - 1, max(0, int(math.floor((clipped - minimum) / width))))


def _residual_bin(value: int, thresholds: Sequence[int]) -> int:
    return sum(int(value) > int(threshold) for threshold in thresholds)


def archive_cell(
    guidance: str,
    *,
    active_margins: Sequence[float],
    descriptor: AutomaticDescriptor,
    constraints: Sequence[ConstraintSpec],
    residual_edges: int,
    minimum: float,
    maximum: float,
    width: float,
    residual_thresholds: Sequence[int],
) -> tuple[str, str]:
    """Compute the QD archive cell key and weakest-constraint id for a candidate.

    The cell layout depends on ``guidance``: ``"constraint_qd"`` keys on the
    single weakest active constraint, ``"topology_qd"`` keys on the weakest
    topology group, and any other value returns an empty cell.
    """
    if not descriptor.active_indices:
        return "", ""
    margin_by_index = {
        index: float(value)
        for index, value in zip(descriptor.active_indices, active_margins, strict=True)
    }
    weakest = min(
        descriptor.active_indices,
        key=lambda index: (margin_by_index[index], constraints[index].constraint_id),
    )
    weakest_id = constraints[weakest].constraint_id
    residual = _residual_bin(residual_edges, residual_thresholds)
    if guidance == "constraint_qd":
        value = margin_by_index[weakest]
        cell = f"constraint:{weakest_id}|m={_margin_bin(value, minimum=minimum, maximum=maximum, width=width)}|r={residual}"
        return cell, weakest_id
    if guidance == "topology_qd":
        focal_scores = {
            focal: min(margin_by_index[index] for index in members)
            for focal, members in descriptor.topology_groups.items()
        }
        focal = min(
            focal_scores, key=lambda index: (focal_scores[index], constraints[index].constraint_id)
        )
        members = descriptor.topology_groups[focal]
        signature = "".join("1" if margin_by_index[index] > 0.0 else "0" for index in members)
        cell = (
            f"topology:{constraints[focal].constraint_id}|s={signature}"
            f"|m={_margin_bin(focal_scores[focal], minimum=minimum, maximum=maximum, width=width)}|r={residual}"
        )
        return cell, weakest_id
    return "", weakest_id


def _priority(item: SearchCandidate) -> tuple[float, float, int, int, str]:
    """Return the sort key used to rank search candidates by margin, score, and depth."""
    return (
        item.min_constraint_margin,
        item.candidate.score,
        -item.candidate.residual_edges,
        -item.candidate.depth,
        item.candidate.candidate_id,
    )


def scalar_population(
    candidates: Sequence[SearchCandidate], *, population_size: int
) -> list[SearchCandidate]:
    """Return the top population_size candidates by priority, deduplicated by sequence."""
    best: dict[str, SearchCandidate] = {}
    for item in candidates:
        incumbent = best.get(item.candidate.sequence)
        if incumbent is None or _priority(item) > _priority(incumbent):
            best[item.candidate.sequence] = item
    return sorted(best.values(), key=_priority, reverse=True)[:population_size]
