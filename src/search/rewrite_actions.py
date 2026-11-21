"""Bracket-invariant action inventory and controller utilities for the repair search."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping, Sequence

from .structures import (
    canonical_pair_set,
    pair_jaccard,
)


@dataclass(frozen=True)
class Candidate:
    """A scored candidate sequence with lineage and provenance metadata."""

    candidate_id: str
    sequence: str
    predicted_structure: str
    score: float
    residual_edges: int
    exact: bool
    parent_id: str = ""
    root_id: str = ""
    depth: int = 0
    action_family: str = "root"
    action_positions: tuple[int, ...] = ()

    def to_dict(self) -> dict:
        """Return this candidate as a plain dictionary."""

        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "Candidate":
        """Build a Candidate from a dictionary produced by ``to_dict``."""

        values = dict(payload)
        values["action_positions"] = tuple(int(v) for v in values.get("action_positions", ()))
        return cls(**values)


def candidate_from_fold(
    *,
    candidate_id: str,
    sequence: str,
    predicted_structure: str,
    target_structure: str,
    parent_id: str = "",
    root_id: str = "",
    depth: int = 0,
    action_family: str = "root",
    action_positions: Sequence[int] = (),
) -> Candidate:
    """Build a Candidate by scoring a folded sequence against the target structure."""

    target = canonical_pair_set(target_structure)
    predicted = canonical_pair_set(predicted_structure)
    return Candidate(
        candidate_id=candidate_id,
        sequence=sequence,
        predicted_structure=predicted_structure,
        score=pair_jaccard(target_structure, predicted_structure),
        residual_edges=len(target.symmetric_difference(predicted)),
        exact=target == predicted,
        parent_id=parent_id,
        root_id=root_id,
        depth=int(depth),
        action_family=action_family,
        action_positions=tuple(sorted(set(int(p) for p in action_positions))),
    )

