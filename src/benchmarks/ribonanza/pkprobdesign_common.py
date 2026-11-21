#!/usr/bin/env python3
"""Frozen eligibility logic mirroring PKProbDesign's released benchmark restrictions."""

from __future__ import annotations

from collections import deque

from src.utils.dotbracket import dotbracket_pair_set


def _crosses(left: tuple[int, int], right: tuple[int, int]) -> bool:
    i, j = left
    k, l = right
    return (i < k < j < l) or (k < i < l < j)


def _nested(left: tuple[int, int], right: tuple[int, int]) -> bool:
    i, j = left
    k, l = right
    return (i < k < l < j) or (k < i < j < l)


def strict_density2_decomposition(
    target: str,
) -> tuple[frozenset[tuple[int, int]], frozenset[tuple[int, int]]] | None:
    """Mirror the released C++ strict-density-2 decomposition exactly.

    The two returned lanes use the release's component-wise maximum-pair
    orientation and deterministic lexicographic tie break.
    """
    pairs = sorted(dotbracket_pair_set(target, strict=True))
    used: set[int] = set()
    for left, right in pairs:
        if left == right or left in used or right in used:
            raise ValueError("target is not a base-pair matching")
        used.update((left, right))
    if not pairs:
        return frozenset(), frozenset()

    adjacency: list[list[int]] = [[] for _ in pairs]
    for left in range(len(pairs)):
        for right in range(left + 1, len(pairs)):
            if _crosses(pairs[left], pairs[right]):
                adjacency[left].append(right)
                adjacency[right].append(left)

    colours = [-1] * len(pairs)
    crossing_components: list[list[int]] = []
    for start in range(len(pairs)):
        if colours[start] != -1:
            continue
        colours[start] = 0
        queue: deque[int] = deque([start])
        component: list[int] = []
        while queue:
            current = queue.popleft()
            component.append(current)
            for neighbor in adjacency[current]:
                if colours[neighbor] == -1:
                    colours[neighbor] = 1 - colours[current]
                    queue.append(neighbor)
                elif colours[neighbor] == colours[current]:
                    return None
        crossing_components.append(component)

    signature_groups: dict[tuple[int, ...], list[int]] = {}
    for index, neighbors in enumerate(adjacency):
        if neighbors:
            signature_groups.setdefault(tuple(neighbors), []).append(index)

    bands: list[tuple[list[int], int, int]] = []
    for members in signature_groups.values():
        nested_adjacency: list[list[int]] = [[] for _ in members]
        for left in range(len(members)):
            for right in range(left + 1, len(members)):
                if _nested(pairs[members[left]], pairs[members[right]]):
                    nested_adjacency[left].append(right)
                    nested_adjacency[right].append(left)
        visited = [False] * len(members)
        for start in range(len(members)):
            if visited[start]:
                continue
            visited[start] = True
            stack = [start]
            band: list[int] = []
            while stack:
                current = stack.pop()
                band.append(members[current])
                for neighbor in nested_adjacency[current]:
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        stack.append(neighbor)
            bands.append(
                (
                    band,
                    min(pairs[index][0] for index in band),
                    max(pairs[index][1] for index in band),
                )
            )

    band_graph: list[list[int]] = [[] for _ in bands]
    for left in range(len(bands)):
        for right in range(left + 1, len(bands)):
            if any(
                _crosses(pairs[left_pair], pairs[right_pair])
                for left_pair in bands[left][0]
                for right_pair in bands[right][0]
            ):
                band_graph[left].append(right)
                band_graph[right].append(left)
    visited_bands = [False] * len(bands)
    for start in range(len(bands)):
        if visited_bands[start]:
            continue
        visited_bands[start] = True
        queue = deque([start])
        component: list[int] = []
        while queue:
            current = queue.popleft()
            component.append(current)
            for neighbor in band_graph[current]:
                if not visited_bands[neighbor]:
                    visited_bands[neighbor] = True
                    queue.append(neighbor)
        events: list[tuple[int, int]] = []
        for band_index in component:
            _, left, right = bands[band_index]
            events.extend(((left, 1), (right + 1, -1)))
        events.sort()
        density = 0
        position = 0
        while position < len(events):
            coordinate = events[position][0]
            while position < len(events) and events[position][0] == coordinate:
                density += events[position][1]
                position += 1
            if density > 2:
                return None

    big: set[tuple[int, int]] = set()
    small: set[tuple[int, int]] = set()
    for component in crossing_components:
        colour_zero = tuple(pairs[index] for index in component if colours[index] == 0)
        colour_one = tuple(pairs[index] for index in component if colours[index] == 1)
        choose_zero = len(colour_zero) > len(colour_one) or (
            len(colour_zero) == len(colour_one) and colour_zero <= colour_one
        )
        chosen_big, chosen_small = (
            (colour_zero, colour_one) if choose_zero else (colour_one, colour_zero)
        )
        big.update(chosen_big)
        small.update(chosen_small)
    return frozenset(big), frozenset(small)


def released_benchmark_eligibility(target: str) -> tuple[bool, str]:
    """Apply PKProbDesign's documented strict benchmark eligibility rule."""
    pairs = dotbracket_pair_set(target, strict=True)
    if any(right - left - 1 < 3 for left, right in pairs):
        return False, "released strict benchmark rejects a base pair with turn < 3"
    if strict_density2_decomposition(target) is None:
        return False, "target fails released strict-density-2 decomposition"
    return True, "eligible"
