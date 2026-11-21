"""Canonical extended dot-bracket parsing for KnitNet.

The notation follows the convention used by Arnie/Struct2SeQ when
``allow_pseudoknots=True``:

* ``()``, ``[]``, ``{}``, and ``<>`` are the first four pair layers.
* Lowercase letters open additional pseudoknot layers.
* The corresponding uppercase letters close those layers (``a...A``).

Keep this module dependency-light. Training featurization, losses, evaluation,
RL rewards, and test-time search all import this implementation.
"""

from __future__ import annotations

import warnings
from string import ascii_lowercase, ascii_uppercase

OPEN_TO_CLOSE = dict(
    zip(
        ("(", "[", "{", "<", *ascii_lowercase),
        (")", "]", "}", ">", *ascii_uppercase),
        strict=True,
    )
)
CLOSE_TO_OPEN = {closer: opener for opener, closer in OPEN_TO_CLOSE.items()}
OPEN_TO_LAYER = {opener: layer for layer, opener in enumerate(OPEN_TO_CLOSE, start=1)}
UNPAIRED_CHARACTERS = frozenset("._-~:,")


def parse_dotbracket(
    structure: str,
    *,
    strict: bool = False,
    warn: bool = False,
) -> tuple[list[int], list[tuple[int, int, int]], list[bool]]:
    """Return partner indices, layered pairs, and a paired-position mask.

    Pair order follows closing-character encounter order, matching the order
    produced by ``parse_dbn_multi`` and used to construct GraphDenoiser edge
    tensors.

    Args:
        structure: Extended dot-bracket string.
        strict: Reject unsupported characters and unmatched brackets.
        warn: Warn about unmatched brackets when ``strict`` is false.
    """

    length = len(structure)
    partner = [-1] * length
    pairs: list[tuple[int, int, int]] = []
    paired = [False] * length
    stacks: dict[str, list[int]] = {opener: [] for opener in OPEN_TO_CLOSE}

    for index, character in enumerate(structure):
        if character in OPEN_TO_CLOSE:
            stacks[character].append(index)
            continue
        if character in CLOSE_TO_OPEN:
            opener = CLOSE_TO_OPEN[character]
            if not stacks[opener]:
                message = f"Unmatched closing bracket {character!r} at position {index}"
                if strict:
                    raise ValueError(message)
                if warn:
                    warnings.warn(message, stacklevel=2)
                continue
            left = stacks[opener].pop()
            partner[left] = index
            partner[index] = left
            pairs.append((left, index, OPEN_TO_LAYER[opener]))
            paired[left] = True
            paired[index] = True
            continue
        if strict and character not in UNPAIRED_CHARACTERS:
            raise ValueError(f"Unsupported structure character {character!r} at position {index}")

    unmatched = [(opener, positions) for opener, positions in stacks.items() if positions]
    if unmatched:
        message = f"Unmatched opening brackets: {unmatched}"
        if strict:
            raise ValueError(message)
        if warn:
            warnings.warn(message, stacklevel=2)

    return partner, pairs, paired


def dotbracket_pair_set(
    structure: str,
    *,
    strict: bool = False,
) -> frozenset[tuple[int, int]]:
    """Return the bracket-layer-independent base-pair set."""

    _, pairs, _ = parse_dotbracket(structure, strict=strict)
    return frozenset((left, right) for left, right, _layer in pairs)
