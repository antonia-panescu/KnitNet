"""Stable seeds for target-specific sampling streams."""

import hashlib


def stable_search_seed(base_seed: int, *parts: object) -> int:
    """Derive a deterministic non-negative seed from a base seed and extra parts."""

    payload = "\x1f".join([str(base_seed), *(str(part) for part in parts)])
    return int.from_bytes(
        hashlib.sha256(payload.encode("utf-8")).digest()[:8],
        "big",
    ) % (2**63 - 1)
